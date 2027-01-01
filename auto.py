"""PhotobookAutoEditor entry point: a folder of images, or one or more complete PDFs (not zips) -> one tidied PDF per book.

    python auto.py <folder-or-pdf> [<folder-or-pdf> ...] [--out DIR] [--seam fast|full] [--no-trim] [--no-overlap] [--gaps FILE] [--force]

阶段（详见 README）:
  1 prepare   取图（文件夹顺序，或 PDF 每页的每张图），去空白/广告/重复页，去白边，把主要比例的页统一成该组最大尺寸（没改动的 JPEG 原样复制）
  2 seam      读图并合并被拆成两页的一张图；重叠页（两页共用一条窄带）也在这一步用 overlap.py 找出并拼好。
              --seam fast = 缩小尺寸的图，--seam full = 完整图（默认） + 原来的 2 像素规则（慢；CUDA 版计划中，未写）
  3 flat      接缝是纯色的页对不自动合并；颜色几乎相同的进队列
  4 review    规则判不了的页对（uncertain + flat）交给 ai_hook.review()，返回的页对被合并，其余留在联系表里
  5 gap       中间缺了一条的两页（--gaps 文件点名，或 ai_hook.gaps() 返回页对，不报缝宽）：做成任务单（左右两张原图，gap_repair.py），
              交给 ai_hook.fill_gap() 补出中间那一条（宽度由模型定），或读取已补好的 .filled.png；
              没人补的任务单留在 <书名>.gaps/，书保持两页
输出: <out>/<书名>.pdf，联系表 <书名>.uncertain.jpg / .flat.jpg，队列 <书名>.queue.json（+ <书名>.work/ 页面图），补缝任务 <书名>.gaps/
"""
import argparse, json, os, re, shutil, sys, tempfile
from collections import Counter
import numpy as np
import pikepdf
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photobook_lib as L
import seam_load
import ai_hook
import gap_repair

PAT = re.compile(rb'([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+cm\s+/(\w+)\s+Do')
WHITE, MAX_TRIM = 240, 0.08
EDGE_STEP = 6.0   # trim_box: grey levels by which the picture must be darker than an off-white border next to it


def pdf_images(path, dst):
    """every picture of every page, page by page, left to right -> numbered files in dst; returns (paths, pages without picture)"""
    out, skipped = [], 0
    with pikepdf.open(path) as pdf:
        for n, pg in enumerate(pdf.pages, 1):
            xo = pg.get('/Resources', {}).get('/XObject', {})
            imgs = {k: v for k, v in xo.items() if str(v.get('/Subtype')) == '/Image'}
            if not imgs:
                skipped += 1
                continue
            c = pg.Contents.read_bytes() if not isinstance(pg.Contents, pikepdf.Array) else b''.join(s.read_bytes() for s in pg.Contents)
            order = ['/' + m[6].decode() for m in sorted(PAT.findall(c), key=lambda m: float(m[4]))]
            names = [k for k in order if k in imgs] or list(imgs)
            for k, name in enumerate(dict.fromkeys(names)):
                x = imgs[name]
                p = os.path.join(dst, 'src_%05d_%d.jpg' % (n, k))
                if str(x.get('/Filter')) == '/DCTDecode':
                    open(p, 'wb').write(x.read_raw_bytes())
                else:
                    pikepdf.PdfImage(x).as_pil_image().convert('RGB').save(p, quality=95, subsampling=0)
                out.append(p)
    return out, skipped


def trim_box(im, aspect=None, tol=0.03):
    """crop box without the near-white border (at most MAX_TRIM of each side).
    aspect: the page shape most pages of this book have. A page of that shape whose crop no longer has it was cut somewhere
    it should not be (a blown-out sky is as white as paper): then only the sides whose outermost line is flat 255 are cut."""
    g = np.asarray(im.convert('L'))
    h, w = g.shape
    rows = (g >= WHITE).mean(axis=1) > 0.995
    cols = (g >= WHITE).mean(axis=0) > 0.995
    gf = g.astype(np.float32)

    def pure(line):
        """a printed white border is flat 255; a blown-out window or sky is ~254.5 with a little noise and gradient"""
        return line.mean() >= 254.8 and line.std() <= 0.3

    def lead(v, limit, line_at):
        n = 0
        while n < limit and n < len(v) and v[n]:
            n += 1
        # the white run is cut off by the limit and goes on: unless its outermost line is a flat border it is picture content
        # (blown-out sky, window, water), and cropping it would shift this page against its neighbour in a spread
        if n >= limit and n < len(v) and v[n] and not pure(line_at(0)):
            return 0
        # an off-white run is paper only if it ends in a step; a blown-out window fades into the picture (250 -> 248)
        if 0 < n < len(v) and not pure(line_at(0)):
            inside = min(line_at(i).mean() for i in range(n, min(n + 8, len(v))))
            if np.mean([line_at(i).mean() for i in range(n)]) - inside < EDGE_STEP:
                return 0
        return n
    sides = [(rows, int(h * MAX_TRIM), lambda i: gf[i]),
             (rows[::-1], int(h * MAX_TRIM), lambda i: gf[h - 1 - i]),
             (cols, int(w * MAX_TRIM), lambda i: gf[:, i]),
             (cols[::-1], int(w * MAX_TRIM), lambda i: gf[:, w - 1 - i])]
    t, b, l, r = [lead(*sd) for sd in sides]
    if aspect and (t or b or l or r) and abs(((w - l - r) / (h - t - b)) / aspect - 1) > tol:
        t, b, l, r = [n if n and pure(sd[2](0)) else 0 for n, sd in zip((t, b, l, r), sides)]
    return (l, t, w - r, h - b)


def prepare(paths, work, trim=True):
    """stage 1 -> (final image files in `work`, report)"""
    rep = dict(images=len(paths), blank=0, ad=0, dup=0, trimmed=0, resized=0)
    infos, seen = [], set()
    for p in paths:
        i = L.load_info(p)
        if L.is_blank(i):
            rep['blank'] += 1
            continue
        if i['sha'] in seen:
            rep['dup'] += 1
            continue
        seen.add(i['sha'])
        if L.is_ad_gray(i['g'], i.get('gfull')):
            rep['ad'] += 1
            continue
        infos.append((p, i['w'], i['h']))
    # target size: the largest ORIGINAL size among the pages of the most common aspect
    key = lambda w, h: round((w / h) / 0.02)
    modal = Counter(key(w, h) for _, w, h in infos).most_common(1)[0][0] if infos else None
    cls = [(w, h) for _, w, h in infos if key(w, h) == modal]
    TW, TH = max(cls, key=lambda s: s[0] * s[1]) if cls else (0, 0)
    boxes = {}
    for p, w, h in infos:
        bx = None
        if trim:
            with Image.open(p) as im:
                b = trim_box(im.convert('RGB'), TW / TH if key(w, h) == modal else None)
            bx = b if (b[2] - b[0], b[3] - b[1]) != (w, h) else None
        boxes[p] = bx
    out = []
    for n, (p, w, h) in enumerate(infos, 1):
        dst = os.path.join(work, 'p%04d.jpg' % n)
        bx = boxes[p]
        L.MARGINS[os.path.basename(dst)] = (bx[0], w - bx[2]) if bx else (0, 0)   # white columns trimmed off left / right (seam_full.gutter_match)
        inclass = key(w, h) == modal
        if bx is None and (not inclass or (w, h) == (TW, TH)) and p.lower().endswith(('.jpg', '.jpeg')):
            shutil.copy(p, dst)            # nothing to change: the original JPEG bytes
        else:
            with Image.open(p) as im:
                im = im.convert('RGB')
                if bx is not None:
                    im = im.crop(bx)
                    rep['trimmed'] += 1
                cw, ch = im.size
                if inclass and abs((cw / ch) / (TW / TH) - 1) < 0.03 and (cw, ch) != (TW, TH):
                    im = im.resize((TW, TH), Image.LANCZOS)
                    rep['resized'] += 1
                im.save(dst, quality=95, subsampling=0)
        out.append(dst)
    rep['kept'] = len(out)
    rep['target'] = [TW, TH]
    return out, rep


def _read_gaps(path):
    """--gaps file: JSON list of {"left": "p0007.jpg", "right": "p0008.jpg"} or [left, right]. Only WHICH pages: no width, the model
    that fills the gap decides it."""
    return _gap_pairs(json.load(open(path, encoding='utf-8')))


def _gap_pairs(result):
    """list of dicts / [left, right] lists (a --gaps file or the result of ai_hook.gaps()) -> [{'left', 'right'}]. Anything else in an entry,
    a width included, is dropped: the width cannot be estimated reliably and is not an input."""
    out = []
    for g in result or []:
        l, r = (g['left'], g['right']) if isinstance(g, dict) else (g[0], g[1])
        out.append(dict(left=l, right=r))
    return out


def _repair_gaps(reqs, pages, gaps_dir):
    """write a task (the two original pages) for each request; the strip between them comes from <task>.filled.png or ai_hook.fill_gap()
    (the model decides its width).
    A repaired pair becomes ONE page file '<left stem>_own.jpg' in `pages`. -> (repaired, still waiting)"""
    done = pending = 0
    for g in reqs:
        lp, rp = os.path.join(pages, g['left']), os.path.join(pages, g['right'])
        if not (os.path.exists(lp) and os.path.exists(rp)):
            print('   gap: page not found, skipped:', g['left'], g['right'], flush=True)
            continue
        job = gap_repair.make_job(lp, rp, gaps_dir)
        filled = job['filled'] if os.path.exists(job['filled']) else ai_hook.fill_gap(job)
        if not filled or not os.path.exists(filled):
            pending += 1
            continue
        out = os.path.join(pages, os.path.splitext(g['left'])[0] + L.OWN_TAG + '.jpg')
        gap_repair.compose(job, filled, out)
        os.remove(lp); os.remove(rp)
        done += 1
    return done, pending


def process(unit, out_dir, seam, trim, gap_file=None, force=False):
    name = os.path.basename(unit.rstrip('\\/'))
    name = os.path.splitext(name)[0] if os.path.isfile(unit) else name
    out_pdf = os.path.join(out_dir, name + '.pdf')
    if os.path.exists(out_pdf) and not force:
        print('SKIP (output exists, use --force to redo):', name)
        return
    if os.path.exists(out_pdf):
        os.remove(out_pdf)
    work = tempfile.mkdtemp(prefix='auto_')
    try:
        raw = os.path.join(work, 'raw')
        os.makedirs(raw)
        if os.path.isfile(unit):
            paths, skipped = pdf_images(unit, raw)
        else:
            paths, skipped = L.list_images(unit), 0
        pages = os.path.join(work, 'pages')
        os.makedirs(pages)
        L.GUTTER.clear(); L.TRIM.clear(); L.MARGINS.clear()      # page names (p0001.jpg ...) repeat from book to book
        files, rep = prepare(paths, pages, trim)
        rep['pages_without_image'] = skipped
        print('1 prepare:', json.dumps(rep), flush=True)
        seam_load.FULL = (seam == 'full')
        L.UNCERTAIN.clear(); L.FLAT.clear(); L.FORCE.clear()
        r, _ = L.build(pages, out_pdf)
        pairs_u = [(a, b) for a, b in L.UNCERTAIN]
        pairs_f = [(a, b) for a, b, _ in L.FLAT]
        queue = [dict(kind='uncertain', left=a['name'], right=b['name'], left_img=a['path'], right_img=b['path']) for a, b in pairs_u]
        queue += [dict(kind='flat', left=a['name'], right=b['name'], left_img=a['path'], right_img=b['path'],
                       stats={k: round(float(v), 3) for k, v in st.items()}) for a, b, st in L.FLAT]
        print('2 seam (%s): %d spread(s), %d overlap pair(s), %d page(s) | 3 flat: %d queued | uncertain: %d' % (
            seam, r['spreads'], r['overlaps'], r['pages'], len(pairs_f), len(pairs_u)), flush=True)
        L.write_review_sheet(os.path.join(out_dir, name + '.uncertain.jpg'), clear=False, pairs=pairs_u)
        L.write_review_sheet(os.path.join(out_dir, name + '.flat.jpg'), clear=False, pairs=pairs_f)
        keep = os.path.join(out_dir, name + '.work')
        gap_reqs = _read_gaps(gap_file) if gap_file else []
        if queue or gap_reqs:                # keep the page images the queue / gap tasks refer to
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(pages, keep)
        rebuild = False
        if queue:
            merges = ai_hook.review(queue) or []
            if merges:
                L.FORCE.update({frozenset(m): tuple(m) for m in merges})
                rebuild = True
                print('4 review: %d pair(s) merged by the reviewer' % len(merges), flush=True)
            for q in queue:   # the queue points at the kept copies of the page images
                for k in ('left_img', 'right_img'):
                    q[k] = os.path.join(keep, os.path.basename(q[k]))
            json.dump(queue, open(os.path.join(out_dir, name + '.queue.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        gap_reqs += _gap_pairs(ai_hook.gaps(queue, [os.path.join(pages, os.path.basename(f)) for f in files]))
        if gap_reqs:
            done, pending = _repair_gaps(gap_reqs, pages, os.path.join(out_dir, name + '.gaps'))
            rebuild = rebuild or done > 0
            print('5 gap: %d repaired, %d task(s) waiting in %s' % (done, pending, name + '.gaps'), flush=True)
        if rebuild:
            os.remove(out_pdf)
            L.UNCERTAIN.clear(); L.FLAT.clear()
            r, _ = L.build(pages, out_pdf)
            print('   rebuilt: %d page(s)' % r['pages'], flush=True)
        L.UNCERTAIN.clear(); L.FLAT.clear()
        print('OK', name, '->', out_pdf, flush=True)
    except Exception as e:
        print('FAILED:', name, type(e).__name__, e, flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def process_rendered(unit, out_dir, force=False, remove_ads=False, ocr_ads=False, max_distance=1, align_height=False, corner_page_numbers=False):
    """Process an existing PDF without flattening its page content."""
    import rendered_pdf_pipeline as rendered
    name=os.path.splitext(os.path.basename(unit))[0]
    target=os.path.join(out_dir,name+'.pdf')
    if os.path.abspath(unit)==os.path.abspath(target):
        raise ValueError('output must not overwrite the source PDF')
    if os.path.exists(target) and not force:
        print('SKIP (output exists, use --force to redo):',name,flush=True);return
    fd,tmp=tempfile.mkstemp(prefix='rendered_',suffix='.pdf',dir=out_dir)
    os.close(fd)
    try:
        n,pairs,blank,ads=rendered.analyse_document(unit,max_distance,align_height,remove_ads,ocr_ads,corner_page_numbers)
        removed=sorted(set(blank)|set(ads))
        rendered.write_pdf(unit,tmp,pairs,align_height,removed)
        rendered.verify_spreads(unit,tmp,pairs,delete_pages=removed)
        os.replace(tmp,target)
        print('OK',name,':',n,'input pages,',len(pairs),'spreads,',len(blank),'blank,',len(ads),'ads ->',target,flush=True)
    finally:
        if os.path.exists(tmp):os.remove(tmp)


def main():
    sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='folders of images and/or PDF files')
    ap.add_argument('--out', help='output folder (default: <first input dir>/arranged)')
    ap.add_argument('--seam', choices=('fast', 'full'), default='full', help='full-resolution edges by default; fast uses reduced images')
    ap.add_argument('--no-trim', action='store_true', help='do not trim white borders')
    ap.add_argument('--no-overlap', action='store_true', help='do not look for overlapping pages')
    ap.add_argument('--gaps', help='JSON file listing pairs with a missing band between them (see gap_repair.py)')
    ap.add_argument('--force', action='store_true', help='redo books whose output PDF already exists')
    ap.add_argument('--rendered-pdf', action='store_true', help='analyse PDF page renderings, preserving complex page content')
    ap.add_argument('--remove-ads', action='store_true', help='remove known ad templates in rendered-PDF mode')
    ap.add_argument('--ocr-ads', action='store_true', help='OCR near-matching ad candidates in rendered-PDF mode (Windows)')
    ap.add_argument('--max-distance', type=int, default=1, help='maximum page distance for rendered-PDF spread candidates')
    ap.add_argument('--align-height', action='store_true', help='equalise spread heights proportionally in rendered-PDF mode')
    ap.add_argument('--corner-page-numbers', action='store_true', help='match facing pages using printed corner page numbers')
    a = ap.parse_args()
    if a.ocr_ads and not a.remove_ads: ap.error('--ocr-ads requires --remove-ads')
    if (a.remove_ads or a.ocr_ads or a.max_distance!=1 or a.align_height or a.corner_page_numbers) and not a.rendered_pdf:
        ap.error('ad, page-distance and alignment options require --rendered-pdf')
    if a.max_distance<1: ap.error('--max-distance must be at least 1')
    L.OVERLAP = not a.no_overlap
    for u in a.inputs:
        if u.lower().endswith('.zip'):
            sys.exit('zip files are not accepted, unpack them first: ' + u)
    first = os.path.abspath(a.inputs[0].rstrip('\\/'))
    out = a.out or os.path.join(os.path.dirname(first), 'arranged')
    os.makedirs(out, exist_ok=True)
    for u in a.inputs:
        if a.rendered_pdf and os.path.isfile(u) and u.lower().endswith('.pdf'):
            process_rendered(u,out,a.force,a.remove_ads,a.ocr_ads,a.max_distance,a.align_height,a.corner_page_numbers)
        else:
            process(u, out, a.seam, not a.no_trim, a.gaps, a.force)


if __name__ == '__main__':
    main()
