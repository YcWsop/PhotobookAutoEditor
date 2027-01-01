"""读出写真 PDF（或 cbz/zip、图片）里残留的拍摄参数：EXIF，以及 Lightroom/Photoshop 写的 XMP。只读，不改文件。

用法:
    python read_exif.py 书.pdf              # 均匀抽 6 张
    python read_exif.py 书.pdf --n 0        # 全部图片
    python read_exif.py a.cbz b.jpg         # 也可以给压缩包或单张图片
PDF 通常原样嵌入 JPEG，所以原图带 EXIF 就读得到；出版社排版导出、平台转码、纸书扫描一般都没有。
型号是 CanoScan 之类时，那是扫描仪，不是拍摄用的相机。
"""
import argparse
import io
import re
import sys
import zipfile
import zlib
from pathlib import Path

from PIL import Image, ExifTags

IMG = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
EXIF_KEYS = {"Make": "厂商", "Model": "机型", "LensModel": "镜头", "FocalLength": "焦距", "FNumber": "光圈",
             "ExposureTime": "快门", "ISOSpeedRatings": "ISO", "DateTimeOriginal": "拍摄时间", "Software": "软件"}
XMP_KEYS = {"tiff:Make": "厂商", "tiff:Model": "机型", "exifEX:LensModel": "镜头", "aux:Lens": "镜头",
            "exif:FocalLength": "焦距", "exif:FNumber": "光圈", "exif:ExposureTime": "快门",
            "exif:DateTimeOriginal": "拍摄时间", "xmp:CreatorTool": "软件", "crs:WhiteBalance": "LR白平衡",
            "crs:Temperature": "LR色温", "crs:Tint": "LR色调", "crs:Exposure2012": "LR曝光"}


def num(v):
    """'28/10' 或 IFDRational -> float"""
    a, _, b = str(v).partition("/")
    try:
        return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        return None


def show(name, v):
    x = num(v) if name in ("焦距", "光圈", "快门") else None
    if not x:
        return str(v).strip("\x00 ")[:80]
    return {"焦距": f"{x:g}mm", "光圈": f"f/{x:g}", "快门": f"1/{1 / x:.0f}s" if x < 0.4 else f"{x:g}s"}[name]


def read_xmp(data):
    i = data.find(b"<x:xmpmeta")
    if i < 0:
        return {}
    j = data.find(b"</x:xmpmeta>", i)
    t = data[i:j if j > 0 else i + 65536].decode("utf-8", "replace")
    d = {}
    for k, name in XMP_KEYS.items():
        m = re.search(re.escape(k) + r"\s*(?:=\s*\"([^\"]*)\"|>([^<]*)<)", t)
        v = m and (m.group(1) or m.group(2))
        if v and v.strip():
            d.setdefault(name, show(name, v))
    return d


def read_image(data, extra=b""):
    """一张图片的字节 -> (尺寸, 参数)；同一项 EXIF 优先于 XMP。"""
    im = Image.open(io.BytesIO(data))
    d = {**read_xmp(extra), **read_xmp(data)}
    e = im.getexif()
    for ifd in (e, e.get_ifd(0x8769)):
        for k, v in ifd.items():
            name = EXIF_KEYS.get(ExifTags.TAGS.get(k))
            if name and str(v).strip("\x00 "):
                d[name] = show(name, v)
    return im.size, d


def pick(items, n):
    return items if not n or n >= len(items) else [items[i * len(items) // n] for i in range(n)]


def from_pdf(path, n):
    import pikepdf
    with pikepdf.open(path) as pdf:
        ims, seen = [], set()

        def walk(res, page):                              # 按页序找图片，包括 Form 里面的
            for x in (res.get("/XObject") or {}).values():
                if x.objgen != (0, 0) and x.objgen in seen:
                    continue
                seen.add(x.objgen)
                if x.get("/Subtype") == "/Form" and "/Resources" in x:
                    walk(x.Resources, page)
                elif x.get("/Subtype") == "/Image" and int(x.get("/Width", 0)) >= 500:
                    f = x.get("/Filter")
                    f = [str(v) for v in f] if isinstance(f, pikepdf.Array) else [str(f)]
                    if f in (["/DCTDecode"], ["/FlateDecode", "/DCTDecode"]):
                        ims.append((page, x, len(f) == 2))
        for i, p in enumerate(pdf.pages, 1):
            if "/Resources" in p:
                walk(p.Resources, i)
        for page, x, packed in pick(ims, n):
            b = x.read_raw_bytes()
            yield f"第{page}页", zlib.decompress(b) if packed else b, \
                x.Metadata.read_bytes() if "/Metadata" in x else b""


def from_zip(path, n):
    with zipfile.ZipFile(path) as z:
        for name in pick(sorted(i for i in z.namelist() if Path(i).suffix.lower() in IMG), n):
            yield Path(name).name, z.read(name), b""


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="读出写真 PDF / cbz / 图片里残留的拍摄参数")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=6, help="每本抽几张，0 = 全部（默认 6）")
    ar = ap.parse_args(argv)
    for f in map(Path, ar.files):
        ext = f.suffix.lower()
        src = from_pdf(f, ar.n) if ext == ".pdf" else from_zip(f, ar.n) if ext in (".cbz", ".zip") \
            else [(f.name, f.read_bytes(), b"")]
        print(f"== {f.name}")
        total = hit = 0
        for where, data, extra in src:
            total += 1
            try:
                size, d = read_image(data, extra)
            except Exception as e:
                print(f"   {where}: 读不了（{e}）")
                continue
            if d:
                hit += 1
                print(f"   {where} {size[0]}x{size[1]}  " + "  ".join(f"{k}={v}" for k, v in d.items()))
        print(f"   看了 {total} 张，{hit} 张带元数据" + ("" if total else "（没有可读的 JPEG）"))


if __name__ == "__main__":
    main()
