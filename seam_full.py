"""Full-resolution seam test: the ORIGINAL rule (2-px edge strips of the full picture), kept next to the fast reduced-scale
`seam_match` of photobook_lib. Slower (every page is decoded at full size) but needs no reduction.
Selected with `seam_load.FULL = True` (auto.py --seam full). A CUDA version is planned, not written."""
import numpy as np

EDGE_W = 16       # edge columns kept per side: enough for the ragged-cut retry to skip the scan's bright sliver
MAX_TRIM = 12     # most columns the retry may cut from one side of the seam


def edges(im):
    """full-size PIL image -> the 2 outermost columns on each side, gray and RGB (all the rule needs), plus a wider
    gray strip for edge_match_trim"""
    rgb = np.asarray(im.convert('RGB'))
    g = np.asarray(im.convert('L'))
    return dict(gL=g[:, :2].copy(), gR=g[:, -2:].copy(), eL=rgb[:, :2].copy(), eR=rgb[:, -2:].copy(),
                gLw=g[:, :EDGE_W].copy(), gRw=g[:, -EDGE_W:].copy())


def _aligned(A, B, thr=0.6, smooth_ok=False):
    """colour, row-for-row alignment: seam difference at the true alignment < thr x the difference with B slid 30-40 rows"""
    a = A['eR'].astype(np.float32).mean(axis=1)
    b = B['eL'].astype(np.float32).mean(axis=1)
    h = len(a)
    if h < 200:
        return True

    def d(s):
        x, y = (a[s:], b[:h - s]) if s >= 0 else (a[:h + s], b[-s:])
        return float(np.abs(x - y).mean())
    far = float(np.median([d(-40), d(-30), d(30), d(40)]))
    if d(0) < thr * far:
        return True
    if not smooth_ok:
        return False
    ctrl = float(np.abs(a - np.roll(b, h // 3, axis=0)).mean())
    return d(0) < 5.6 and d(0) < 0.25 * ctrl


def edge_match(A, B, align_thr=0.6, smooth_ok=False):
    """True if A's right edge continues into B's left edge. Candidate: 2-px gray strips close (< 12, and < 0.3 x control shifted by h/3)
    or seam jump <= 1.5 x the picture's own column change; then it must also pass _aligned()."""
    if A['h'] != B['h']:
        return False, 1e9
    gr, gl = A['gR'].astype(np.float32), B['gL'].astype(np.float32)
    ar, bl = gr.mean(axis=1), gl.mean(axis=1)
    if ar.std() < 6 or bl.std() < 6:
        return False, 1e9
    d = np.abs(ar - bl).mean()
    shift = max(len(ar) // 3, 7)
    ok = d < 12 and d < 0.3 * np.abs(ar - np.roll(bl, shift)).mean()
    if not ok:
        seam = np.abs(gr[:, -1] - gl[:, 0]).mean()
        internal = (np.abs(gr[:, -1] - gr[:, -2]).mean() + np.abs(gl[:, 0] - gl[:, 1]).mean()) / 2 + 1.0
        ctrl1 = np.abs(gr[:, -1] - np.roll(gl[:, 0], shift)).mean()
        if seam < 1.5 * internal and seam < 0.3 * ctrl1:
            ok, d = True, min(d, seam)
    if ok and not _aligned(A, B, align_thr, smooth_ok):
        return False, 1e9
    return ok, float(d)


def _strip_rows(strip, cut, side, h):
    """the 2 columns just inside `cut` discarded columns, as one gray row profile of length h (resampled when the
    two halves were scanned at different sizes; arrange() scales both to the page height)"""
    s = strip[:, -2 - cut:-cut] if (side == 'r' and cut) else (strip[:, -2:] if side == 'r' else strip[:, cut:cut + 2])
    p = np.asarray(s, dtype=np.float32).mean(axis=1)
    if len(p) != h:
        p = np.interp(np.linspace(0, len(p) - 1, h), np.arange(len(p)), p).astype(np.float32)
    return p


def _aligned_rows(a, b, thr=0.6):
    """same test as _aligned, on row profiles that are already the same length"""
    h = len(a)
    if h < 200:
        return True

    def d(s):
        x, y = (a[s:], b[:h - s]) if s >= 0 else (a[:h + s], b[-s:])
        return float(np.abs(x - y).mean())
    far = float(np.median([d(-40), d(-30), d(30), d(40)]))
    return d(0) < thr * far


def edge_match_trim(A, B, align_thr=0.6, max_trim=MAX_TRIM):
    """Second chance for a picture cut in two whose cut edge carries the scan's ragged bright sliver, or whose halves
    were scanned at different sizes -- both make the plain edge_match refuse a true spread.
    Cut up to max_trim columns at each side of the seam, compare the 2 columns just inside, and demand the same
    row-for-row alignment as edge_match. -> (ok, d, trimA, trimB); the trims are in pixels of each original picture.
    Found on a 220-page book: 15 true spreads the plain rule had left apart, none of them even reached the review queue."""
    if 'gRw' not in A or 'gLw' not in B:
        return False, 1e9, 0, 0
    ha, hb = A['gRw'].shape[0], B['gLw'].shape[0]
    if ha < 200 or hb < 200:
        return False, 1e9, 0, 0
    if abs((A['w'] / A['h']) / (B['w'] / B['h']) - 1) > 0.12:      # not the two halves of one picture
        return False, 1e9, 0, 0
    h = max(ha, hb)
    lefts = [_strip_rows(A['gRw'], k, 'r', h) for k in range(max_trim + 1)]
    rights = [_strip_rows(B['gLw'], k, 'l', h) for k in range(max_trim + 1)]
    shift = max(h // 3, 7)
    n = max_trim + 1
    D = np.full((n, n), 1e9, np.float32)      # D[ta, tb] = mean abs difference of the two strips
    for ta, a in enumerate(lefts):
        for tb, b in enumerate(rights):
            D[ta, tb] = np.abs(a - b).mean()
    best = None
    for ta, a in enumerate(lefts):
        if a.std() < 6:
            continue
        for tb, b in enumerate(rights):
            if ta + tb > max_trim + 4 or (ta == 0 and tb == 0 and ha == hb):
                continue                       # (0,0) with equal heights is exactly what edge_match already refused
            if b.std() < 6:
                continue
            d0 = float(D[ta, tb])
            if d0 >= 12 or d0 >= 0.3 * float(np.abs(a - np.roll(b, shift)).mean()):
                continue
            # The cut edge is a boundary: one column further out is the scan's bright sliver and fits clearly worse.
            # Without that step the "match" is just two smooth neighbours (e.g. an overlapping pair) sliding along
            # each other; that case belongs to overlap.py, which cuts the duplicate band properly.
            if ta and not d0 < 0.6 * D[ta - 1, tb]:
                continue
            if tb and not d0 < 0.6 * D[ta, tb - 1]:
                continue
            if not _aligned_rows(a, b, align_thr):
                continue
            key = (ta + tb, d0)               # prefer cutting the fewest columns
            if best is None or key < best[0]:
                best = (key, d0, ta, tb)
    if best is None:
        return False, 1e9, 0, 0
    return True, best[1], best[2], best[3]


GUTTER_MIN, GUTTER_MAX = 3, 12     # width (columns) of the white scan margin each half keeps at a cut through the gutter
GUTTER_D0, GUTTER_RATIO = 25.0, 0.35


def white_run(strip, edge):
    """columns of near-white margin counted inwards from the outer edge of a gray strip (rows x columns)"""
    cols = strip[:, ::-1] if edge == 'r' else strip
    m, s = cols.mean(axis=0), cols.std(axis=0)
    n = 0
    while n < cols.shape[1] and m[n] >= 232 and s[n] < 12:
        n += 1
    return n


def gutter_match(A, B, margins=None):
    """A | B cut through a printed gutter: each half keeps a thin pure-white scan margin (3-12 columns) at the cut and none
    at its outer edge; beyond the margins the picture must continue (colour of 3-column bands equal, and far better than
    B slid by a third of the height). Those margins fill the 2-px seam strips, so edge_match / edge_match_trim see only white
    -- and once the margins are trimmed off (auto.prepare does that before any seam test) they see a flat skin/wall colour
    with no row structure and refuse true spreads just the same.
    The evidence is weaker than a row-aligned seam (a close-up page next to a full-body page can pass), so this is only
    ever used to QUEUE a pair or to check the order of a pair somebody already decided to merge, never to merge on its own.
    margins: (A's right, B's left, A's left, B's right) white columns that were ALREADY trimmed off the pictures; None = the
    margins are still on the pictures and are measured here.
    -> (ok, d0/ctrl, cut columns of A's right edge, cut columns of B's left edge)"""
    no = (False, 1e9, 0, 0)
    if 'gRw' not in A or 'gLw' not in B or A['h'] != B['h']:
        return no
    h = A['gRw'].shape[0]
    if h < 200 or B['gLw'].shape[0] != h:
        return no
    gA, gB = A['gRw'].astype(np.float32), B['gLw'].astype(np.float32)
    if margins is None:
        wr, wl = white_run(gA, 'r'), white_run(gB, 'l')
        outer = white_run(A['gLw'].astype(np.float32), 'l'), white_run(B['gRw'].astype(np.float32), 'r')
        c0a, c0b = wr + 1, wl + 1                  # start one column past the margin: its last column is half white
    else:
        wr, wl, *outer = margins
        c0a = c0b = 1                              # the margin is gone, its half-white column is the first one left
    if not (GUTTER_MIN <= wr <= GUTTER_MAX and GUTTER_MIN <= wl <= GUTTER_MAX) or abs(wr - wl) > 3:
        return no
    if max(outer) > 1:
        return no                                  # a page with a white frame on every side is not half of a spread
    shift = max(h // 3, 7)
    best = None
    for ca in range(c0a, c0a + 3):
        for cb in range(c0b, c0b + 3):
            if ca + 3 > EDGE_W or cb + 3 > EDGE_W:
                continue
            a = gA[:, EDGE_W - ca - 3:EDGE_W - ca].mean(axis=1)
            b = gB[:, cb:cb + 3].mean(axis=1)
            d0 = float(np.abs(a - b).mean())
            if best is None or d0 < best[0]:
                best = (d0, float(np.abs(a - np.roll(b, shift)).mean()), ca, cb)
    if best is None:
        return no
    d0, ctrl, ca, cb = best
    ratio = d0 / max(ctrl, 1e-3)
    return (d0 < GUTTER_D0 and ratio < GUTTER_RATIO), ratio, ca, cb


def white_line_cut(L, R):
    """(columns to cut from L's right edge, from R's left edge) so that no white line is left where two halves meet.
    A margin of 2-12 pure-white columns (plus the half-white column after it) is removed on each side that has one;
    a strip that is white all the way in (white backdrop) is left alone, its width cannot be told."""
    if 'gRw' not in L or 'gLw' not in R:
        return 0, 0
    cuts = []
    for strip, edge in ((L['gRw'], 'r'), (R['gLw'], 'l')):
        n = white_run(strip.astype(np.float32), edge)
        cuts.append(n + 1 if 2 <= n <= GUTTER_MAX else (light_line(strip, edge) if n < 2 else 0))
    return tuple(cuts)


def light_line(strip, edge):
    """columns to cut for a thin light line (1-3 columns of bleached gutter, brighter than the picture behind it over most of
    the height) at the outer edge of a strip: the line plus the half-lit column after it; 0 if there is none"""
    cols = (strip[:, ::-1] if edge == 'r' else strip).astype(np.float32)
    m = np.median(cols, axis=0)
    base = float(np.median(m[3:11]))
    k = 0
    while k < 3 and m[k] > base + 18:
        k += 1
    if k == 0:
        return 0
    return k + 1 if abs(float(m[k]) - base) > 5 else k


_RANK = {'plain': 0, 'trim': 1, 'gutter': 2}


def seam_verdict(X, Y):
    """how well X | Y fits: (kind, score, trim of X, trim of Y) for the first rule that accepts it, else None"""
    ok, d = edge_match(X, Y)
    if ok:
        return 'plain', d, 0, 0
    ok, d, tx, ty = edge_match_trim(X, Y)
    if ok:
        return 'trim', d, tx, ty
    ok, r, tx, ty = gutter_match(X, Y)
    if ok:
        return 'gutter', r, tx, ty
    return None


def orient(A, B):
    """Which way round do two neighbouring halves fit? Both orders are always tried.
    -> ('ab' | 'ba' | None, verdict of the chosen order); None means neither order passes any rule."""
    f, r = seam_verdict(A, B), seam_verdict(B, A)
    if f and (not r or (_RANK[f[0]], f[1]) <= (_RANK[r[0]], r[1])):
        return 'ab', f
    if r:
        return 'ba', r
    return None, None
