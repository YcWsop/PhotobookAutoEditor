"""机位、打光与相机参数的取证（与 analyze_film.py 配套，只算数，不下结论）。

用法:
    python analyze_light.py 图片 --face x0,y0,x1,y1 [--eye x0,y0,x1,y1 --eye ...] [--subject x0,y0,x1,y1]
框都按原图坐标给，先用 grid.py 定位：
    --face     脸部：额头到下巴、左右脸颊之间（带进一点头发没关系，肤色掩膜会去掉）
    --eye      黑眼珠（虹膜）的外接框，每只眼一个，可重复
    --subject  人物整体外接框，用来区分主体与背景
不给框时只做全画面的项目（焦点分布、竖线汇聚、暗角、影调）。
输出 reports/<名>_light.json 与 <名>_light.png。检查图三栏：
    左  原图 + 主光方向箭头（黄，指向光来的方向）+ 用到的竖直线（橙）+ 脸框/主体框
    中  边缘宽度热图（红=清晰，蓝=虚，灰=没有可测边缘）
    右  脸部放大：肤色掩膜边界（绿）、黑眼珠框（青）、检出的眼神光（红圈）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_film import load, find_border, srgb_to_lin, lin_to_lab, REPORTS  # noqa: E402

Y_W = np.array([0.2126, 0.7152, 0.0722])


def clock(dx, dy_up):
    """平面方向 -> 钟点（12 点在上，3 点在画面右）。"""
    ang = np.degrees(np.arctan2(dx, dy_up)) % 360
    h = round(ang / 30) % 12
    return 12 if h == 0 else h


def crop(arr, box):
    x0, y0, x1, y1 = box
    return arr[max(0, y0):y1, max(0, x0):x1]


# ---------- 脸部受光 ----------
def skin_mask(lab, lin, box):
    """脸框的内切椭圆 + 宽松的肤色色相/彩度。
    不用颜色收紧：印刷品里暗面皮肤和深棕头发的颜色几乎一样（实测 L≈26、色相≈28° 两者重合），
    靠颜色分不开，只能靠形状——头发多在框的四角和边缘，椭圆把它们切掉，暗面皮肤留在椭圆里。"""
    sl = crop(lab, box)
    L, a, b = sl[..., 0], sl[..., 1], sl[..., 2]
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ell = ((xx + 0.5 - w / 2) / (0.46 * w)) ** 2 + ((yy + 0.5 - h / 2) / (0.48 * h)) ** 2 <= 1
    hue = np.degrees(np.arctan2(b, a))
    C = np.hypot(a, b)
    m = ell & (L > 12) & (L < 98) & (C > 4) & (C < 65) & (hue > 5) & (hue < 100)
    return ndi.binary_opening(m, iterations=1)


SYSTEM_GAMMA = 1.5   # 反转片 + 印刷的整体反差（画面 log 亮度差 ≈ 场景 log 照度差 × 1.5），用来把画面光比折回场景


def face_light(lab, lin, Y, box):
    sl, sY, sn = crop(lab, box), crop(Y, box), crop(lin, box)
    h, w = sY.shape
    if h < 12 or w < 12:
        return {"说明": "脸部框太小"}, None, None
    L, a, b = sl[..., 0], sl[..., 1], sl[..., 2]
    skin = skin_mask(lab, lin, box)
    if skin.sum() < 60:
        return {"说明": "框内肤色像素太少"}, None, skin
    fw = float(w)
    sm = ndi.gaussian_filter(sY, max(0.8, fw / 70))            # 压掉颗粒、网点
    logY = np.log2(np.maximum(sm, 1e-4))
    yy, xx = np.mgrid[0:h, 0:w]
    xn, yn = (xx - w / 2) / fw, (yy - h / 2) / fw
    A = np.c_[np.ones(skin.sum()), xn[skin], yn[skin]]
    coef, *_ = np.linalg.lstsq(A, logY[skin], rcond=None)
    gx, gy = coef[1], coef[2]                                    # 档 / 脸宽，y 向下为正
    hour = clock(gx, -gy)
    side = "画面右侧" if gx > 0.15 else "画面左侧" if gx < -0.15 else "正面（左右差很小）"
    vert = "偏上方" if gy < -0.15 else "偏下方" if gy > 0.15 else "与脸同高"

    # 光比：沿主光方向，亮侧 1/4 与暗侧 1/4 肤色的亮度中位数之比
    n = np.hypot(gx, gy)
    ux, uy = (gx / n, gy / n) if n > 1e-6 else (1.0, 0.0)
    t = xn * ux + yn * uy
    tv, yv = t[skin], sm[skin]
    hi_side = yv[tv >= np.percentile(tv, 75)]
    lo_side = yv[tv <= np.percentile(tv, 25)]
    stops = float(np.log2(np.median(hi_side) / max(np.median(lo_side), 1e-5)))
    scene = stops / SYSTEM_GAMMA
    p10, p90 = np.percentile(sY[skin], [10, 90])
    spread = float(np.log2(max(p90, 1e-4) / max(p10, 1e-4)))
    if scene < 0.5:
        rdesc = "平光"
    elif scene < 1.2:
        rdesc = "柔和，约 2:1"
    elif scene < 2.0:
        rdesc = "中等，约 3:1 到 4:1"
    else:
        rdesc = "强反差，大于 4:1"

    # 亮面与暗面的颜色。皮肤暗部本身就偏红（皮下散射），反转片和印刷还会放大，
    # 所以"暗面更红"不能说明补光颜色；看线性 RGB 里蓝色所占比例：暗面更蓝才说明补光/环境光更冷。
    q25, q75 = np.percentile(sY[skin], [25, 75])
    lit, shd = skin & (sY >= q75), skin & (sY <= q25)
    da = float(a[lit].mean() - a[shd].mean())
    db = float(b[lit].mean() - b[shd].mean())
    h_lit = float(np.degrees(np.arctan2(b[lit].mean(), a[lit].mean())))
    h_shd = float(np.degrees(np.arctan2(b[shd].mean(), a[shd].mean())))
    dh = h_lit - h_shd
    bn = sn[..., 2] / (sn.sum(-1) + 1e-6)
    dblue = float(np.median(bn[shd]) - np.median(bn[lit]))
    if dblue > 0.02:
        cdesc = "暗面明显更蓝：补光或环境光比主光冷（天空光、阴影处，或钨丝灯主光 + 日光补光）"
    elif dblue < -0.04:
        cdesc = "暗面明显更暖：暖色反射补光（金色反光板、暖墙），或胶片/印刷把暗部推红推得很重"
    else:
        cdesc = "亮暗面冷暖一致：单一光源，或补光与主光同色（暗部偏红属皮肤和胶片的正常现象）"

    # 阴影边缘陡度：硬光（直射太阳、裸闪）在鼻影、下颌处留下陡峭的明暗交界
    inner = ndi.binary_erosion(skin, iterations=max(1, int(fw // 30)))
    gyy, gxx = np.gradient(logY)
    steep = np.hypot(gxx, gyy) * fw
    p95 = float(np.percentile(steep[inner], 95)) if inner.sum() > 30 else None

    res = {
        "主光方向": f"{side}、{vert}，约 {hour} 点钟方向（画面内）",
        "横向亮度差 档/脸宽": round(float(gx), 2),
        "纵向亮度差 档/脸宽(+为下亮)": round(float(gy), 2),
        "光比(沿主光方向两侧)": (f"画面上 {stops:.2f} 档 ≈ {2 ** stops:.1f}:1；折回场景约 {scene:.2f} 档 ≈ "
                          f"{2 ** scene:.1f}:1，{rdesc}"),
        "肤色亮度跨度(90/10 分位)": f"{spread:.2f} 档",
        "亮面-暗面 Δa* Δb* Δ色相°": [round(da, 1), round(db, 1), round(dh, 1)],
        "暗面蓝色占比 - 亮面": round(dblue, 3),
        "亮暗面颜色": cdesc,
        "阴影边缘陡度 p95(档/脸宽，未标定)": None if p95 is None else round(p95, 1),
        "肤色像素": int(skin.sum()),
        "脸部中位亮度 L": round(float(np.median(L[skin])), 1),
    }
    return res, (gx, gy), skin


# ---------- 眼神光 ----------
def catchlights(L, box):
    """眼神光 = 黑眼珠里明显高出周围的亮点。只看局部突出程度，不看绝对亮度：
    印刷品扫描里眼神光常常只有 L 50-70，并不比脸亮。"""
    s = crop(L, box).astype(float)
    h, w = s.shape
    if h < 4 or w < 4:
        return {"说明": "眼睛框太小"}
    med = np.percentile(s, 50)
    dark = s < med
    dark_med = float(np.median(s[dark]))
    peak = s == ndi.maximum_filter(s, 3)
    nb = ndi.median_filter(s, 7)
    near_dark = ndi.binary_dilation(dark, iterations=3)
    cand = peak & (s - nb >= 12) & (s >= dark_med + 18) & near_dark
    cand[0, :] = cand[-1, :] = cand[:, 0] = cand[:, -1] = False
    wgt = np.where(dark, med - s, 0.0)               # 黑眼珠中心：按"有多暗"加权的质心
    yy, xx = np.mgrid[0:h, 0:w]
    icx, icy = (xx * wgt).sum() / wgt.sum(), (yy * wgt).sum() / wgt.sum()
    rad = max(1.0, np.sqrt(dark.sum() / np.pi))
    blobs = []
    for cy, cx in zip(*np.nonzero(cand)):
        lvl = (s[cy, cx] + nb[cy, cx]) / 2
        lab_, _ = ndi.label(s >= lvl)
        reg = lab_ == lab_[cy, cx]
        ys, xs = np.nonzero(reg)
        dx, dy_up = (xs.mean() - icx) / rad, (icy - ys.mean()) / rad
        r = float(np.hypot(dx, dy_up))
        blobs.append({
            "位置(相对黑眼珠中心，以半径为 1)": [round(float(dx), 2), round(float(dy_up), 2)],
            "钟点": "正中" if r < 0.3 else clock(dx, dy_up),
            "备注": "在黑眼珠边缘之外，可能是眼白或眼睑反光，需看图确认" if r > 1.0 else "",
            "面积 px": int(reg.sum()), "宽x高": [int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)],
            "峰值 L": round(float(s[cy, cx]), 1), "突出 ΔL": round(float(s[cy, cx] - nb[cy, cx]), 1),
            "绝对坐标": [int(round(box[0] + xs.mean())), int(round(box[1] + ys.mean()))],
        })
    blobs.sort(key=lambda d: -d["突出 ΔL"])
    return {"黑眼珠中心": [round(float(box[0] + icx), 1), round(float(box[1] + icy), 1)],
            "眼神光": blobs[:3] or "无明显眼神光"}


# ---------- 焦点与虚化 ----------
def edge_width_map(L, cell):
    """边缘宽度：对比度够的边缘上，梯度峰值 / 局部明暗差 ≈ 1/边缘宽度（像素）。
    与对比度、纹理多少无关；失焦越厉害边缘越宽。格子里没有可测边缘时记为 NaN
    （本身就是强虚化或大片平坦的信号）。"""
    H, W = L.shape
    g = ndi.gaussian_filter(L, 0.7)
    gy, gx = np.gradient(g)
    G = np.hypot(gx, gy)
    win = max(15, int(min(H, W) / 32) | 1)
    Cn = ndi.maximum_filter(g, win) - ndi.minimum_filter(g, win)
    valid = (Cn > 10) & (G >= 0.8 * ndi.maximum_filter(G, 5)) & (G > 0.5)
    ratio = np.where(valid, G / np.maximum(Cn, 1e-6), np.nan)
    rows, cols = max(1, H // cell), max(1, W // cell)
    width = np.full((rows, cols), np.nan)
    for r in range(rows):
        for c in range(cols):
            v = ratio[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            v = v[np.isfinite(v)]
            if v.size >= 12:
                width[r, c] = 1.0 / np.percentile(v, 90)   # 用格子里最锐的那部分边缘
    return width


def focus_stats(L, subject_box, face_box):
    H, W = L.shape
    short = min(H, W)
    cell = max(16, short // 12)
    width = edge_width_map(L, cell)
    rows, cols = width.shape
    cy, cx = (np.arange(rows) + 0.5) * cell, (np.arange(cols) + 0.5) * cell
    CX, CY = np.meshgrid(cx, cy)

    def inside(box):
        if not box:
            return np.zeros(width.shape, bool)
        x0, y0, x1, y1 = box
        return (CX >= x0) & (CX < x1) & (CY >= y0) & (CY < y1)

    fin = np.isfinite(width)
    k = 1000.0 / short
    res = {"格子大小 px": cell, "单位": "边缘宽度，‰短边（越小越清晰）"}
    if not fin.any():
        res["说明"] = "全画面没有可测边缘"
        return res, (width, cell)
    best = np.unravel_index(np.nanargmin(width), width.shape)
    res["最清晰格中心"] = [int(cx[best[1]]), int(cy[best[0]])]
    res["最清晰格"] = round(float(width[best] * k), 1)
    fm = inside(face_box) & fin
    if fm.any():
        res["脸部"] = round(float(np.median(width[fm]) * k), 1)
    if subject_box:
        sub = inside(subject_box)
        bg = ~sub
        if (sub & fin).any():
            res["主体中位"] = round(float(np.median(width[sub & fin]) * k), 1)
            res["主体最清晰(对焦处)"] = round(float(np.nanmin(np.where(sub & fin, width, np.nan)) * k), 1)
        if bg.any():
            res["背景无可测边缘的格子占比"] = round(float((~fin[bg]).mean()), 2)
            if (bg & fin).any():
                res["背景"] = round(float(np.median(width[bg & fin]) * k), 1)
        # 脸部皮肤本身边缘少且柔，不适合当对焦参照；用主体里最清晰的格子
        ref = res.get("主体最清晰(对焦处)", res["最清晰格"])
        if "背景" in res:
            res["背景/对焦处 宽度比"] = round(res["背景"] / ref, 2)
    return res, (width, cell)


# ---------- 透视与画面 ----------
def vertical_convergence(g):
    """找又长又直的近竖直线（窗框、门框、柱子、墙角），按"倾斜 ~ 横向位置"回归：
    k<0 竖线向上汇聚（相机上仰），k>0 向下汇聚（相机下俯）。截距是整体歪斜。
    窗帘褶、头发也可能被当成直线，所以检查图上会画出用到的每一条线，需人工确认。"""
    H, W = g.shape
    s = max(1.0, min(H, W) / 300)
    gx, gy = ndi.sobel(g, 1), ndi.sobel(g, 0)
    J11 = ndi.gaussian_filter(gx * gx, s)
    J22 = ndi.gaussian_filter(gy * gy, s)
    J12 = ndi.gaussian_filter(gx * gy, s)
    tr = J11 + J22
    coh = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / np.maximum(tr, 1e-12)
    phi = 0.5 * np.arctan2(2 * J12, J11 - J22)     # 梯度主方向，0 = 水平梯度 = 竖直的边
    m = (np.abs(phi) < np.radians(12)) & (tr > np.percentile(tr, 80)) & (coh > 0.8)
    edge = max(4, int(0.02 * W))                    # 画面/照片自身的边界不算
    m[:, :edge] = False
    m[:, -edge:] = False
    lab_, _ = ndi.label(m, np.ones((3, 3)))
    lines = []
    for i, sl in enumerate(ndi.find_objects(lab_), 1):
        if sl is None or (sl[0].stop - sl[0].start) < 0.12 * H:
            continue
        ys, xs = np.nonzero(lab_[sl] == i)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        rows_u = np.unique(ys)
        cxs = np.array([xs[ys == r].mean() for r in rows_u])
        if np.median([np.ptp(xs[ys == r]) + 1 for r in rows_u]) > max(6, 0.02 * W):
            continue                                   # 太粗，不是一条线
        A = np.c_[np.ones(len(rows_u)), rows_u.astype(float)]
        (a0, b0), *_ = np.linalg.lstsq(A, cxs, rcond=None)
        rms = float(np.sqrt(np.mean((cxs - (a0 + b0 * rows_u)) ** 2)))
        if rms > 1.2:
            continue                                   # 不够直
        y0, y1 = int(rows_u.min()), int(rows_u.max())
        lines.append({"x": float(a0 + b0 * (y0 + y1) / 2), "lean": float(-b0), "len": y1 - y0,
                      "seg": [round(float(a0 + b0 * y0), 1), y0, round(float(a0 + b0 * y1), 1), y1]})
    segs = [ln["seg"] for ln in lines]
    if len(lines) < 3:
        return {"说明": f"只找到 {len(lines)} 条又长又直的竖线，不足以判断透视", "线": segs}
    xn = np.array([(ln["x"] - W / 2) / W for ln in lines])
    lean = np.array([ln["lean"] for ln in lines])
    wgt = np.array([ln["len"] for ln in lines], float)
    if xn.std() < 0.1:
        return {"说明": "竖线都挤在画面同一处，无法判断汇聚", "线": segs}
    A = np.c_[np.ones_like(xn), xn] * np.sqrt(wgt)[:, None]
    (s0, k), *_ = np.linalg.lstsq(A, lean * np.sqrt(wgt), rcond=None)
    if abs(k) < 0.03:
        d = "竖线基本平行：相机基本水平（平视，或用了移轴/后期校正）"
    elif k < 0:
        d = "竖线向上汇聚：相机上仰"
    else:
        d = "竖线向下汇聚：相机下俯"
    tilt = {f"焦距=画面宽×{F}": round(float(np.degrees(np.arctan(F * abs(k)))), 1) for F in (1, 2, 3)}
    return {"汇聚系数 k": round(float(k), 3), "整体歪斜 °": round(float(np.degrees(np.arctan(s0))), 2),
            "直线数": len(lines), "判断": d, "俯仰角估计 °": tilt, "线": segs}


def frame_stats(Y, L):
    H, W = Y.shape
    ph, pw = max(4, H // 8), max(4, W // 8)
    corners = [Y[:ph, :pw], Y[:ph, -pw:], Y[-ph:, :pw], Y[-ph:, -pw:]]
    cen = Y[H * 35 // 100: H * 65 // 100, W * 35 // 100: W * 65 // 100]
    vig = float(np.log2(max(np.mean([c.mean() for c in corners]), 1e-5) / max(cen.mean(), 1e-5)))
    med = float(np.median(L))
    key = "低调（大面积暗部）" if med < 30 else "高调（大面积亮部）" if med > 70 else "中间调为主"
    return {"四角相对中心 档(背景均匀时才代表暗角)": round(vig, 2),
            "L 中位": round(med, 1), "影调": key}


def subject_vs_bg(L, sub_box, face_box):
    if not sub_box:
        return None
    m = np.zeros(L.shape, bool)
    x0, y0, x1, y1 = sub_box
    m[max(0, y0):y1, max(0, x0):x1] = True
    bg = L[~m]
    if bg.size < 100:
        return None
    res = {"背景 L 中位": round(float(np.median(bg)), 1),
           "背景 L 90 分位": round(float(np.percentile(bg, 90)), 1)}
    ref = float(np.median(crop(L, face_box))) if face_box else float(np.median(L[m]))
    res["参照(脸或主体) L 中位"] = round(ref, 1)
    diff = res["背景 L 中位"] - ref
    res["判断"] = ("背景比脸亮：逆光，或背景单独打亮" if diff > 8 else
                 "背景比脸暗很多：光只照人、背景落暗（影棚低调，或人在窗光里、背景在暗处）" if diff < -25 else
                 "背景与脸亮度接近")
    return res


# ---------- 镜头：距离、光圈 ----------
LENSES = {  # 画幅: (长边 mm, 该画幅常见人像焦距 mm)
    "135": (36.0, [50, 85, 105, 135]),
    "6x4.5": (56.0, [80, 150]),
    "6x7": (69.5, [105, 165, 200]),
}


def optics(face_box, img_long_px, head_cm, bokeh, head_px=None):
    """脸的大小 -> 各画幅/焦距对应的拍摄距离；背景光斑直径 -> 镜头入瞳（光圈口径）下限。
    背景在无穷远时：光斑直径 = 入瞳直径 × 放大率，所以 入瞳 = 光斑像素 / 脸高像素 × 真实脸高，
    与画幅、焦距都无关。背景越近，光斑越小，算出的入瞳就越偏小，所以它是下限。
    图片若是从原底片裁切出来的，真实距离比表中更远。"""
    face_px = head_px or (face_box[3] - face_box[1])
    H = head_cm * 10.0
    res = {"假设": f"发际线到下巴 {face_px}px = {head_cm:g} cm；图片长边 = 底片长边（未裁切）"}
    D = None
    if bokeh:
        lo, hi = bokeh
        D = (lo / face_px * H, hi / face_px * H)
        res["入瞳直径下限 mm"] = [round(D[0], 1), round(D[1], 1)]
    table = {}
    for fmt, (long_mm, fls) in LENSES.items():
        m = face_px * (long_mm / img_long_px) / H          # 放大率
        for f in fls:
            s = f * (1 + 1 / m) / 1000.0                  # 物距 m
            row = {"距离 m": round(s, 2)}
            if D:
                row["光圈不小于(数值不大于)"] = f"f/{f / D[1]:.1f} ~ f/{f / D[0]:.1f}"
            table[f"{fmt} {f}mm"] = row
    res["各镜头对应"] = table
    return res


# ---------- 检查图 ----------
def sheet(rgb, face_box, gvec, skin, eye_boxes, eyes, sub_box, vlines, focus_maps, out):
    H, W, _ = rgb.shape
    s = 640 / max(H, W)
    tw, th = round(W * s), round(H * s)
    im = Image.fromarray((rgb * 255).astype(np.uint8)).resize((tw, th), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    S = lambda b: [round(v * s) for v in b]
    for seg in vlines:
        d.line(S(seg), fill=(255, 120, 0), width=2)
    if sub_box:
        d.rectangle(S(sub_box), outline=(80, 140, 255), width=2)
    if face_box:
        d.rectangle(S(face_box), outline=(0, 255, 0), width=2)
        if gvec is not None:
            gx, gy = gvec
            n = max(np.hypot(gx, gy), 1e-6)
            cx, cy = (face_box[0] + face_box[2]) / 2 * s, (face_box[1] + face_box[3]) / 2 * s
            Lr = (face_box[2] - face_box[0]) * s * 0.9
            ex, ey = cx + gx / n * Lr, cy + gy / n * Lr       # 箭头指向光来的方向
            d.line([(cx, cy), (ex, ey)], fill=(255, 230, 0), width=3)
            d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(255, 230, 0))

    # 热图：边缘宽度，红=清晰，蓝=虚，灰=无可测边缘
    width, cell = focus_maps
    base = Image.fromarray((rgb * 255).astype(np.uint8)).resize((tw, th)).convert("L").convert("RGB")
    if np.isfinite(width).any():
        lo, hi = np.nanpercentile(width, 5), np.nanpercentile(width, 95)
        v = np.nan_to_num(np.clip((width - lo) / max(hi - lo, 1e-6), 0, 1), nan=0.0)
        rgbm = np.zeros(width.shape + (3,), np.uint8)
        rgbm[..., 0] = ((1 - v) * 255).astype(np.uint8)
        rgbm[..., 2] = (v * 220).astype(np.uint8)
        rgbm[~np.isfinite(width)] = (60, 60, 60)
        heat = Image.fromarray(rgbm).resize((round(width.shape[1] * cell * s), round(width.shape[0] * cell * s)),
                                            Image.NEAREST)
        base.paste(Image.blend(base.crop((0, 0) + heat.size), heat, 0.55), (0, 0))

    panels = [im, base]
    if face_box:
        x0, y0, x1, y1 = face_box
        fz = max(1, 320 // max(x1 - x0, y1 - y0))
        fc = Image.fromarray((crop(rgb, face_box) * 255).astype(np.uint8))
        fc = fc.resize((fc.width * fz, fc.height * fz), Image.NEAREST)
        if skin is not None:
            edge = skin ^ ndi.binary_erosion(skin)
            ov = Image.fromarray((edge * 255).astype(np.uint8)).resize(fc.size, Image.NEAREST)
            fc.paste(Image.new("RGB", fc.size, (0, 255, 0)), (0, 0), ov)
        fd = ImageDraw.Draw(fc)
        for b, e in zip(eye_boxes, eyes):
            fd.rectangle([(b[0] - x0) * fz, (b[1] - y0) * fz, (b[2] - x0) * fz, (b[3] - y0) * fz],
                         outline=(0, 230, 230))
            if isinstance(e.get("眼神光"), list):
                for bl in e["眼神光"]:
                    x, y = bl["绝对坐标"]
                    X, Yp = (x - x0 + 0.5) * fz, (y - y0 + 0.5) * fz
                    fd.ellipse([X - 6, Yp - 6, X + 6, Yp + 6], outline=(255, 0, 0), width=2)
        panels.append(fc)
    Wt = sum(p.width for p in panels) + 20 * (len(panels) - 1)
    out_im = Image.new("RGB", (Wt, max(p.height for p in panels)), (16, 16, 16))
    x = 0
    for p in panels:
        out_im.paste(p, (x, 0))
        x += p.width + 20
    out_im.save(out)


def parse_box(t):
    return tuple(int(v) for v in t.split(",")) if t else None


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--face")
    ap.add_argument("--eye", action="append", default=[])
    ap.add_argument("--subject")
    ap.add_argument("--bokeh", help="背景光斑（虚化的点光源）直径，原图像素，可给范围如 15-35")
    ap.add_argument("--head-cm", type=float, default=18.0, help="发际线到下巴的真实长度，默认 18 cm（成年女性约 17-19）")
    ap.add_argument("--head-px", type=float, help="画面里发际线到下巴的像素长度；默认用脸框高。刘海遮住发际线时用 眼睛到下巴 ÷ 0.63")
    ar = ap.parse_args(argv)

    path = Path(ar.image)
    rgb, exif, _, _, _ = load(path)
    (l, t, r, b), _ = find_border(rgb)
    if (r - l) > 100 and (b - t) > 100:
        rgb = rgb[t:b, l:r]
    else:
        l = t = 0
    sh = lambda bx: None if not bx else (bx[0] - l, bx[1] - t, bx[2] - l, bx[3] - t)
    face, sub = sh(parse_box(ar.face)), sh(parse_box(ar.subject))
    eye_boxes = [sh(parse_box(e)) for e in ar.eye]

    lin = srgb_to_lin(rgb)
    lab = lin_to_lab(lin)
    Y = lin @ Y_W
    L = lab[..., 0]

    rep = {"文件": path.name, "去边偏移": [l, t]}
    gvec = skin = None
    if face:
        rep["脸部受光"], gvec, skin = face_light(lab, lin, Y, face)
    eyes = [catchlights(L, e) for e in eye_boxes]
    if eyes:
        rep["眼神光"] = eyes
    rep["焦点与虚化"], fmaps = focus_stats(L, sub, face)
    vc = vertical_convergence(L / 100.0)
    rep["竖线汇聚"] = vc
    rep["画面"] = frame_stats(Y, L)
    sb = subject_vs_bg(L, sub, face)
    if sb:
        rep["主体与背景"] = sb
    if face:
        bk = None
        if ar.bokeh:
            parts = [float(v) for v in ar.bokeh.split("-")]
            bk = (parts[0], parts[-1])
        rep["镜头估算"] = optics(face, max(rgb.shape[:2]), ar.head_cm, bk, ar.head_px)
    keep = ("Make", "Model", "LensModel", "FocalLength", "FNumber", "ExposureTime", "ISOSpeedRatings")
    rep["EXIF(翻拍设备，不是原始胶片相机)"] = {k: exif[k] for k in keep if k in exif}

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{path.stem}_light.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet(rgb, face, gvec, skin, eye_boxes, eyes, sub, vc.get("线", []), fmaps, REPORTS / f"{path.stem}_light.png")

    print(f"== {path.name}")
    fl = rep.get("脸部受光")
    if fl and "主光方向" in fl:
        dd = fl["亮面-暗面 Δa* Δb* Δ色相°"]
        print(f"   主光: {fl['主光方向']}；光比 {fl['光比(沿主光方向两侧)']}（肤色跨度 {fl['肤色亮度跨度(90/10 分位)']}）")
        print(f"   亮暗面: Δa*={dd[0]:+.1f} Δb*={dd[1]:+.1f} Δ色相={dd[2]:+.1f}° 暗面蓝占比差 "
              f"{fl['暗面蓝色占比 - 亮面']:+.3f}，{fl['亮暗面颜色']}")
        print(f"   阴影边缘陡度 {fl['阴影边缘陡度 p95(档/脸宽，未标定)']}  肤色像素 {fl['肤色像素']}")
    elif fl:
        print(f"   脸部: {fl}")
    for i, e in enumerate(eyes):
        cl = e.get("眼神光")
        if isinstance(cl, list):
            print(f"   眼{i + 1} 眼神光: " + "；".join(
                f"{c['钟点']}{'' if c['钟点'] == '正中' else '点'} 偏移{c['位置(相对黑眼珠中心，以半径为 1)']} "
                f"面积{c['面积 px']}px 峰值L{c['峰值 L']} 突出{c['突出 ΔL']}"
                + (f"（{c['备注']}）" if c["备注"] else "") for c in cl))
        else:
            print(f"   眼{i + 1}: {cl or e.get('说明')}")
    print(f"   焦点: {rep['焦点与虚化']}")
    print(f"   竖线: { {k: v for k, v in vc.items() if k != '线'} }")
    print(f"   画面: {rep['画面']}")
    if sb:
        print(f"   主体/背景: {sb}")
    op = rep.get("镜头估算")
    if op:
        if "入瞳直径下限 mm" in op:
            print(f"   入瞳直径下限: {op['入瞳直径下限 mm']} mm")
        print("   镜头: " + "；".join(f"{k} {v['距离 m']}m" + (f" {v['光圈不小于(数值不大于)']}" if len(v) > 1 else "")
                                   for k, v in op["各镜头对应"].items()))


if __name__ == "__main__":
    main(sys.argv[1:])
