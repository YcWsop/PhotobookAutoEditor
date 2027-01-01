"""胶片翻拍/扫描图的色彩取证：白平衡偏移 + 画幅/颗粒等胶片线索。

用法:
    python analyze_film.py                 # 分析 inbox/ 下所有图片
    python analyze_film.py a.jpg b.tif     # 分析指定文件
输出（reports/ 下，每张图一组）:
    <名>.json        全部数值
    <名>_sheet.png   检查图：缩略图 / 分区直方图 / 中性像素掩膜 / 颗粒块
脚本只给"证据"，结论（胶片型号推测）由人或 AI 看图 + 看数后判断。
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ExifTags

HERE = Path(__file__).resolve().parent
INBOX, REPORTS = HERE / "inbox", HERE / "reports"
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic"}
WORK_SHORT = 1500          # 统一缩放到短边 1500 px 再算颗粒，便于不同扫描分辨率互相比较

# ---------- 色彩基础 ----------
M_RGB2XYZ = np.array([[0.4124, 0.3576, 0.1805],
                      [0.2126, 0.7152, 0.0722],
                      [0.0193, 0.1192, 0.9505]])
D65 = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_lab(lin):
    xyz = lin @ M_RGB2XYZ.T / D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def mccamy_cct(lin_rgb):
    """线性 sRGB 平均色 -> 相关色温 (K)。只在接近黑体轨迹时有意义。"""
    X, Y, Z = M_RGB2XYZ @ lin_rgb
    s = X + Y + Z
    if s <= 0:
        return None
    x, y = X / s, Y / s
    n = (x - 0.3320) / (0.1858 - y)
    cct = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
    # 与 D65 白点的绿-品偏离（duv 的粗略替代）：用 y 相对黑体近似
    return float(cct), float(x), float(y)


# ---------- 读取与边框 ----------
def load(path):
    im = Image.open(path)
    exif = {}
    try:
        raw = im.getexif()
        for k, v in raw.items():
            tag = ExifTags.TAGS.get(k, str(k))
            if isinstance(v, (str, int, float)):
                exif[tag] = v
        sub = raw.get_ifd(0x8769)
        for k, v in sub.items():
            tag = ExifTags.TAGS.get(k, str(k))
            if isinstance(v, (str, int, float)):
                exif[tag] = v
            elif hasattr(v, "numerator"):
                exif[tag] = float(v)
    except Exception:
        pass
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    bits = 16 if im.mode in ("I;16", "I;16B", "I") else 8
    rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return rgb, exif, bool(icc), bits, im.size


def find_border(rgb, thr=0.06):
    """从四边向内找"均匀且与画面差异大"的条带：片基边、黑框、白相纸边、扫描托架。"""
    g = rgb.mean(-1)
    h, w = g.shape
    core = g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    cm = core.mean()

    def scan_from(lines, n, s0):
        # 边框：从外侧（允许跳过最多 3 条扫描杂线）开始，颜色均匀连续，
        # 与画面中心明显不同或近黑/近白，且内侧边缘是一条清晰的分界（暗背景渐变进画面不算边框）
        first = lines(s0)
        ref = first.mean()
        if first.std() > 0.05 or not (abs(ref - cm) > thr or ref < 0.06 or ref > 0.94):
            return 0
        k, lim = s0, int(n * 0.2)
        while k < lim:
            line = lines(k)
            if line.std() < 0.05 and abs(line.mean() - ref) < 0.04:
                k += 1
            else:
                break
        if k >= lim:
            return 0
        inner = lines(min(k + 2, n - 1))
        if abs(inner.mean() - ref) < 0.08 and inner.std() < 0.08:
            return 0
        return k

    def scan(lines, n):
        return max(scan_from(lines, n, s0) for s0 in range(4))

    top = scan(lambda i: g[i, w // 10: -w // 10], h)
    bot = scan(lambda i: g[h - 1 - i, w // 10: -w // 10], h)
    lef = scan(lambda i: g[h // 10: -h // 10, i], w)
    rig = scan(lambda i: g[h // 10: -h // 10, w - 1 - i], w)
    box = (lef, top, w - rig, h - bot)
    # 边框颜色（判断：黑=负片片基透光为黑/正片片边; 橙=未去色罩负片; 白=相纸; 紫灰=反转片片基）
    strips = []
    if top: strips.append(rgb[:top].reshape(-1, 3))
    if bot: strips.append(rgb[h - bot:].reshape(-1, 3))
    if lef: strips.append(rgb[:, :lef].reshape(-1, 3))
    if rig: strips.append(rgb[:, w - rig:].reshape(-1, 3))
    color = np.concatenate(strips).mean(0).round(3).tolist() if strips else None
    return box, color


FORMATS = [  # (名称, 长:短)
    ("135 全幅 36x24 / 6x9 / 部分 4x5 裁切", 1.50),
    ("6x4.5 (56x41.5) / 半格 18x24 竖", 1.35),
    ("4x5 / 8x10 页片", 1.25),
    ("6x7 (56x69.5)", 1.24),
    ("6x8 (56x76)", 1.36),
    ("6x6 (56x56) / Instax Square", 1.00),
    ("6x12 / 6x17 / XPan 24x65 宽幅", 2.70),
    ("6x12", 2.00),
    ("6x17", 3.00),
    ("Instax Wide (99x62)", 1.60),
    ("Instax Mini 画面 (62x46)", 1.35),
    ("110 (17x13)", 1.31),
    ("APS-C (25.1x16.7) / APS-H (30.2x16.7) / APS-P", 1.50),
]


def guess_format(w, h):
    r = max(w, h) / min(w, h)
    cands = sorted(FORMATS, key=lambda f: abs(np.log(r / f[1])))
    out = [f"{n} (理论 {v:.2f})" for n, v in cands[:3] if abs(np.log(r / v)) < 0.06]
    return round(r, 3), out or ["比例不匹配常见画幅，多半已二次裁切"]


# ---------- 白平衡 ----------
def zone_casts(lab, lin):
    L = lab[..., 0]
    zones = {"暗部 L15-35": (15, 35), "中间调 L35-70": (35, 70), "亮部 L70-92": (70, 92)}
    out = {}
    for name, (lo, hi) in zones.items():
        m = (L >= lo) & (L < hi)
        if m.sum() >= 500:  # 只看该区里彩度最低的 30%，避免被红衣服/蓝天这类本身有色的物体带偏
            C = np.hypot(lab[..., 1], lab[..., 2])
            m &= C <= np.percentile(C[m], 30)
        if m.sum() < 500:
            out[name] = None
            continue
        out[name] = {"占比": round(float(m.mean()), 3),
                     "a*均值(+品-绿)": round(float(lab[..., 1][m].mean()), 2),
                     "b*均值(+黄-蓝)": round(float(lab[..., 2][m].mean()), 2)}
    return out


def _ref_stats(lab, lin, m, source):
    """一组参照像素 -> 偏色 a*b*、校正增益、色温。"""
    mean_lin = lin[m].mean(0)
    gains = mean_lin[1] / np.maximum(mean_lin, 1e-6)          # 以 G 为基准的校正乘数
    cct = mccamy_cct(mean_lin / mean_lin.max())
    return {
        "参照来源": source,
        "参照像素占比": round(float(m.mean()), 4),
        "中性候选的 a*": round(float(lab[..., 1][m].mean()), 2),
        "中性候选的 b*": round(float(lab[..., 2][m].mean()), 2),
        "中性候选线性RGB": mean_lin.round(4).tolist(),
        "校正增益 R/G/B (乘到线性值上)": gains.round(3).tolist(),
        "中性候选的相关色温 K": None if cct is None else round(cct[0]),
    }


def box_mask(shape, box):
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = box
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def neutral_refs(lab, lin, gray_box=None):
    """按可靠程度依次找中性参照：手动框 > 白色物体 > 中高亮度的低彩度像素。
    暗部(L<45)不参与：深色布料、丝绒的颜色在暗部看起来"低彩度"，却不是灰的。"""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    unclipped = lin.max(-1) < 0.98
    refs = {}
    if gray_box:
        m = box_mask(L.shape, gray_box) & unclipped & (L > 15)
        if m.sum() >= 30:
            refs["手动灰/白框"] = (_ref_stats(lab, lin, m, "手动灰/白框"), m)
    bright = (L > 70) & (L < 97) & unclipped
    if bright.sum() >= 50:
        thr = min(15.0, np.percentile(C[bright], 10))
        m = bright & (C <= thr)
        if m.sum() >= max(50, 0.001 * L.size):
            refs["白色物体"] = (_ref_stats(lab, lin, m, f"白色物体 (L>70, C≤{thr:.1f})"), m)
    valid = (L > 45) & (L < 95) & unclipped
    if valid.sum() >= 1000:
        thr = np.percentile(C[valid], 8)
        m = valid & (C <= max(thr, 1.0))
        refs["低彩度像素"] = (_ref_stats(lab, lin, m, "中高亮度低彩度像素 (L>45, 彩度最低 8%)"), m)
    for key in ("手动灰/白框", "白色物体", "低彩度像素"):
        if key in refs:
            return refs[key][0], refs[key][1], {k: v[0] for k, v in refs.items()}
    return None, np.zeros(L.shape, bool), {}


SKIN_HUE = (45.0, 65.0)
SKIN_CHROMA = (15.0, 35.0)  # 同为经验范围   # 经验范围：平衡正确的人像里肤色的 CIELAB 色相角大致落在这里


def skin_check(lab, box):
    """手动给出脸部框时，用肤色色相角检查色调(绿-品)方向。"""
    if not box:
        return None
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    h = np.degrees(np.arctan2(b, a))
    C = np.hypot(a, b)
    m = box_mask(L.shape, box) & (L > 40) & (L < 92) & (C > 8) & (h > 10) & (h < 95)
    if m.sum() < 30:
        return {"说明": "框内肤色像素太少"}
    hue = float(np.median(h[m]))
    if hue < SKIN_HUE[0]:
        note = "肤色偏红/品，色调应往绿"
    elif hue > SKIN_HUE[1]:
        note = "肤色偏黄/绿，色调应往品"
    else:
        note = "肤色色相正常"
    c = float(np.median(C[m]))
    if c > SKIN_CHROMA[1]:
        note += "；彩度过高，整体被染暖（色温往冷）"
    elif c < SKIN_CHROMA[0]:
        note += "；彩度偏低，肤色发灰或偏冷"
    return {"L a* b*": [round(float(np.median(v[m])), 1) for v in (L, a, b)],
            "色相角": round(hue, 1), "彩度": round(c, 1), "判断": note}


def grayworld(lin):
    m = lin.reshape(-1, 3).mean(0)
    return {"整体线性均值 RGB": m.round(4).tolist(),
            "灰世界增益 R/G/B": (m[1] / m).round(3).tolist()}


def wb_verdict(nb, zones):
    """把数值翻译成 Lightroom/ACR 式的方向描述（幅度为经验粗估，只作方向参考）。"""
    if nb is None:
        return "中性参照太少，无法判断"
    a, b = nb["中性候选的 a*"], nb["中性候选的 b*"]

    def lvl(x):
        x = abs(x)
        return "几乎无" if x < 1.5 else "轻微" if x < 4 else "明显" if x < 8 else "强烈"
    temp = f"{lvl(b)}{'偏暖(黄)' if b > 0 else '偏冷(蓝)'} b*={b:+.1f}"
    tint = f"{lvl(a)}{'偏品红' if a > 0 else '偏绿'} a*={a:+.1f}"
    fix_t = "色温滑块往左(冷)" if b > 0 else "色温滑块往右(暖)"
    fix_g = "色调滑块往绿(-)" if a > 0 else "色调滑块往品(+)"
    # 交叉偏色：暗部与亮部偏向不同 —— 负片扫描/预设分离色调的典型特征
    cross = ""
    zs = [z for z in zones.values() if z]
    if len(zs) >= 2:
        da = zs[-1]["a*均值(+品-绿)"] - zs[0]["a*均值(+品-绿)"]
        db = zs[-1]["b*均值(+黄-蓝)"] - zs[0]["b*均值(+黄-蓝)"]
        if abs(da) > 3 or abs(db) > 3:
            cross = (f"；亮部相对暗部 Δa*={da:+.1f} Δb*={db:+.1f}，存在分区偏色"
                     "（分离色调 / 负片色罩没去干净 / 冲扫曲线不平衡）")
    return f"当前：{temp}，{tint}（按{nb['参照来源']}）。中和方向：{fix_t}，{fix_g}{cross}"


# ---------- 影调与颗粒 ----------
def tone_stats(rgb, lab):
    L = lab[..., 0]
    p = np.percentile(L, [0.5, 2, 50, 98, 99.5])
    clip_lo = float((rgb.max(-1) < 0.02).mean())
    clip_hi = float((rgb.min(-1) > 0.98).mean())
    C = np.hypot(lab[..., 1], lab[..., 2])
    return {"L 分位 0.5/2/50/98/99.5": p.round(1).tolist(),
            "黑位抬升(L0.5>8 表示褪黑/哑光)": bool(p[0] > 8),
            "暗部死黑占比": round(clip_lo, 4), "高光死白占比": round(clip_hi, 4),
            "平均彩度 C*": round(float(C.mean()), 2),
            "彩度 95 分位": round(float(np.percentile(C, 95)), 2),
            "影调反差 L98-L2": round(float(p[3] - p[1]), 1)}


def grain_stats(rgb):
    """短边缩到 1500 px，在平坦区量高频残差。数值未标定，只用于同批图之间比较。"""
    h, w, _ = rgb.shape
    s = WORK_SHORT / min(h, w)
    im = Image.fromarray((rgb * 255).astype(np.uint8))
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float64) / 255.0
    from PIL import ImageFilter
    blur = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), dtype=np.float64) / 255.0
    hp = a - blur
    Y = a @ [0.299, 0.587, 0.114]
    Yb = blur @ [0.299, 0.587, 0.114]
    # 平坦区：模糊后梯度小
    gy, gx = np.gradient(Yb)
    grad = np.hypot(gx, gy)
    flat = grad <= np.percentile(grad, 25)
    hpY = Y - Yb
    res = {"工作分辨率": list(a.shape[:2])}
    if flat.sum() > 2000:
        res["亮度颗粒 std(平坦区, x1000)"] = round(float(hpY[flat].std() * 1000), 2)
        chroma = hp - hpY[..., None]
        res["彩色噪声 std(x1000)"] = round(float(chroma[flat].std() * 1000), 2)
        # 按亮度分段：胶片颗粒在中间调/暗部最明显，数码噪声在暗部陡增
        for name, lo, hi in (("暗", 0.08, 0.3), ("中", 0.3, 0.7), ("亮", 0.7, 0.95)):
            mm = flat & (Yb >= lo) & (Yb < hi)
            res[f"颗粒@{name}"] = round(float(hpY[mm].std() * 1000), 2) if mm.sum() > 500 else None
    # JPEG 8x8 块效应：块边界处的差分与块内差分之比
    d = np.abs(np.diff(Y, axis=1))
    edge = d[:, 7::8].mean()
    inner = np.delete(d, np.s_[7::8], axis=1).mean()
    res["JPEG块效应比(>1.15 可疑)"] = round(float(edge / max(inner, 1e-9)), 3)
    return res, (a, flat)


# ---------- 检查图 ----------
def sheet(rgb, lab, neutral_mask, grain_src, path_png):
    h, w, _ = rgb.shape
    s = 640 / max(h, w)
    tw, th = round(w * s), round(h * s)
    thumb = Image.fromarray((rgb * 255).astype(np.uint8)).resize((tw, th), Image.LANCZOS)
    nm = Image.fromarray((neutral_mask * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
    over = thumb.copy()
    red = Image.new("RGB", (tw, th), (255, 0, 255))
    over.paste(red, (0, 0), nm.point(lambda v: 160 if v else 0))

    # 直方图（RGB + 分区 a*b* 散点）
    H = 220
    hist = Image.new("RGB", (512, H), (24, 24, 24))
    dr = ImageDraw.Draw(hist)
    for c, col in enumerate([(255, 80, 80), (80, 220, 80), (90, 140, 255)]):
        hv, _ = np.histogram(rgb[..., c], bins=256, range=(0, 1))
        hv = hv / hv.max()
        pts = [(i * 2, H - 1 - int(v * (H - 10))) for i, v in enumerate(hv)]
        dr.line(pts, fill=col, width=1)
    ab = Image.new("RGB", (220, 220), (24, 24, 24))
    da = ImageDraw.Draw(ab)
    da.line([(110, 0), (110, 219)], fill=(70, 70, 70))
    da.line([(0, 110), (219, 110)], fill=(70, 70, 70))
    sub = lab[::max(1, h // 150), ::max(1, w // 150)].reshape(-1, 3)
    for L, a, b in sub:
        x, y = 110 + a * 2.5, 110 - b * 2.5
        if 0 <= x < 220 and 0 <= y < 220:
            v = int(60 + L * 1.9)
            da.point((x, y), fill=(v, v, v))
    da.text((4, 4), "b*+ yellow", fill=(200, 200, 90))
    da.text((150, 110), "a*+ mag", fill=(200, 90, 200))

    # 颗粒块：取中间调平坦区一块 200x200 放大 2 倍
    a, flat = grain_src
    gh, gw = a.shape[:2]
    best, bxy = -1, (gh // 2 - 100, gw // 2 - 100)
    for y in range(0, gh - 200, 100):
        for x in range(0, gw - 200, 100):
            f = flat[y:y + 200, x:x + 200].mean()
            if f > best:
                best, bxy = f, (y, x)
    y, x = bxy
    crop = Image.fromarray((a[y:y + 200, x:x + 200] * 255).astype(np.uint8)).resize((400, 400), Image.NEAREST)

    W = tw * 2 + 20
    Ht = th + 20 + max(H, 220, 400)
    out = Image.new("RGB", (max(W, 512 + 220 + 400 + 40), Ht), (16, 16, 16))
    out.paste(thumb, (0, 0))
    out.paste(over, (tw + 20, 0))
    out.paste(hist, (0, th + 20))
    out.paste(ab, (532, th + 20))
    out.paste(crop, (772, th + 20))
    out.save(path_png)


def analyze(path, gray_box=None, skin_box=None):
    rgb, exif, has_icc, bits, size = load(path)
    box, border_color = find_border(rgb)
    l, t, r, b = box
    cropped = (r - l) > 100 and (b - t) > 100
    img = rgb[t:b, l:r] if cropped else rgb
    off = (l, t) if cropped else (0, 0)       # 手动框按原图坐标给，换算到去边后的坐标
    shift = lambda bx: None if not bx else (bx[0] - off[0], bx[1] - off[1], bx[2] - off[0], bx[3] - off[1])
    lin = srgb_to_lin(img)
    lab = lin_to_lab(lin)
    nb, nmask, all_refs = neutral_refs(lab, lin, shift(gray_box))
    skin = skin_check(lab, shift(skin_box))
    zones = zone_casts(lab, lin)
    grain, gsrc = grain_stats(img)
    ratio, fmt = guess_format(img.shape[1], img.shape[0])
    keep = ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "LensModel",
            "FocalLength", "ExposureTime", "FNumber", "ISOSpeedRatings", "PhotographicSensitivity",
            "ImageDescription", "Artist", "WhiteBalance", "ColorSpace")
    rep = {
        "文件": Path(path).name,
        "原始尺寸": list(size), "位深": bits, "内嵌ICC": has_icc,
        "EXIF": {k: exif[k] for k in keep if k in exif},
        "边框裁切 (左,上,右,下)": list(box), "边框平均颜色 RGB": border_color,
        "画面长短比": ratio, "画幅候选": fmt,
        "白平衡结论": wb_verdict(nb, zones),
        "中性参照(采用)": nb, "全部中性参照": all_refs, "肤色检查": skin,
        "灰世界": grayworld(lin), "分区偏色": zones,
        "影调": tone_stats(img, lab), "颗粒与压缩": grain,
    }
    stem = Path(path).stem
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet(img, lab, nmask, gsrc, REPORTS / f"{stem}_sheet.png")
    return rep


def parse_box(t):
    return tuple(int(v) for v in t.split(",")) if t else None


def main(argv):
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--gray", help="原图坐标 x0,y0,x1,y1：画面里确定是白/灰的物体")
    ap.add_argument("--skin", help="原图坐标 x0,y0,x1,y1：脸部（避开眼睛、嘴、头发）")
    ar = ap.parse_args(argv)
    files = [Path(a) for a in ar.files] or sorted(p for p in (INBOX.iterdir() if INBOX.is_dir() else ()) if p.suffix.lower() in EXTS)
    if not files:
        print("inbox/ 里没有图片")
        return
    for f in files:
        rep = analyze(f, parse_box(ar.gray), parse_box(ar.skin))
        print(f"== {rep['文件']}  比例 {rep['画面长短比']}  {rep['画幅候选'][0]}")
        print("   " + rep["白平衡结论"])
        for k, v in rep["全部中性参照"].items():
            print(f"   参照[{k}] a*={v['中性候选的 a*']:+.1f} b*={v['中性候选的 b*']:+.1f} "
                  f"约{v['中性候选的相关色温 K']}K 增益 {v['校正增益 R/G/B (乘到线性值上)']}")
        if rep["肤色检查"]:
            print(f"   肤色: {rep['肤色检查']}")
        g, t = rep["颗粒与压缩"], rep["影调"]
        print(f"   颗粒 {g.get('亮度颗粒 std(平坦区, x1000)')}  彩噪 {g.get('彩色噪声 std(x1000)')}  "
              f"L分位 {t['L 分位 0.5/2/50/98/99.5']}  高光死白 {t['高光死白占比']}")


if __name__ == "__main__":
    main(sys.argv[1:])
