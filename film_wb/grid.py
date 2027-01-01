"""给原图局部加坐标网格，方便确定 --gray / --skin 的框。
用法: python grid.py 图片 x0,y0,x1,y1 [输出.png]   (默认输出到 reports/<名>_grid.png)"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

src, box = Path(sys.argv[1]), tuple(int(v) for v in sys.argv[2].split(","))
out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parent / "reports" / f"{src.stem}_grid.png"
im = Image.open(src).convert("RGB").crop(box)
s = max(1, 600 // max(im.size))
step = 10 if max(im.size) <= 200 else 50
im = im.resize((im.width * s, im.height * s), Image.NEAREST)
d = ImageDraw.Draw(im)
for x in range(0, box[2] - box[0], step):
    d.line([(x * s, 0), (x * s, im.height)], fill=(0, 255, 0))
    d.text((x * s + 2, 2), str(box[0] + x), fill=(255, 255, 0))
for y in range(0, box[3] - box[1], step):
    d.line([(0, y * s), (im.width, y * s)], fill=(0, 255, 0))
    d.text((2, y * s + 2), str(box[1] + y), fill=(255, 255, 0))
out.parent.mkdir(parents=True, exist_ok=True)
im.save(out)
print(out)
