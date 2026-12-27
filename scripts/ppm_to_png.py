from pathlib import Path
from PIL import Image

src = Path("output/shadow.ppm")
dst = Path("figures/shadow.png")
dst.parent.mkdir(parents=True, exist_ok=True)

with Image.open(src) as img:
    img.save(dst)

print(f"Saved {dst} ({img.size[0]}x{img.size[1]})")