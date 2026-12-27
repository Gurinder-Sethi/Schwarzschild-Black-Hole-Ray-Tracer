from pathlib import Path
from PIL import Image

out_dir = Path("output")
fig_dir = Path("figures")
fig_dir.mkdir(parents=True, exist_ok=True)

for src in sorted(out_dir.glob("*.ppm")):
    dst = fig_dir / f"{src.stem}.png"
    with Image.open(src) as img:
        img.save(dst)
    print(f"Saved {dst} ({img.size[0]}x{img.size[1]})")