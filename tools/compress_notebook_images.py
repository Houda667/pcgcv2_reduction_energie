"""Shrink the images embedded in executed notebooks so that GitHub can display them.

Every image/png output is resized to at most MAX_WIDTH pixels wide and stored as
image/jpeg (quality QUALITY). Code, text and table outputs are left untouched.
The full-resolution figures are kept in results/.

Usage: python compress_notebook_images.py notebook.ipynb [notebook2.ipynb ...]
"""
import base64
import io
import json
import sys

from PIL import Image

MAX_WIDTH = 1100
QUALITY = 80


def shrink(png_b64):
    raw = base64.b64decode("".join(png_b64) if isinstance(png_b64, list) else png_b64)
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=QUALITY, optimize=True, progressive=True)
    return base64.b64encode(out.getvalue()).decode("ascii")


def main():
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as fh:
            nb = json.load(fh)
        n = 0
        for cell in nb["cells"]:
            for out in cell.get("outputs", []):
                data = out.get("data", {})
                if "image/png" in data:
                    data["image/jpeg"] = shrink(data.pop("image/png"))
                    meta = out.get("metadata", {})
                    if "image/png" in meta:
                        meta["image/jpeg"] = meta.pop("image/png")
                    n += 1
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(nb, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print(path, n, "images")


if __name__ == "__main__":
    main()
