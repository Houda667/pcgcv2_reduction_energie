"""Extract displayed tables (CSV), figures (PNG) and run logs (TXT) from the
executed PCGCv2 notebooks into the repository's results/ tree.

Usage: python extract_outputs.py <out_root> <notebook>=<dataset_key> ...
dataset_key: energy | MVUB | 8iVFB | Owlii
"""
import base64
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd


def slug(text, n=50):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return text[:n].strip("_") or "x"


def cell_label(md):
    """'## Cellule S3 : tableau ...' -> ('S3', 'tableau ...')."""
    first = md.strip().splitlines()[0] if md.strip() else ""
    first = first.lstrip("#> *").strip()
    m = re.match(r"Cellule\s+([\w-]+)\s*[:—–-]*\s*(.*)", first, re.I)
    if m:
        return m.group(1), m.group(2)
    return None, first


def extract(nb_path, key, root, manifest):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    section = "energy" if key == "energy" else "scaling_factor"
    label, title = "00", "setup"
    counters = {}
    for idx, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            lab, tit = cell_label(src)
            if lab:
                label, title = lab, tit
            if key != "energy" and lab and lab.upper().startswith("P"):
                section = "postprocessing"
            continue
        if key == "energy":
            sub = {"14": "cpu_wsl", "15": "gpu_cpu_combined"}.get(label, "gpu")
            base = root / "energy" / sub
        else:
            base = root / section / key
        tag = "cell{}_{}".format(slug(label, 10), slug(title, 40))
        logs = []
        heading = None
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "text/markdown" in data:
                md = data["text/markdown"]
                md = "".join(md) if isinstance(md, list) else md
                heading = re.sub(r"[`*#]", "", md.strip().splitlines()[0]).strip()
                heading = heading.replace("débit r7", "").strip(" —-")
            if out.get("output_type") == "stream":
                logs.append("".join(out.get("text", "")))
            elif out.get("output_type") == "error":
                logs.append("ERROR {}: {}".format(out.get("ename"), out.get("evalue")))
            if "image/png" in data:
                counters[(base, tag, "fig")] = counters.get((base, tag, "fig"), 0) + 1
                k = counters[(base, tag, "fig")]
                path = base / "figures" / "{}_fig{:02d}{}.png".format(
                    tag, k, "_" + slug(heading, 40) if heading else "")
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = data["image/png"]
                raw = "".join(raw) if isinstance(raw, list) else raw
                path.write_bytes(base64.b64decode(raw))
                manifest.append((key, idx, "figure", str(path.relative_to(root))))
            html = data.get("text/html")
            if html:
                html = "".join(html) if isinstance(html, list) else html
                if "<table" not in html:
                    continue
                try:
                    tables = pd.read_html(io.StringIO(html), flavor="lxml")
                except ValueError:
                    continue
                for t in tables:
                    counters[(base, tag, "tab")] = counters.get((base, tag, "tab"), 0) + 1
                    k = counters[(base, tag, "tab")]
                    if isinstance(t.columns, pd.MultiIndex):
                        t.columns = [" | ".join(str(c) for c in col if not str(c).startswith("Unnamed"))
                                     or "index" for col in t.columns]
                    t = t.loc[:, [c for c in t.columns if not str(c).startswith("Unnamed")]]
                    path = base / "tables" / "{}_table{:02d}{}.csv".format(
                        tag, k, "_" + slug(heading, 45) if heading else "")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    t.to_csv(path, index=False, encoding="utf-8")
                    manifest.append((key, idx, "table", str(path.relative_to(root)),
                                     t.shape, heading or ""))
        text = "\n".join(l for l in logs if l.strip())
        if len(text) > 400:
            path = base / "logs" / "{}.txt".format(tag)
            path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if path.exists() else "w"
            with path.open(mode, encoding="utf-8") as fh:
                fh.write(text + "\n")
            manifest.append((key, idx, "log", str(path.relative_to(root))))


def main():
    root = Path(sys.argv[1])
    manifest = []
    for arg in sys.argv[2:]:
        nb, key = arg.rsplit("=", 1)
        extract(nb, key, root, manifest)
    for row in manifest:
        print(*row, sep="\t")


if __name__ == "__main__":
    main()
