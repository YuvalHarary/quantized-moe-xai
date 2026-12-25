#!/usr/bin/env bash
# The two pictures of the Sansa test chip shown in the paper's platform figure
# (paper/make_concept_figures.py, fig_platform) are reproduced from
#   Y. Kra, Y. Shoshan, Y. Rudin, A. Teman, "HAMSA-DI: A low-power dual-issue
#   RISC-V core targeting energy-efficient embedded systems", IEEE TCAS-I 71(1),
#   2024, doi:10.1109/TCSI.2023.3323425, Fig. 11(a).
# They are IEEE's and are not kept in this repository. Place your copy of the
# article at refs/kra2024_hamsa-di.pdf and run this script to cut them out.
# Needs mutool (mupdf-tools) and Python with Pillow.
#
#   scripts/extract_hamsa_figures.sh [python]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${1:-python3}"
PDF=refs/kra2024_hamsa-di.pdf
[ -f "$PDF" ] || { echo "missing $PDF"; exit 1; }
OUT=paper/figs/hamsa
TMP=$(mktemp -d)
mkdir -p "$OUT"
mutool draw -r 440 -o "$TMP/page.png" "$PDF" 11 2>/dev/null          # the page with Fig. 11
(cd "$TMP" && mutool extract "$OLDPWD/$PDF" >/dev/null 2>&1)
"$PY" - "$TMP" "$OUT" <<'PY'
import glob, os, sys
from PIL import Image
tmp, out = sys.argv[1:3]
k = 440 / 110
Image.open(os.path.join(tmp, "page.png")).crop((int(119 * k), int(80 * k), int(347 * k), int(319 * k))) \
    .save(os.path.join(out, "sansa-layout.png"))                      # the annotated layout
# The photograph of the packaged die: the embedded image that is nearly square and gold.
best = None
for path in glob.glob(os.path.join(tmp, "image-*.jpg")):
    image = Image.open(path).convert("RGB")
    w, h = image.size
    r, g, b = image.resize((1, 1)).getpixel((0, 0))
    if 0.9 < w / h < 1.1 and w > 400 and r > g > b and r > 150:
        best = image if best is None or w > best.size[0] else best
assert best is not None, "the photograph of the packaged die was not found"
best.save(os.path.join(out, "sansa-package.jpg"), quality=92)
print("wrote", out)
PY
rm -r "$TMP"
