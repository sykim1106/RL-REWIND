#!/bin/bash
# Render deck/diagrams/*.html to workspace/site/figs/<name>.png (1904x768 CSS px at 2x). Chrome profile under workspace/tmp.
set -e
cd "$(dirname "$0")"
OUT=../../site/figs
for n in "$@"; do
  google-chrome --headless=new --no-sandbox --disable-gpu --allow-file-access-from-files --hide-scrollbars \
    --user-data-dir=../../tmp/chrome-diag --force-device-scale-factor=2 --window-size=1904,1000 \
    --virtual-time-budget=4000 --screenshot="$OUT/$n.full.png" "file://$PWD/$n.html" 2>/dev/null
  python3 -c "from PIL import Image; Image.open('$OUT/$n.full.png').crop((0,0,3808,1536)).save('$OUT/$n.png')" && rm "$OUT/$n.full.png"   # headless viewport is shorter than the window
  echo "$OUT/$n.png"
done
