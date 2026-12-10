#!/usr/bin/env bash
# Download / prepare datasets under $DATA (default ./data).
#   CIFAR-10 and STL-10 download automatically on first use (torchvision).
#   CelebA: torchvision's Google-Drive download often hits quota limits. If
#           `python -c "from torchvision.datasets import CelebA; CelebA('$DATA', download=True)"`
#           fails, download "img_align_celeba.zip" and the list_*.txt files manually
#           (e.g. from Kaggle) into $DATA/celeba/ and unzip there.
set -euo pipefail
DATA=${DATA:-./data}
mkdir -p "$DATA" && cd "$DATA"

echo "== DIV2K (train/valid HR) =="
for s in train valid; do
  [ -d "DIV2K_${s}_HR" ] || { wget -q --show-progress "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_${s}_HR.zip"; unzip -q "DIV2K_${s}_HR.zip"; rm "DIV2K_${s}_HR.zip"; }
done

echo "== Kodak-24 =="
mkdir -p kodak
for i in $(seq -w 1 24); do
  [ -f "kodak/kodim$i.png" ] || wget -q -O "kodak/kodim$i.png" "https://r0k.us/graphics/kodak/kodak/kodim$i.png"
done
echo "done: $(ls kodak | wc -l) Kodak images"
