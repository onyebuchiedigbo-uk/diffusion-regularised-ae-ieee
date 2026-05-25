#!/bin/bash
set -e
cd /code

echo "=== Step 1: Training Autoencoder warm-start ==="
python train_ae.py --config configs/main_run.txt

echo "=== Step 2: Joint training (decoder + denoiser) ==="
python train_joint.py --config configs/main_run.txt

echo "=== Step 3: Evaluation and figure generation ==="
python eval.py --config configs/main_run.txt --output /results

echo "=== Done. Results saved to /results ==="