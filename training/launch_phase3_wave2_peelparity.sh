#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
MAN="${MANIFEST:-compliance/manifests/phase2_master_train_manifest.jsonl}"
PHYS="${PHYS_MODEL:-weights/physics_2um_to_9um_v1.pt}"

export OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ==============================================================================
# PHASE 3 WAVE 2 (PEEL-MASK PARITY + REVERSED-DEPTH NEG + 533-SHARD 11-SCROLL!)
# Fixes the exact zero-border shortcut discovered in Wave 1!
# ==============================================================================

# GPU 0: Rectina-M6-PeelPU (PU-preserving ls=0.5 + gentle LR=8e-6 + strong L2 anchor -> keeps 100% 116keV recall & crushes 0800!)
setsid env CUDA_VISIBLE_DEVICES=0 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/rectina_m6/m6/ckpt_020000.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_m6_peel_pu --label-smooth 0.5 --hn-weight 3.0 --anchor-l2 2.0e-2 --lr 8.0e-6 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 201 \
  > runs/train_w2_m6_pu.log 2>&1 < /dev/null &

# GPU 1: Rectina-M4-PeelPU (PU-preserving ls=0.5 + gentle LR=8e-6 + strong L2 anchor)
setsid env CUDA_VISIBLE_DEVICES=1 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/rectina_m4/m4/ckpt_020000.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_m4_peel_pu --label-smooth 0.5 --hn-weight 3.0 --anchor-l2 2.0e-2 --lr 8.0e-6 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 202 \
  > runs/train_w2_m4_pu.log 2>&1 < /dev/null &

# GPU 2: Rectina-M6-PeelCal (calibrated [0,1] ls=0.0 + gentle LR=8e-6 + strong L2 anchor)
setsid env CUDA_VISIBLE_DEVICES=2 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/rectina_m6/m6/ckpt_020000.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_m6_peel_cal --label-smooth 0.0 --hn-weight 2.5 --anchor-l2 1.5e-2 --lr 8.0e-6 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 203 \
  > runs/train_w2_m6_cal.log 2>&1 < /dev/null &

# GPU 3: argus-v3-PeelV2 (calibrated [0,1] ls=0.0 + gentle LR=1.0e-5 + strong L2 anchor)
setsid env CUDA_VISIBLE_DEVICES=3 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/argus-v3/argus-v3.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_argus_peel --label-smooth 0.0 --hn-weight 2.5 --anchor-l2 1.5e-2 --lr 1.0e-5 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 204 \
  > runs/train_w2_argus.log 2>&1 < /dev/null &

# GPU 4: reader-v3-PeelV2 (calibrated [0,1] ls=0.0 + gentle LR=1.0e-5 + strong L2 anchor)
setsid env CUDA_VISIBLE_DEVICES=4 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/reader-v3/reader-v3.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_rv3_peel --label-smooth 0.0 --hn-weight 2.5 --anchor-l2 1.0e-2 --lr 1.0e-5 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 205 \
  > runs/train_w2_rv3.log 2>&1 < /dev/null &

# GPU 5: Orthogonal AtlasDepthAttnConvNeXt25D V2 (with 100% Real Peel-Mask Parity + einsum 50x VRAM!)
setsid env CUDA_VISIBLE_DEVICES=5 "$PY" -u training/phase3_train_convnext25d.py \
  --manifest "$MAN" --phys-model "$PHYS" --out-dir runs/w2_convnext25d_v1 \
  --epochs 16 --samples-per-epoch 2048 --batch-size 4 --grad-accum 2 --lr 2.5e-4 --workers 0 --seed 301 \
  > runs/train_w2_convnext25d_v1.log 2>&1 < /dev/null &

# GPU 6: Orthogonal AtlasDepthAttnConvNeXt25D V2 Seed 2
setsid env CUDA_VISIBLE_DEVICES=6 "$PY" -u training/phase3_train_convnext25d.py \
  --manifest "$MAN" --phys-model "$PHYS" --out-dir runs/w2_convnext25d_v2 \
  --epochs 16 --samples-per-epoch 2048 --batch-size 4 --grad-accum 2 --lr 2.0e-4 --workers 0 --seed 302 \
  > runs/train_w2_convnext25d_v2.log 2>&1 < /dev/null &

# GPU 7: reader-v4-PeelPU (PU-preserving ls=0.5 adaptation of cleared reader-v4 to 11-scroll peel domain!)
setsid env CUDA_VISIBLE_DEVICES=7 "$PY" -u training/phase3b_finetune_hybrid_readers.py \
  --base-ckpt weights/reader-v4/reader-v4.pth --manifest "$MAN" --phys-model "$PHYS" \
  --out-dir runs/w2_v4_peel_pu --label-smooth 0.5 --hn-weight 2.5 --anchor-l2 2.5e-2 --lr 6.0e-6 \
  --epochs 8 --samples-per-epoch 1600 --batch-size 4 --grad-accum 2 --save-every 2 --workers 0 --seed 208 \
  > runs/train_w2_v4_pu.log 2>&1 < /dev/null &

sleep 3
ps aux | grep -E "phase3_train|phase3b_finetune" | grep -v grep | wc -l
