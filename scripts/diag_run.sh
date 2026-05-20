#!/bin/bash
# ── Diagnostic run for the FAR / GeLoc3r RANSAC-consistency block ────────────
# Goal: collect "[RANSAC-DIAG] ..." lines so we can see WHY the geometric
#       consistency loss never fires (Step 2a), and confirm Step 1 took effect.
#
# Why a separate script (do NOT use train.sh for this):
#   * train.sh's --output_dir already contains checkpoint-last.pth -> train.py
#     would AUTO-RESUME, which (a) skips the --pretrained load => Step-1 head
#     remap never runs, and (b) writes into someone else's run.
#   * This script uses a FRESH empty output_dir and a single GPU.
#
# Usage (from the v3 repo root, same way you launch train.sh):
#       DIAG_GPU=<free-gpu-id> bash scripts/diag_run.sh 2>&1 | tee /tmp/diag.log
# Let it reach ~40 "[RANSAC-DIAG]" lines, then Ctrl-C. Then send me:
#       grep -A25 'RANSAC-DIAG' /tmp/diag.log
#   and the startup line ">> MASt3R descriptor heads loaded OK".
# ----------------------------------------------------------------------------
export NCCL_TIMEOUT=1800000000000000
export RELOC3R_TRAIN_RANSAC=1            # keep the consistency block enabled

cd "$(dirname "$0")/.." || exit 1        # -> v3 repo root

OUT=./checkpoints/diag_run
rm -rf "$OUT" && mkdir -p "$OUT"         # guarantee empty => args.resume = None

echo ">> diag output_dir: $OUT   GPU: ${DIAG_GPU:-0}"
echo ">> watch stdout for lines starting with [RANSAC-DIAG]; Ctrl-C after ~40 of them."

CUDA_VISIBLE_DEVICES=${DIAG_GPU:-0} torchrun --nproc_per_node=1 train.py \
    --train_dataset "50_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter)" \
    --model "Reloc3rRelpose(img_size=512)" \
    --pretrained "/scratch/jingxing/reloc3r_FAR_onlyworkonscannet/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth" \
    --freeze_encoder \
    --output_dir "$OUT" \
    --lr 1.6e-5 --min_lr 1e-7 --warmup_epochs 5 --epochs 200 --batch_size 12 --accum_iter 1 \
    --save_freq 1 --keep_freq 1 --eval_freq 200 \
    --num_workers 8 \
    --amp 1 \
    --quick_eval_fraction 0 \
    --quick_eval_dir "$OUT/quickeval"
