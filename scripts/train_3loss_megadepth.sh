#!/bin/bash
# ── 3-loss training (pose + InfoNCE_desc + AngularConsistency) on MegaDepth ──
# 与 scripts/train_3loss.sh 完全相同 (PDC=1, weight 0.8/0.1/0.1, uniform RANSAC),
# 唯一区别: 训练/测试集换成 MegaDepth / MegaDepth_valid.
#
# 用法: bash scripts/train_3loss_megadepth.sh
#       RESUME=0 GPU=5 bash scripts/train_3loss_megadepth.sh
# ─────────────────────────────────────────────────────────────────────────
export NCCL_TIMEOUT=1800000000000000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 3-loss 模式
export RELOC3R_DESC_ONLY=0
export RELOC3R_PDC=1
export RELOC3R_TRAIN_RANSAC=1

# 描述子: InfoNCE + 监控
export RELOC3R_DESC_LOSS=infonce
export RELOC3R_DESC_INFONCE_TAU=0.1
export RELOC3R_DESC_INFONCE_MAX=4096
export RELOC3R_DESC_MONITOR_EVERY=50

# Consistency 使用 GPU RANSAC, FUSION 关闭 (uniform weights)
export RELOC3R_USE_GPU_RANSAC=1
export RELOC3R_FUSION_MODE=off

cd "$(dirname "$0")/.." || exit 1

GPU=${GPU:-5}
OUT=${OUT:-/data2/jingxing/3loss_megadepth}
EPOCHS=${EPOCHS:-100}
BS=${BS:-8}
LR=${LR:-1e-5}

PRETRAINED="/home/jingxing/reloc3r_FAR_fullscale/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
if [ ! -f "$PRETRAINED" ]; then echo "ERROR: MASt3R 权重不存在: $PRETRAINED" >&2; exit 1; fi

if [ "${RESUME:-1}" = "1" ]; then
    mkdir -p "$OUT"
    echo ">> RESUME 模式 (默认): 有 $OUT/checkpoint-last.pth 则续, 否则全新"
else
    rm -rf "$OUT" && mkdir -p "$OUT"
    echo ">> 强制新训: 删 $OUT, 从 MASt3R 开始"
fi

echo ">> 3-loss on MegaDepth  GPU=$GPU  out=$OUT  epochs=$EPOCHS  bs=$BS  lr=$LR"
echo ">>   weights: pose~0.8 + InfoNCE 0.1 + AngularConsistency 0.1  (uniform RANSAC)"
echo

CUDA_VISIBLE_DEVICES=$GPU python train.py \
    --train_dataset "10_000 @ MegaDepth(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
    --test_dataset "1_000 @ MegaDepth_valid(resolution=(512, 384), seed=777)" \
    --model "Reloc3rRelpose(img_size=512)" \
    --pretrained "$PRETRAINED" \
    --freeze_encoder \
    --output_dir "$OUT" \
    --lr $LR --warmup_epochs 0 --epochs $EPOCHS \
    --batch_size $BS --accum_iter 1 \
    --save_freq 10 --keep_freq 10 --eval_freq 150 --print_freq 20 \
    --num_workers 8 \
    --amp 1 \
    2>&1 | tee -a "$OUT/train.log"
