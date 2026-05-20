#!/bin/bash
# ── Method C: pose + InfoNCE desc + AngularError consistency + weighted RANSAC + NLL(w_i, inliers) ──
# 工程加固版: 保留 InfoNCE 防 desc 坍缩, 用 RANSAC inlier mask 反过来监督 FusionTransformer
# 的 w_i (cross-entropy/NLL with inlier target). w_i 再用作 weighted RANSAC.
#
# 与 3-loss baseline 区别:
#   3-loss:  pose + InfoNCE + AngularConsistency (uniform RANSAC, fusion off)
#   C:       pose + InfoNCE + AngularConsistency (w_i-weighted RANSAC) + NLL(w_i, inliers)
#
# 总 loss: 0.8·pose + 0.1·InfoNCE + 0.1·consistency + 0.05·fusion_nll
#
# 优势: InfoNCE 不坍缩, NLL 监督 干净, downside ≈ 0 (退化到 3-loss-uniform).
# 关键监控: fusion_w_i_max (期望从 1/N 涨到 → 1/N_inliers ≈ 0.005-0.01)
#          fusion_w_i_entropy_mean (期望从 ln(N) 降到 ln(N_inliers))
# ─────────────────────────────────────────────────────────────────────────
export NCCL_TIMEOUT=1800000000000000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 3-loss 模式
export RELOC3R_DESC_ONLY=0
export RELOC3R_PDC=1
export RELOC3R_TRAIN_RANSAC=1

# Method C 专属: InfoNCE 不动 + fusion w_i 加权 RANSAC + NLL 监督 w_i
export RELOC3R_DESC_LOSS=infonce
export RELOC3R_DESC_INFONCE_TAU=0.1
export RELOC3R_DESC_INFONCE_MAX=4096
export RELOC3R_FUSION_MODE=weight_ransac_bce   # 加权 RANSAC + NLL 监督 w_i
export RELOC3R_FUSION_NLL_WEIGHT=0.05          # NLL loss 权重
export RELOC3R_USE_GPU_RANSAC=1
export RELOC3R_DESC_MONITOR_EVERY=50

cd "$(dirname "$0")/.." || exit 1

GPU=${GPU:-3}
OUT=${OUT:-/data2/jingxing/3loss_methodC}
EPOCHS=${EPOCHS:-100}
BS=${BS:-8}
LR=${LR:-1e-5}

PRETRAINED="/home/jingxing/reloc3r_FAR_fullscale/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
if [ ! -f "$PRETRAINED" ]; then echo "ERROR: $PRETRAINED 不存在" >&2; exit 1; fi

if [ "${RESUME:-1}" = "1" ]; then
    mkdir -p "$OUT"
    echo ">> RESUME 模式 (默认): 有 $OUT/checkpoint-last.pth 则续, 否则全新"
else
    rm -rf "$OUT" && mkdir -p "$OUT"
    echo ">> 强制新训: 删 $OUT, 从 MASt3R 开始"
fi

echo ">> Method C  GPU=$GPU  out=$OUT  epochs=$EPOCHS  bs=$BS  lr=$LR"
echo ">>   weights: pose~0.8 + InfoNCE 0.1 + consistency 0.1 + fusion_nll 0.05  (RANSAC weighted by w_i)"
echo ">>   监控: fusion_w_i_max_mean / fusion_w_i_entropy_mean / DESC-MONITOR gap"
echo

CUDA_VISIBLE_DEVICES=$GPU python train.py \
    --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
    --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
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
