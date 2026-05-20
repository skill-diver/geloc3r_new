#!/bin/bash
# ── Method B: pose + Eq.8 desc + AngularError consistency + weighted RANSAC ────
# 这是论文 Eq.8 直接抄过来的版本: desc loss = -Σ w_i · sim(d_src, d_proj_via_P_reg).
# w_i 由 FusionTransformer 在 (d_src, d_proj) 真对应上 forward 得到, 也用于加权 RANSAC.
#
# 与 3-loss baseline 区别:
#   3-loss:  pose + InfoNCE_desc + AngularConsistency (RANSAC uniform weights)
#   B:       pose + Eq.8_desc    + AngularConsistency (RANSAC weighted by w_i)
#
# 风险: Eq.8 是 positive-only, 描述子有 collapse 风险 (我们之前实测 sigmoid 形式 M3
# 会从 0.04 涨到 0.71). 看 [DESC-MONITOR] gap 是否塌, 若塌 < 0.1 自动报警.
# ─────────────────────────────────────────────────────────────────────────
export NCCL_TIMEOUT=1800000000000000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 3-loss 模式 (pose + desc + consistency)
export RELOC3R_DESC_ONLY=0
export RELOC3R_PDC=1
export RELOC3R_TRAIN_RANSAC=1

# Method B 专属: Eq.8 替换 InfoNCE, FusionTransformer w_i 走 weighted RANSAC
export RELOC3R_DESC_LOSS=eq8                  # 用 Eq.8 不用 InfoNCE
export RELOC3R_FUSION_MODE=weight_ransac      # w_i 加权 RANSAC, 不加 BCE 监督 (B 不需要)
export RELOC3R_USE_GPU_RANSAC=1
export RELOC3R_DESC_MONITOR_EVERY=50          # 看 M3 是否爬高 (Eq.8 的 collapse 信号)

cd "$(dirname "$0")/.." || exit 1

GPU=${GPU:-2}
OUT=${OUT:-/data2/jingxing/3loss_methodB}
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

echo ">> Method B  GPU=$GPU  out=$OUT  epochs=$EPOCHS  bs=$BS  lr=$LR"
echo ">>   weights: pose~0.8 + Eq.8_desc 0.1 + consistency 0.1   (RANSAC weighted by w_i)"
echo ">>   监控: [DESC-MONITOR] gap (Eq.8 可能让 M3 爬高 → gap 塌)"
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
