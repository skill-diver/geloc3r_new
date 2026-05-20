#!/bin/bash
# ── GeLoc3r 3-loss 训练 (pose + desc + consistency) ────────────────────────
# 论文权重:  ℒ = 0.8·pose + 0.1·desc + 0.1·consistency
#
# 启用方式 (开关说明):
#   RELOC3R_PDC=1            -> pose+desc+consistency, 关掉 scale/far/cycle
#   RELOC3R_TRAIN_RANSAC=1   -> 跑 ℒ_consistency (Approach 2: desc MNN + PnP RANSAC)
#   RELOC3R_DESC_LOSS=infonce -> 描述子用 InfoNCE (有 in-batch negatives, 防坍缩)
#   RELOC3R_DESC_INFONCE_MAX=4096 -> InfoNCE anchor 子采样上限 (OOM 防护)
#   RELOC3R_DESC_MONITOR_EVERY=50 -> 每 50 步监控 M2/M3/gap, gap<0.1 报警
#
# 默认 resume:有 checkpoint-last.pth 就续 (新模型/loss 头几次跑务必 RESUME=0).
#
# 用法:
#   bash scripts/train_3loss.sh                                 # 默认 GPU=0, OUT=/data2/jingxing/3loss_infonce
#   RESUME=0 GPU=2 bash scripts/train_3loss.sh                  # 强制新训, GPU 2
#   OUT=/data2/jingxing/my_run bash scripts/train_3loss.sh
#
# 关键日志判读:
#   * 启动应见:  >> Asymmetric weights loaded OK
#   * 训练应见:  [RANSAC-DIAG] OK geo-consistency: rot=...° trans=...° n_samples=... inlier=...
#                consistency_rot_deg / consistency_trans_deg 应随训练下降
#   * 监控应见:  [DESC-MONITOR] step=... gap=+0.6~0.8  (gap<0.1 = COLLAPSE WARNING)
# ─────────────────────────────────────────────────────────────────────────
export NCCL_TIMEOUT=1800000000000000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 3-loss 模式
export RELOC3R_DESC_ONLY=0
export RELOC3R_PDC=1
export RELOC3R_TRAIN_RANSAC=1

# 描述子: InfoNCE 形式 + 监控
export RELOC3R_DESC_LOSS=infonce
export RELOC3R_DESC_INFONCE_TAU=0.1
export RELOC3R_DESC_INFONCE_MAX=4096
export RELOC3R_DESC_MONITOR_EVERY=50

cd "$(dirname "$0")/.." || exit 1

GPU=${GPU:-0}
OUT=${OUT:-/data2/jingxing/3loss_infonce}
EPOCHS=${EPOCHS:-100}
# BS=8 OK 的前提:  PDC 模式跳过 FusionTransformer (RELOC3R_PDC=1 已设)
#                + GPU RANSAC (RELOC3R_USE_GPU_RANSAC=1, 默认开, 避免 cv2 GPU→CPU 来回)
BS=${BS:-8}
LR=${LR:-1e-5}

PRETRAINED="/home/jingxing/reloc3r_FAR_fullscale/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
if [ ! -f "$PRETRAINED" ]; then
    echo "ERROR: MASt3R 预训练权重不存在: $PRETRAINED" >&2; exit 1
fi

if [ "${RESUME:-1}" = "1" ]; then
    mkdir -p "$OUT"
    echo ">> RESUME 模式 (默认): 有 $OUT/checkpoint-last.pth 则续, 否则全新"
else
    rm -rf "$OUT" && mkdir -p "$OUT"
    echo ">> 强制新训: 删 $OUT, 从 MASt3R 开始"
fi

echo ">> 3-loss training  GPU=$GPU  out=$OUT  epochs=$EPOCHS  bs=$BS  lr=$LR"
echo ">>   weights: pose ~0.8 + desc 0.1 + consistency 0.1 (其它 0)"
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
