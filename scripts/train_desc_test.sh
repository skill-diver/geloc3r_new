#!/bin/bash
# ── descriptor-loss 隔离测试 ──────────────────────────────────────────────
# 目的: 验证「方向修正 + 去 GT 泄漏」后的 descriptor loss 能否正常工作
#       —— 看 desc_loss 是否随训练下降、num_valid_pairs 是否充足。
#
# 损失 = pose loss (reloc3r 回归损失) + descriptor loss,其它全部关闭:
#   RELOC3R_DESC_ONLY=1     -> loss.py 把 consistency/far/scale/cycle 权重置 0
#                             total_loss = 0.9*pose_loss + 0.1*desc_loss   (desc weight = 0.1)
#   RELOC3R_TRAIN_RANSAC=0  -> 跳过(权重已为 0 的)RANSAC 一致性块,省时间
#
# 训练集: ScanNet++   测试集: ScanNet1500
#   数据根目录:  reloc3r/datasets/scannetpp.py   -> /data1/dataset/data/scannetpp_processed
#               reloc3r/datasets/scannet1500.py -> /data1/dataset/data/scannet1500
#   注意: test 数据集在启动时就会实例化,路径不对会直接报错。
# 默认 resume:有 checkpoint-last.pth 就接着训(train.py 自动 resume 会跳过 --pretrained);RESUME=0 强制全新。
#
# 用法:
#   bash scripts/train_desc_test.sh                              # (默认 resume)有 checkpoint-last.pth 就续,否则从 MASt3R 开始
#   RESUME=0 bash scripts/train_desc_test.sh                     # 强制全新训练(删 output_dir)
#   GPUS=2,3 EPOCHS=50 BS=12 bash scripts/train_desc_test.sh     # 可覆盖 GPU/轮数/batch
#
# 跟踪 descriptor loss:
#   grep -Eo 'desc_loss: [0-9.]+' /data2/jingxing/desc_test/train.log | tail -40
# 判读:
#   * 启动日志应出现:  >> MASt3R descriptor head loaded OK
#   * desc_loss 应随训练下降;若卡在 ~0.69 (=log2) 不动 = 描述子无区分度
#   * num_valid_pairs 应是数千量级(太小说明投影/深度有问题)
# ─────────────────────────────────────────────────────────────────────────
export NCCL_TIMEOUT=1800000000000000
export RELOC3R_DESC_ONLY=1            # total_loss = pose + desc only (desc weight 0.1)
export RELOC3R_TRAIN_RANSAC=0         # 跳过几何一致性块的 RANSAC 计算
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 减少显存碎片

cd "$(dirname "$0")/.." || exit 1     # -> repo 根目录

GPUS=${GPUS:-0}
NPROC=$(echo "$GPUS" | tr ',' ' ' | wc -w)
RDZV_PORT=${RDZV_PORT:-19000}

# MASt3R 预训练权重(单 head 会从中加载 dec_blocks + downstream_head1)
PRETRAINED="/home/jingxing/reloc3r_FAR_fullscale/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
if [ ! -f "$PRETRAINED" ]; then
    echo "ERROR: 找不到 MASt3R 预训练权重: $PRETRAINED" >&2
    echo "       请修改本脚本里的 PRETRAINED 变量。" >&2
    exit 1
fi

OUT=/data2/jingxing/desc_test_double
if [ "${RESUME:-1}" = "1" ]; then
    mkdir -p "$OUT"                   # (默认 RESUME=1) 保留目录 -> 有 checkpoint-last.pth 就续,没有则从 --pretrained 开始
    echo ">> RESUME 模式(默认): 有 $OUT/checkpoint-last.pth 则从它继续,否则从 MASt3R 全新开始"
else
    rm -rf "$OUT" && mkdir -p "$OUT"  # RESUME=0: 强制全新空目录 -> 删掉旧 checkpoint,从 --pretrained 重新开始
fi

echo ">> descriptor-loss 测试  GPUS=$GPUS (nproc=$NPROC)  epochs=${EPOCHS:-200}  bs=${BS:-4}x accum2 (等效8)  out=$OUT"
echo ">> 启动后请确认日志里出现:  >> MASt3R descriptor head loaded OK"

CUDA_VISIBLE_DEVICES=0 python train.py \
    --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
    --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
    --model "Reloc3rRelpose(img_size=512)" \
    --pretrained "$PRETRAINED" \
    --freeze_encoder \
    --output_dir "$OUT" \
    --lr 1e-5 --warmup_epochs 0 --epochs ${EPOCHS:-100} \
    --batch_size ${BS:-8} --accum_iter 1 \
    --save_freq 10 --keep_freq 10 --eval_freq 150 --print_freq 20 \
    --num_workers 8 \
    --amp 1 \
    2>&1 | tee -a "$OUT/train.log"
