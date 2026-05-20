#!/bin/bash
# ── ScanNet1500 评估 (asymmetric + InfoNCE 训练产出的 ckpt) ────────────────
# 路径很关键:本脚本走的是 FAR (asymmetric) 那份模型代码,可正确加载训练 ckpt。
# vanilla reloc3r 的 scripts/eval_scannet1500.sh 是 symmetric, 加载 asymmetric
# ckpt 会把 dec_blocks2/desc_head2 丢弃, branch2 pose 算错, 结果无意义。
#
# 用法:
#   bash scripts/eval_scannet1500.sh                                   # 默认 ckpt-last + GPU 1
#   CKPT=/data2/jingxing/desc_test_double/checkpoint-20.pth bash scripts/eval_scannet1500.sh
#   GPU=3 CKPT=/path/to/checkpoint.pth bash scripts/eval_scannet1500.sh
#   AMP=0 bash scripts/eval_scannet1500.sh                             # 关 amp (默认开)
#
# 输出: {'auc@5': ..., 'auc@10': ..., 'auc@20': ...}
#       max(rotation°, translation_direction°) 累积 recall AUC, [0,1] 越高越好.
#
# 基线 (用同一脚本跑过):
#   vanilla reloc3r (官方 HF 权重):     auc@5=0.112  @10=0.351  @20=0.590
#   asymmetric+sigmoid (旧坍缩):        auc@5=0.042  @10=0.178  @20=0.402
#   asymmetric+InfoNCE ckpt-20:         auc@5=0.182  @10=0.439  @20=0.660
# ─────────────────────────────────────────────────────────────────────────
set -e

cd "$(dirname "$0")/.." || exit 1     # -> reloc3r_FAR_onlyworkonscannet/ (FAR 训练目录)

GPU=${GPU:-0}
CKPT=${CKPT:-/data2/jingxing/desc_test_double/checkpoint-100.pth}
AMP=${AMP:-1}

if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint 不存在: $CKPT" >&2
    echo "       用 CKPT=/path/to/checkpoint.pth bash $0 指定." >&2
    exit 1
fi

echo ">> ScanNet1500 eval"
echo ">>   GPU=$GPU  AMP=$AMP"
echo ">>   ckpt=$CKPT"
echo ">>   model: Reloc3rRelpose(img_size=512)  [asymmetric branch via $(pwd)/reloc3r/reloc3r_relpose.py]"
echo

CUDA_VISIBLE_DEVICES=$GPU python3 eval_relpose.py \
    --model "Reloc3rRelpose(img_size=512)" \
    --test_dataset "ScanNet1500(resolution=(512,384), seed=777)" \
    --checkpoint "$CKPT" \
    --amp "$AMP"
