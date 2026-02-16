# Running evaluation for scannet1500

# CUDA_VISIBLE_DEVICES=0 python eval_relpose.py \
#     --model "Reloc3rRelpose(img_size=224)" \
#     --checkpoint "checkpoints/_scannetpp-only_/checkpoint-best.pth" \
#     --test_dataset "ScanNet1500(resolution=(512,384), seed=777)" \

# Vanilla Loss training:
# CUDA_VISIBLE_DEVICES=1 python eval_relpose.py \
#     --model "Reloc3rRelpose(img_size=224)" \
#     --test_dataset "ScanNet1500(resolution=(224,224), seed=777)" \
#     --checkpoint "checkpoints/_scannetpp-only_/checkpoint-best.pth" \
#     # --batch_size 1 \
#     # --num_workers 4 \
#     # --amp 1

# Combined Loss:
CUDA_VISIBLE_DEVICES=2 python3 eval_relpose.py \
    --model "Reloc3rRelpose(img_size=512)" \
    --test_dataset "ScanNet1500(resolution=(512,384), seed=777)" \
    --checkpoint "checkpoints/_scannetpp-only_512_Conf_FAR/checkpoint-195.pth" \
    # --batch_size 1 \
    # --num_workers 4 \
    # --amp 1


# Running evaluation for megadepth1500

# CUDA_VISIBLE_DEVICES=0 python eval_relpose.py \
#     --model "Reloc3rRelpose(img_size=512)" \
#     --test_dataset "MegaDepth_valid(resolution=(512,384), seed=777)" \
#     --checkpoint "/cis/home/jli435/reloc3r_new/reloc3r_exp/checkpoints/_full-scale_/checkpoint-8.pth"
