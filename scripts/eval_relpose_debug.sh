CUDA_VISIBLE_DEVICES=2 python3 eval_relpose_debug.py \
    --model "Reloc3rRelpose(img_size=512)" \
    --test_dataset "ScanNet1500(resolution=(512,384), seed=777)" \
    --checkpoint "checkpoints/_scannetpp-only_512_Conf_FAR/checkpoint-last.pth" \
    --batch_size 1 \
    --num_workers 4 \
    --amp 1