# full-scale training on 8 H800 GPUs
# Increase NCCL timeout to 30 minutes (1800 seconds)
export NCCL_TIMEOUT=1800000000000000
NCCL_IB_DISABLE=0
NCCL_P2P_DISABLE=0
# Enable NCCL debug info to diagnose issues croco misc also give the data time, I can comment
# export NCCL_DEBUG=INFO
# Enable NCCL subsystem debugging for more details
# export NCCL_DEBUG_SUBSYS=ALL habitate miss files
#+ 50_000 @ WildRGBD(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter)" \

CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nproc_per_node=6 train.py \
    --train_dataset "50_000 @ Co3d(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ ARKitScenes(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ BlendedMVS(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ MegaDepth(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ StaticThings3D(resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ Waymo(resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ WildRGBD(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ RealEstate(split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter) \
                   + 50_000 @ Habitat(800000, split='train', resolution=[(512, 384), (512, 336), (512, 288), (512, 256), (512, 160)], transform=ColorJitter)" \
    --model "Reloc3rRelpose(img_size=512)" \
    --pretrained "/home/jingxing/reloc3r_FAR_fullscale/reloc3r_FAR/checkpoints/_full-scale_reloc3r_FAR_mixload_mast3rckpt/checkpoint-93.pth" \
    --lr 3e-6 --min_lr 1e-7 --warmup_epochs 2 --epochs 40 --batch_size 4  --accum_iter 1 \
    --save_freq 1 --keep_freq 1 --eval_freq 200 \
    --freeze_encoder \
    --num_workers 6 \
    --output_dir "checkpoints/_full-scale_reloc3r_FAR_mixload_10datasets_ft_from93_v1" \
    --quick_eval_fraction 0.1 \
    --quick_eval_dir "checkpoints/_full-scale_reloc3r_FAR_mixload_10datasets_ft_from93_v1_quickeval" \
    --amp 1
