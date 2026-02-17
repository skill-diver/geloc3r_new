# training with scannetpp on a single 3090 GPU

# CUDA_VISIBLE_DEVICES=7 python train.py \
#     --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(224, 224)], transform=ColorJitter)" \
#     --test_dataset "1_000 @ ScanNet1500(resolution=(224, 224), seed=777)" \
#     --train_criterion "DescriptorGuidedPoseLoss(pose_weight=0.5, desc_weight=0.5)" \
#     --test_criterion "DescriptorGuidedPoseLoss(pose_weight=1, desc_weight=0)" \
#     --model "Reloc3rRelpose(img_size=224, output_descriptors=True)" \
#     --pretrained "checkpoints/DUSt3R_ViTLarge_BaseDecoder_224_linear.pth" \
#     --lr 1e-5 --warmup_epochs 0 --epochs 100 --batch_size 8 --accum_iter 1 \
#     --save_freq 10 --keep_freq 10 --eval_freq 1 \
#     --freeze_encoder \
#     --amp 1 \
#     --num_workers 8 \
#     --output_dir "checkpoints/_scannetpp-only_desc_pose_loss_linearhead" 

# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --rdzv-endpoint=localhost:19000 train.py \
#     --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
#     --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
#     --model "Reloc3rRelpose(img_size=512)" \
#     --pretrained "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth" \
#     --lr 1e-5 --warmup_epochs 0 --epochs 100 --batch_size 6 --accum_iter 1 \
#     --save_freq 10 --keep_freq 10 --eval_freq 1 \
#     --freeze_encoder \
#     --amp 1 \
#     --num_workers 8 \
#     --output_dir "checkpoints/_scannetpp-only_512_posehead_combine_mast3rckpt_test" 
#     # --train_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \
#     # --test_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \

# vanilla training

# CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --rdzv-endpoint=localhost:19000 train.py \
#     --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
#     --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
#     --model "Reloc3rRelpose(img_size=512)" \
#     --pretrained "checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth" \
#     --lr 1e-5 --warmup_epochs 0 --epochs 200 --batch_size 6 --accum_iter 1 \
#     --save_freq 10 --keep_freq 10 --eval_freq 1 \
#     --freeze_encoder \
#     --output_dir "checkpoints/_scannetpp-only_vanilla" 


# CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --rdzv-endpoint=localhost:19000
# # For training
CUDA_VISIBLE_DEVICES=5,6,7 torchrun --nproc_per_node=3 --rdzv-endpoint=localhost:19000 train.py \
    --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
    --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
    --model "Reloc3rRelpose(img_size=512)" \
    --pretrained "/home/jingxing/reloc3r_FAR_onlyworksonscannet_problem_figured_out/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth" \
    --lr 1e-5 --warmup_epochs 0 --epochs 400 --batch_size 6 --accum_iter 1 \
    --save_freq 10 --keep_freq 10 --eval_freq 400 \
    --freeze_encoder \
    --amp 1 \
    --num_workers 8 \
    --output_dir "checkpoints/_scannetpp-only_512_Conf_FAR" 

    # this is fully train from reloc3r_exp: "/cis/home/jli435/reloc3r_new/reloc3r_exp/checkpoints/_scannetpp-only_512_confweight_debug" 
   # --train_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \
   # --test_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \

# # For Sanity Test
#  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --rdzv-endpoint=localhost:19000 train.py \
#     --train_dataset "10_000 @ ScanNetpp(split='train', resolution=[(512, 384), (512, 336), (512, 288)], transform=ColorJitter)" \
#     --test_dataset "1_000 @ ScanNet1500(resolution=(512, 384), seed=777)" \
#     --model "Reloc3rRelpose(img_size=512)" \
#     --pretrained "/cis/home/jli435/reloc3r_new/reloc3r_exp/checkpoints/Reloc3r-512.pth" \
#     --lr 1e-5 --warmup_epochs 0 --epochs 200 --batch_size 3 --accum_iter 1 \
#     --save_freq 10 --keep_freq 10 --eval_freq 1 \
#     --freeze_encoder \
#     --amp 1 \
#     --num_workers 8 \
#     --output_dir "checkpoints/_scannetpp-only_512_posehead_combine_mast3rckpt_sanity_check" 
#     # --train_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \
#     # --test_criterion "SymmetricDescriptorGuidedPoseLoss(pose_weight=1)" \


