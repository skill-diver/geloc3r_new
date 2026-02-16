import argparse
import os
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12

from reloc3r.reloc3r_relpose import Reloc3rRelpose, setup_reloc3r_relpose_model, inference_relpose
from reloc3r.datasets import get_data_loader
from reloc3r.utils.metric import *
from reloc3r.utils.device import to_numpy

from tqdm import tqdm
# from pdb import set_trace as bb


def get_args_parser():
    parser = argparse.ArgumentParser(description='evaluation code for relative camera pose estimation')

    # model
    parser.add_argument('--model', type=str, 
        # default='Reloc3rRelpose(img_size=224)')
        default='Reloc3rRelpose(img_size=512)')
    
    parser.add_argument('--checkpoint', type=str, default=None,
                    help='Path to the model checkpoint file to load')
    
    # test set
    parser.add_argument('--test_dataset', type=str, 
        # default="ScanNet1500(resolution=(224,224), seed=777)")
        default="ScanNet1500(resolution=(512,384), seed=777)")
    parser.add_argument('--batch_size', type=int,
        default=1)
    parser.add_argument('--num_workers', type=int,
        default=10)
    parser.add_argument('--amp', type=int, default=1,
                                choices=[0, 1], help="Use Automatic Mixed Precision for pretraining")

    # parser.add_argument('--output_dir', type=str, 
    #     default='./output', help='path where to save the pose errors')

    return parser


def build_dataset(dataset, batch_size, num_workers, test=False):
    split = ['Train', 'Test'][test]
    print('Building {} data loader for {}'.format(split, dataset))
    loader = get_data_loader(dataset,
                             batch_size=batch_size,
                             num_workers=num_workers,
                             pin_mem=True,
                             shuffle=not (test),
                             drop_last=not (test))
    print('Dataset length: ', len(loader))
    return loader


def test(args):
    
    # if not os.path.exists(args.output_dir):
    #     os.makedirs(args.output_dir)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    reloc3r_relpose = setup_reloc3r_relpose_model(args.model, device)
    
    # 加载checkpoint
    if args.checkpoint:
        print(f'Loading checkpoint from {args.checkpoint}')
        
        # 直接使用weights_only=False加载（确保checkpoint来源可信）
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        
        # 根据checkpoint的结构，可能需要调整key的名称
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                reloc3r_relpose.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                reloc3r_relpose.load_state_dict(checkpoint['state_dict'])
            elif 'model' in checkpoint:
                reloc3r_relpose.load_state_dict(checkpoint['model'])
            else:
                # 尝试直接加载，假设checkpoint的keys就是state_dict的keys
                reloc3r_relpose.load_state_dict(checkpoint)
        else:
            # 如果checkpoint直接是state_dict
            reloc3r_relpose.load_state_dict(checkpoint)
        
        print('Checkpoint loaded successfully!')
    
    data_loader_test = {dataset.split('(')[0]: build_dataset(dataset, args.batch_size, args.num_workers, test=True)
                        for dataset in args.test_dataset.split('+')}

    # 开始评估
    rerrs, terrs = [], []
    
    # 调试计数器
    nan_pose_count = 0
    zero_transl_count = 0
    valid_count = 0
    
    for test_name, testset in data_loader_test.items():
        print('Testing {:s}'.format(test_name))
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(testset)):

                pose = inference_relpose(batch, reloc3r_relpose, device, use_amp=bool(args.amp))
                
                # 调试：检查位姿输出
                if batch_idx < 5:  # 打印前5个批次
                    print(f"\n批次 {batch_idx}:")
                    print(f"位姿形状: {pose.shape}")
                    print(f"位姿包含nan: {torch.isnan(pose).any()}")
                    print(f"位姿包含inf: {torch.isinf(pose).any()}")
                    print(f"位姿样例:\n{pose[0]}")

                view1, view2 = batch
                gt_pose2to1 = torch.inverse(view1['camera_pose']) @ view2['camera_pose']
                rerrs_prh = []
                terrs_prh = []

                # 旋转角度误差
                R_prd = pose[:,0:3,0:3]
                for sid in range(len(R_prd)):
                    rerr = get_rot_err(to_numpy(R_prd[sid]), to_numpy(gt_pose2to1[sid,0:3,0:3]))
                    rerrs_prh.append(rerr)
                    
                    # 调试旋转误差
                    if np.isnan(rerr) or np.isinf(rerr):
                        print(f"\n在批次 {batch_idx}, 样本 {sid} 出现NaN/Inf旋转误差")
                        print(f"预测的R:\n{to_numpy(R_prd[sid])}")
                        print(f"真实的R:\n{to_numpy(gt_pose2to1[sid,0:3,0:3])}")
                
                # 平移方向角度误差
                t_prd = pose[:,0:3,3]
                for sid in range(len(t_prd)): 
                    transl = to_numpy(t_prd[sid])
                    gt_transl = to_numpy(gt_pose2to1[sid,0:3,-1])
                    
                    # 调试平移
                    transl_norm = np.linalg.norm(transl)
                    gt_transl_norm = np.linalg.norm(gt_transl)
                    
                    if transl_norm < 1e-8 or gt_transl_norm < 1e-8:
                        zero_transl_count += 1
                        if batch_idx < 5:
                            print(f"\n在批次 {batch_idx}, 样本 {sid} 出现零/接近零的平移")
                            print(f"预测的t: {transl}, 范数: {transl_norm}")
                            print(f"真实的t: {gt_transl}, 范数: {gt_transl_norm}")
                        # 跳过此样本或特殊处理
                        terrs_prh.append(180.0)  # 零平移时给予最大误差
                    else:
                        transl_dir = transl / transl_norm
                        gt_transl_dir = gt_transl / gt_transl_norm
                        terr = get_transl_ang_err(transl_dir, gt_transl_dir)
                        terrs_prh.append(terr)
                        
                        if np.isnan(terr) or np.isinf(terr):
                            print(f"\n在批次 {batch_idx}, 样本 {sid} 出现NaN/Inf平移误差")
                            print(f"预测的t: {transl}, 归一化后: {transl_dir}")
                            print(f"真实的t: {gt_transl}, 归一化后: {gt_transl_dir}")
                        else:
                            valid_count += 1

                rerrs += rerrs_prh
                terrs += terrs_prh

        rerrs = np.array(rerrs)
        terrs = np.array(terrs)
        print(f'\n总共 {len(rerrs)} 对')
        print(f'零/接近零的平移: {zero_transl_count}')
        print(f'有效的平移误差: {valid_count}')
        print(f'旋转误差中的NaN: {np.isnan(rerrs).sum()}')
        print(f'平移误差中的NaN: {np.isnan(terrs).sum()}')
        print(f'旋转误差中的Inf: {np.isinf(rerrs).sum()}')
        print(f'平移误差中的Inf: {np.isinf(terrs).sum()}')

        # 打印一些统计信息
        valid_rerrs = rerrs[~np.isnan(rerrs) & ~np.isinf(rerrs)]
        valid_terrs = terrs[~np.isnan(terrs) & ~np.isinf(terrs)]
        if len(valid_rerrs) > 0:
            print(f'\n有效旋转误差 - 最小: {valid_rerrs.min():.2f}, 最大: {valid_rerrs.max():.2f}, 平均: {valid_rerrs.mean():.2f}')
        if len(valid_terrs) > 0:
            print(f'有效平移误差 - 最小: {valid_terrs.min():.2f}, 最大: {valid_terrs.max():.2f}, 平均: {valid_terrs.mean():.2f}')

        # auc
        print(error_auc(rerrs, terrs, thresholds=[5, 10, 20]))

        # # save err list to file
        # err_list = np.concatenate((rerrs[:,None], terrs[:,None]), axis=-1)
        # output_file = '{}/pose_error_list.txt'.format(args.output_dir)
        # np.savetxt(output_file, err_list)
        # print('Pose errors saved to {}'.format(output_file))


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    test(args)