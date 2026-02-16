# references: DUSt3R: https://github.com/naver/dust3r

import os
from copy import copy, deepcopy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from dust3r.utils.geometry import (
    inv_pose_torch,
    depthmap_to_camera_coordinates_torch,
    sample_anchors_grid_torch,
    geotrf_torch,
    project_points_torch,
    normalize_grid_coords_torch
)

MIN_VALID_DEPTH = 0.1  # 10cm
MAX_VALID_DEPTH = 10.0  # 10m
DESC_LOSS_TEMPERATURE = 1.0 

# ===== CONFIDENCE WEIGHTING CONFIG =====
USE_CONFIDENCE_WEIGHTING = True   # 主开关：是否使用confidence-based weighting
CONFIDENCE_MIN_WEIGHT = 0.1      # 最小权重值
CONFIDENCE_MAX_WEIGHT = 1.0      # 最大权重值
CONFIDENCE_SHARPNESS = 2.0       # 权重分布的锐度

# 全局调试开关 - 设为False完全禁用调试输出
DEBUG_MODE = False  # confidence sampling已验证，关闭调试输出

#os.environ.get('RELOC3R_DEBUG', '0') == '1'

def debug_print(msg, force=False):
    """条件调试输出 - 只在DEBUG_MODE时输出"""
    if DEBUG_MODE or force:
        print(msg)

def check_pose_sanity(pose, max_translation=10.0, ortho_threshold=0.01):
    """
    检查位姿矩阵的合理性
    """
    if pose.shape[-2:] != (4, 4):
        return False
    
    # 检查旋转矩阵的正交性
    R = pose[..., :3, :3]
    I = torch.eye(3, device=R.device, dtype=R.dtype)
    if R.ndim == 3:
        I = I.unsqueeze(0).expand_as(R)
    
    RRT = torch.matmul(R, R.transpose(-1, -2))
    ortho_error = (RRT - I).abs().max()
    
    # 检查行列式
    det = torch.det(R)
    det_error = (det - 1.0).abs().max()
    
    # 检查平移量
    t = pose[..., :3, 3]
    t_norm = t.norm(dim=-1).max()
    
    is_valid = (ortho_error < ortho_threshold) and \
               (det_error < 0.1) and \
               (t_norm < max_translation)
    
    return is_valid.item() if torch.is_tensor(is_valid) else is_valid


class LLoss (nn.Module):
    """ L-norm loss
    """

    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, a, b):
        assert a.shape == b.shape and a.ndim >= 2 and 1 <= a.shape[-1] <= 3, f'Bad shape = {a.shape}'
        dist = self.distance(a, b)
        assert dist.ndim == a.ndim-1  # one dimension less
        if self.reduction == 'none':
            return dist
        if self.reduction == 'sum':
            return dist.sum()
        if self.reduction == 'mean':
            return dist.mean() if dist.numel() > 0 else dist.new_zeros(())
        raise ValueError(f'bad {self.reduction=} mode')

    def distance(self, a, b):
        raise NotImplementedError()


class L21Loss (LLoss):
    """ Euclidean distance between 3d points  """

    def distance(self, a, b):
        return torch.norm(a - b, dim=-1)  # normalized L2 distance


L21 = L21Loss()


class Criterion (nn.Module):
    def __init__(self, criterion=None):
        super().__init__()
        # 修复bb()错误
        assert isinstance(criterion, LLoss), f'{criterion} is not a proper criterion!'
        self.criterion = copy(criterion)

    def get_name(self):
        return f'{type(self).__name__}({self.criterion})'

    def with_reduction(self, mode):
        res = loss = deepcopy(self)
        while loss is not None:
            assert isinstance(loss, Criterion)
            loss.criterion.reduction = 'none'  # make it return the loss for each sample
            loss = loss._loss2  # we assume loss is a Multiloss
        return res


class MultiLoss (nn.Module):
    """ Easily combinable losses (also keep track of individual loss values):
        loss = MyLoss1() + 0.1*MyLoss2()
    Usage:
        Inherit from this class and override get_name() and compute_loss()
    """

    def __init__(self):
        super().__init__()
        self._alpha = 1
        self._loss2 = None

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError()

    def get_name(self):
        raise NotImplementedError()

    def __mul__(self, alpha):
        assert isinstance(alpha, (int, float))
        res = copy(self)
        res._alpha = alpha
        return res
    __rmul__ = __mul__  # same

    def __add__(self, loss2):
        assert isinstance(loss2, MultiLoss)
        res = cur = copy(self)
        # find the end of the chain
        while cur._loss2 is not None:
            cur = cur._loss2
        cur._loss2 = loss2
        return res

    def __repr__(self):
        name = self.get_name()
        if self._alpha != 1:
            name = f'{self._alpha:g}*{name}'
        if self._loss2:
            name = f'{name} + {self._loss2}'
        return name

    def forward(self, *args, **kwargs):
        loss = self.compute_loss(*args, **kwargs)

        if isinstance(loss, tuple):
            loss, details = loss
        elif loss.ndim == 0:
            details = {self.get_name(): float(loss)}
        else:
            details = {}
        loss = loss * self._alpha

        if self._loss2:
            loss2, details2 = self._loss2(*args, **kwargs)
            loss = loss + loss2
            details |= details2

        return loss, details


class RelativeCameraPoseRegression(Criterion, MultiLoss): 
    def __init__(self, criterion):
        super().__init__(criterion)
        self.PoseLoss = Reloc3rPoseLoss() 

    def get_poses(self, gt1, gt2, pose1, pose2):
        gt_pose2to1 = torch.inverse(gt1['camera_pose']) @ gt2['camera_pose']
        gt_pose1to2 = torch.inverse(gt2['camera_pose']) @ gt1['camera_pose']
        pr_pose2to1 = pose2['pose'] 
        pr_pose1to2 = pose1['pose']
        return gt_pose2to1, pr_pose2to1, gt_pose1to2, pr_pose1to2, {}

    def compute_loss(self, gt1, gt2, pose1, pose2, **kw):

        gt_pose2to1, pr_pose2to1, gt_pose1to2, pr_pose1to2, monitoring = self.get_poses(gt1, gt2, pose1, pose2)

        # compute loss
        loss_pose2, loss_Terr2, loss_Rerr2 = self.PoseLoss(pr_pose2to1, gt_pose2to1)
        loss_pose1, loss_Terr1, loss_Rerr1 = self.PoseLoss(pr_pose1to2, gt_pose1to2)

        # record and return details
        self_name = type(self).__name__
        details = {
                   self_name+'_terr1': float(loss_Terr1*180 / math.pi),
                   self_name+'_rerr1': float(loss_Rerr1*180 / math.pi),
                   self_name+'_terr2': float(loss_Terr2*180 / math.pi),
                   self_name+'_rerr2': float(loss_Rerr2*180 / math.pi),
                  }
        return loss_pose1 + loss_pose2, dict(pose_loss = float(loss_pose1 + loss_pose2), **(details | monitoring))


class Reloc3rPoseLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pose_pred, pose_gt):
        t = pose_pred[:,0:3,-1]
        tgt = pose_gt[:,0:3,-1]
        R = pose_pred[:, :3, :3]
        Rgt = pose_gt[:, :3, :3]

        trans_loss = self.transl_ang_loss(t, tgt)
        rot_loss = self.rot_ang_loss(R, Rgt)
        loss =  trans_loss + rot_loss
        return loss, trans_loss, rot_loss

    def transl_ang_loss(self, t, tgt, eps=1e-6):
        """
        Args: 
            t: estimated translation vector [B, 3]
            tgt: ground-truth translation vector [B, 3]
        Returns: 
            T_err: translation direction angular error 
        """
        t_norm = torch.norm(t, dim=1, keepdim=True)
        t_normed = t / (t_norm + eps)
        tgt_norm = torch.norm(tgt, dim=1, keepdim=True)
        tgt_normed = tgt / (tgt_norm + eps)
        cosine = torch.sum(t_normed * tgt_normed, dim=1)
        T_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))  # handle numerical errors and NaNs
        return T_err.mean()

    def rot_ang_loss(self, R, Rgt, eps=1e-6):
        """
        Args:
            R: estimated rotation matrix [B, 3, 3]
            Rgt: ground-truth rotation matrix [B, 3, 3]
        Returns:  
            R_err: rotation angular error 
        """
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))  # handle numerical errors and NaNs
        return R_err.mean()


import torch.nn.functional as F
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as SciPyRotation
from scipy.spatial.transform import Slerp

# ===== FAR-inspired Enhanced RANSAC Solver =====
def enhanced_ransac(pts_3d, pts_2d, weights, T_reg, intrinsics, 
                   num_iterations=100, threshold=1.0, beta=0.5):
    """
    Enhanced RANSAC solver with weighted sampling and prior guidance.
    Based on FAR's prior_ransac implementation.
    
    Args:
        pts_3d: 3D points in camera 1 [N, 3] or [B, N, 3]
        pts_2d: 2D projections in camera 2 [N, 2] or [B, N, 2]
        weights: Correspondence weights from FusionTransformer [N] or [B, N]
        T_reg: Prior pose from regression [4, 4] or [B, 4, 4]
        intrinsics: Camera intrinsics [3, 3] or [B, 3, 3]
        num_iterations: Number of RANSAC iterations
        threshold: Inlier threshold in pixels
        beta: Weight for prior guidance
    
    Returns:
        T_solver: Solved pose [4, 4] or [B, 4, 4]
        inliers: Inlier mask [N] or [B, N]
    """
    device = pts_3d.device
    
    # Handle batch processing
    if pts_3d.ndim == 3:  # Batch mode [B, N, 3]
        B = pts_3d.shape[0]
        T_solver_list = []
        inliers_list = []
        
        for b in range(B):
            T_solver_b, inliers_b = enhanced_ransac(
                pts_3d[b], pts_2d[b], weights[b], T_reg[b], intrinsics[b],
                num_iterations, threshold, beta
            )
            T_solver_list.append(T_solver_b)
            inliers_list.append(inliers_b)
        
        return torch.stack(T_solver_list), torch.stack(inliers_list)
    
    # Single batch processing
    N = pts_3d.shape[0]
    
    if N < 6:  # Need at least 6 points for PnP
        return T_reg, torch.ones(N, dtype=torch.bool, device=device)
    
    # Convert to numpy for OpenCV
    pts_3d_np = pts_3d.cpu().numpy().astype(np.float32)
    pts_2d_np = pts_2d.cpu().numpy().astype(np.float32)
    weights_np = weights.cpu().numpy().astype(np.float32)
    intrinsics_np = intrinsics.cpu().numpy().astype(np.float32)
    
    # Weighted sampling probabilities
    probs = weights_np / weights_np.sum()
    
    best_inliers = 0
    best_T = T_reg
    best_mask = torch.ones(N, dtype=torch.bool, device=device)
    
    for _ in range(num_iterations):
        # Weighted random sampling
        try:
            indices = np.random.choice(N, size=6, p=probs, replace=False)
        except:
            # Fallback to uniform sampling
            indices = np.random.choice(N, size=6, replace=False)
        
        sample_3d = pts_3d_np[indices]
        sample_2d = pts_2d_np[indices]
        
        # Solve PnP
        try:
            success, rvec, tvec = cv2.solvePnP(
                sample_3d.reshape(-1, 1, 3),
                sample_2d.reshape(-1, 1, 2),
                intrinsics_np,
                None,
                flags=cv2.SOLVEPNP_EPNP
            )
            
            if not success:
                continue
                
            # Convert to transformation matrix
            R_cv, _ = cv2.Rodrigues(rvec)
            T_candidate = np.eye(4, dtype=np.float32)
            T_candidate[:3, :3] = R_cv
            T_candidate[:3, 3] = tvec.flatten()
            
            # Convert back to torch
            T_candidate = torch.from_numpy(T_candidate).to(device)
            
            # Project all points and compute inliers
            pts_3d_h = torch.cat([pts_3d, torch.ones(N, 1, device=device)], dim=1)
            pts_proj_h = (T_candidate @ pts_3d_h.T).T
            pts_proj_3d = pts_proj_h[:, :3]
            
            # Check if points are in front of camera
            valid_depth = pts_proj_3d[:, 2] > 0
            
            # Project to image
            pts_proj_2d = torch.mm(intrinsics, pts_proj_3d.T).T
            pts_proj_2d = pts_proj_2d[:, :2] / (pts_proj_2d[:, 2:3] + 1e-8)
            
            # Compute reprojection error
            reproj_error = torch.norm(pts_proj_2d - pts_2d, dim=1)
            inlier_mask = (reproj_error < threshold) & valid_depth
            num_inliers = inlier_mask.sum().item()
            
            # Prior guidance: add bonus based on similarity to T_reg
            pose_diff = torch.norm(T_candidate - T_reg, 'fro')
            prior_score = torch.exp(-pose_diff / 10.0)  # Exponential decay
            total_score = num_inliers + beta * prior_score
            
            if total_score > best_inliers:
                best_inliers = total_score
                best_T = T_candidate
                best_mask = inlier_mask
                
        except (cv2.error, np.linalg.LinAlgError, ValueError) as e:
            # Skip this iteration for specific known errors
            continue
        except Exception as e:
            # Log unexpected errors but continue
            print(f"Warning: Unexpected error in RANSAC iteration {iteration}: {e}")
            continue
    
    return best_T, best_mask

def se3_interpolation(alpha, T1, T2):
    """
    SE(3) interpolation between two poses.
    Based on FAR's pose fusion mechanism.
    
    Args:
        alpha: Interpolation weight [0, 1]
        T1: First pose [4, 4]
        T2: Second pose [4, 4]
    
    Returns:
        T_interp: Interpolated pose [4, 4]
    """
    device = T1.device
    
    # Extract rotation and translation
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    
    # Convert to numpy for scipy
    R1_np = R1.cpu().numpy()
    R2_np = R2.cpu().numpy()
    
    # Rotation interpolation using SLERP
    try:
        rot1 = SciPyRotation.from_matrix(R1_np)
        rot2 = SciPyRotation.from_matrix(R2_np)
        
        # Create SLERP interpolator
        slerp = Slerp([0, 1], SciPyRotation.concatenate([rot1, rot2]))
        R_interp = slerp(alpha.cpu().numpy())
        R_interp = torch.from_numpy(R_interp.as_matrix()).to(device).float()
    except:
        # Fallback to linear interpolation
        R_interp = alpha * R1 + (1 - alpha) * R2
    
    # Translation interpolation (linear)
    t_interp = alpha * t1 + (1 - alpha) * t2
    
    # Construct interpolated pose
    T_interp = torch.eye(4, device=device)
    T_interp[:3, :3] = R_interp
    T_interp[:3, 3] = t_interp
    
    return T_interp

def add_cycle_consistency_loss(output1, output2, weight=0.1):
    """添加循环一致性损失"""
    pose_1to2 = output1['pose']
    pose_2to1 = output2['pose']
    
    # 理想情况下：pose_1to2 @ pose_2to1 = I
    cycle = torch.matmul(pose_1to2, pose_2to1)
    identity = torch.eye(4, device=cycle.device).unsqueeze(0)
    cycle_loss = F.mse_loss(cycle, identity.expand_as(cycle))
    
    return weight * cycle_loss

def compute_far_loss(output1, output2, device):
    """计算FAR模块的训练损失"""
    far_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
    far_details = {}
    
    # 检查是否有FAR模块的输出
    if ('fusion_alpha' in output1 and 'correspondence_weights' in output1 and 
        'desc' in output1 and 'desc' in output2):
        
        alpha = output1['fusion_alpha']  # [B, 1]
        w_i = output1['correspondence_weights']  # [B, N]
        desc1 = output1['desc']  # [B, H, W, D]
        desc2 = output2['desc']  # [B, H, W, D]
        
        # 1. Alpha正则化损失：鼓励alpha在合理范围内
        # alpha应该在[0, 1]范围内，但不要过于极端
        alpha_reg_loss = torch.mean((alpha - 0.5) ** 2)  # 鼓励alpha接近0.5
        
        # 2. 对应关系一致性损失：鼓励对应关系权重的平滑性
        # w_i应该是有意义的注意力分布
        B, N = w_i.shape
        if N > 1:
            # 计算相邻权重的差异，鼓励平滑性
            w_i_diff = w_i[:, 1:] - w_i[:, :-1]  # [B, N-1]
            smoothness_loss = torch.mean(w_i_diff ** 2)
        else:
            smoothness_loss = torch.tensor(0.0, device=device)
        
        # 3. 描述子一致性损失：使用对应关系权重加权的描述子相似性
        B, H, W, D = desc1.shape
        desc1_flat = desc1.view(B, H*W, D)  # [B, N_full, D]
        desc2_flat = desc2.view(B, H*W, D)  # [B, N_full, D]
        
        # 下采样匹配w_i的维度
        stride = 4
        desc1_sub = desc1_flat[:, ::stride, :]  # [B, N_sub, D]
        desc2_sub = desc2_flat[:, ::stride, :]  # [B, N_sub, D]
        
        # 确保维度匹配
        N_sub = desc1_sub.shape[1]
        if w_i.shape[1] != N_sub:
            # 如果维度不匹配，调整w_i
            if w_i.shape[1] > N_sub:
                w_i_adjusted = w_i[:, :N_sub]
            else:
                # 重复填充
                repeat_factor = (N_sub + w_i.shape[1] - 1) // w_i.shape[1]
                w_i_repeated = w_i.repeat(1, repeat_factor)
                w_i_adjusted = w_i_repeated[:, :N_sub]
        else:
            w_i_adjusted = w_i
        
        # 计算加权的描述子相似性
        desc1_norm = F.normalize(desc1_sub, p=2, dim=-1)
        desc2_norm = F.normalize(desc2_sub, p=2, dim=-1)
        
        # 计算余弦相似性
        similarity = torch.sum(desc1_norm * desc2_norm, dim=-1)  # [B, N_sub]
        
        # 使用对应关系权重加权
        weighted_similarity = similarity * w_i_adjusted  # [B, N_sub]
        
        # 鼓励高相似性
        consistency_loss = -torch.mean(weighted_similarity)
        
        # 组合所有FAR损失
        weight_alpha_reg = 0.01
        weight_smoothness = 0.005
        weight_consistency = 0.02
        
        far_loss = (weight_alpha_reg * alpha_reg_loss + 
                   weight_smoothness * smoothness_loss + 
                   weight_consistency * consistency_loss)
        
        far_details = {
            'far_alpha_reg_loss': alpha_reg_loss.item(),
            'far_smoothness_loss': smoothness_loss.item(),
            'far_consistency_loss': consistency_loss.item(),
            'far_alpha_mean': alpha.mean().item(),
            'far_weights_entropy': -torch.sum(w_i_adjusted * torch.log(w_i_adjusted + 1e-8), dim=-1).mean().item()
        }
    
    return far_loss, far_details

def verify_pose_direction(pose_pred, pose_gt, pts_sample, view_idx=0):
    """验证预测姿态的方向是否正确"""
    debug_print(f"\n=== POSE DIRECTION VERIFICATION (View {view_idx}) ===")
    
    # 计算旋转角度差异
    R_pred = pose_pred[:, :3, :3]
    R_gt = pose_gt[:, :3, :3]
    R_diff = torch.matmul(R_pred.transpose(-1, -2), R_gt)
    trace = torch.diagonal(R_diff, dim1=-2, dim2=-1).sum(-1)
    angle_diff = torch.acos(torch.clamp((trace - 1) / 2, -1, 1))
    
    debug_print(f"  Rotation angle difference: {angle_diff[0]*180/np.pi:.2f}° (mean: {angle_diff.mean()*180/np.pi:.2f}°)")
    
    # 检查平移方向
    t_pred = pose_pred[:, :3, 3]
    t_gt = pose_gt[:, :3, 3]
    t_dot = (t_pred * t_gt).sum(dim=-1) / (t_pred.norm(dim=-1) * t_gt.norm(dim=-1) + 1e-8)
    t_angle = torch.acos(torch.clamp(t_dot, -1, 1))
    
    debug_print(f"  Translation angle difference: {t_angle[0]*180/np.pi:.2f}° (mean: {t_angle.mean()*180/np.pi:.2f}°)")
    
    # 测试投影一些点
    if pts_sample is not None and len(pts_sample) > 0:
        n_test = min(10, pts_sample.shape[1])
        test_pts = pts_sample[:, :n_test]
        
        # 使用预测姿态投影
        pts_proj_pred = geotrf_torch(pose_pred, test_pts)
        z_pred = pts_proj_pred[..., 2]
        
        # 使用GT姿态投影
        pts_proj_gt = geotrf_torch(pose_gt, test_pts)
        z_gt = pts_proj_gt[..., 2]
        
        # 使用反向姿态投影
        pose_pred_inv = torch.inverse(pose_pred)
        pts_proj_inv = geotrf_torch(pose_pred_inv, test_pts)
        z_inv = pts_proj_inv[..., 2]
        
        debug_print(f"  Test projection results (first {n_test} points):")
        debug_print(f"    - Using pred pose: {(z_pred > 0).float().mean():.1%} points in front")
        debug_print(f"    - Using GT pose: {(z_gt > 0).float().mean():.1%} points in front")
        debug_print(f"    - Using inverse pred: {(z_inv > 0).float().mean():.1%} points in front")
    
    # 决定是否需要反转
    need_inverse = False
    if angle_diff.mean() > np.pi / 2:
        debug_print("  WARNING: Large rotation difference, might need inverse")
        need_inverse = True
    
    if t_angle.mean() > np.pi / 2:
        debug_print("  WARNING: Translation pointing opposite direction")
        need_inverse = True
    
    if need_inverse:
        debug_print("  => USING INVERSE POSE")
        result = torch.inverse(pose_pred)
    else:
        debug_print("  => USING ORIGINAL POSE")
        result = pose_pred
    
    debug_print("=== END POSE VERIFICATION ===\n")
    return result

def soft_scale_adjustment(scale_factor, threshold=1.5, debug_mode=True):
    """软过渡的尺度调整，避免训练不稳定"""
    if debug_mode and DEBUG_MODE:
        debug_print(f"\n=== SCALE ADJUSTMENT ===")
        debug_print(f"  Input scale factor: {scale_factor:.4f}")
    
    if scale_factor > threshold:
        # 渐进式调整，只调整超出部分的50%
        adjustment = 1.0 + (scale_factor - 1.0) * 0.5
        if debug_mode and DEBUG_MODE:
            debug_print(f"  Scale too large (>{threshold}), soft adjustment: {adjustment:.4f}")
    elif scale_factor < 1.0/threshold:
        adjustment = 1.0 - (1.0 - scale_factor) * 0.5
        if debug_mode and DEBUG_MODE:
            debug_print(f"  Scale too small (<{1.0/threshold:.4f}), soft adjustment: {adjustment:.4f}")
    else:
        adjustment = 1.0
        if debug_mode and DEBUG_MODE:
            debug_print(f"  Scale within threshold, no adjustment needed")
    
    if debug_mode and DEBUG_MODE:
        debug_print("=== END SCALE ADJUSTMENT ===\n")
    
    return adjustment

def loss_of_one_batch(batch, model, criterion, device, use_amp=False, ret=None, epoch=0, data_iter_step=0):
    """
    Calculates loss for one batch, including pose loss, descriptor similarity loss,
    and cycle consistency loss.
    """
    view1, view2 = batch
    output1, output2 = None, None 

    # --- Move data to device ---
    required_keys = ['img', 'camera_intrinsics', 'camera_pose', 'depthmap']
    for i, view_batch_dict in enumerate(batch):
        for name in required_keys:
            if name not in view_batch_dict:
                continue
            
            # Convert numpy to tensor if needed
            if isinstance(view_batch_dict[name], np.ndarray) and not isinstance(view_batch_dict[name], torch.Tensor):
                try:
                    view_batch_dict[name] = torch.from_numpy(view_batch_dict[name])
                except Exception as e:
                    continue

            # Move to device
            if isinstance(view_batch_dict[name], torch.Tensor):
                if view_batch_dict[name].device != device:
                    view_batch_dict[name] = view_batch_dict[name].to(device, non_blocking=True)

    # --- Model Forward ---
    with torch.cuda.amp.autocast(enabled=bool(use_amp)):
        output1, output2 = model(view1, view2)

    # --- Loss Calculation ---
    with torch.cuda.amp.autocast(enabled=False):
        pose_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        pose_loss_details = {}
        desc_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        cycle_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        num_valid_pairs = 0

        # Check model outputs
        if output1 is None or output2 is None:
            total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            loss_details = {"error": "ModelOutputNone", "pose_loss": 0.0, "desc_loss": 0.0, 
                           "cycle_loss": 0.0, "num_valid_pairs": 0}
            result = dict(view1=view1, view2=view2, pose1=output1, pose2=output2, 
                         loss=total_loss, loss_details=loss_details)
            if ret == 'loss': return total_loss, loss_details
            else: return result

        # Get batch size
        B = output1['pose'].shape[0]

        # Basic pose validation
        debug_print("\n=== POSE DEFINITION CHECK ===")
        debug_print(f"output1['pose'] shape: {output1['pose'].shape}")
        debug_print(f"output2['pose'] shape: {output2['pose'].shape}")

        identity_check = output1['pose'] @ output2['pose']
        debug_print(f"Should be close to identity? Error: {(identity_check - torch.eye(4, device=identity_check.device)).abs().max():.4f}")

        # Calculate GT relative pose (for pose loss)
        gt_pose_w_c1 = view1['camera_pose'].float()
        gt_pose_w_c2 = view2['camera_pose'].float()
        gt_pose_c1_w = inv_pose_torch(gt_pose_w_c1)
        gt_pose_c2_w = inv_pose_torch(gt_pose_w_c2)
        gt_pose_c2_c1 = gt_pose_c2_w @ gt_pose_w_c1

        # 检查GT姿态计算
        gt_pose_c1_c2 = inv_pose_torch(view1['camera_pose']) @ view2['camera_pose']
        gt_pose_c2_c1_check = inv_pose_torch(view2['camera_pose']) @ view1['camera_pose']

        # Numerical stability checks
        debug_print(f"output1['pose'] has NaN? {torch.isnan(output1['pose']).any()}")
        debug_print(f"output1['pose'] has Inf? {torch.isinf(output1['pose']).any()}")
        debug_print(f"output2['pose'] has NaN? {torch.isnan(output2['pose']).any()}")
        debug_print(f"output2['pose'] has Inf? {torch.isinf(output2['pose']).any()}")

        # Calculate Pose Loss
        if criterion is not None and isinstance(criterion, RelativeCameraPoseRegression):
            loss_tuple_pose = criterion(view1, view2, output1, output2) 
            if loss_tuple_pose is not None and isinstance(loss_tuple_pose, tuple) and len(loss_tuple_pose) == 2:
                pose_loss, pose_loss_details = loss_tuple_pose
                if not (torch.is_tensor(pose_loss) and torch.isfinite(pose_loss)):
                    pose_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                if not isinstance(pose_loss_details, dict): 
                    pose_loss_details = {}
            else:
                pose_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                pose_loss_details = {}
        else:
            pose_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            pose_loss_details = {}

        # Calculate Cycle Consistency Loss
        if 'pose' in output1 and 'pose' in output2:
            cycle_loss = add_cycle_consistency_loss(output1, output2, weight=0.1)
            if not torch.isfinite(cycle_loss):
                cycle_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

        # Calculate Descriptor Similarity Loss
        desc_prereqs_ok = (isinstance(output1, dict) and 'desc' in output1 and output1['desc'] is not None and
                           isinstance(output2, dict) and 'desc' in output2 and output2['desc'] is not None and
                           'camera_intrinsics' in view1 and view1['camera_intrinsics'] is not None and
                           'depthmap' in view1 and view1['depthmap'] is not None and
                           'camera_intrinsics' in view2 and view2['camera_intrinsics'] is not None)

        if desc_prereqs_ok:
            # Extract descriptors
            desc1_orig = output1['desc'].float()
            desc2_orig = output2['desc'].float()

            # **NEW: Step 1 - 检查confidence map**
            debug_print("\n=== CONFIDENCE MAP CHECK ===")
            
            # 检查是否有confidence
            conf1 = output1.get('conf', None)
            conf2 = output2.get('conf', None)
            desc_conf1 = output1.get('desc_conf', None)
            desc_conf2 = output2.get('desc_conf', None)
            
            debug_print(f"Available keys in output1: {list(output1.keys())}")
            debug_print(f"Available keys in output2: {list(output2.keys())}")
            
            if conf1 is not None:
                debug_print(f"conf1 shape: {conf1.shape}, dtype: {conf1.dtype}")
                debug_print(f"conf1 range: [{conf1.min():.4f}, {conf1.max():.4f}]")
                debug_print(f"conf1 mean: {conf1.mean():.4f}")
            else:
                debug_print("conf1 is None")
            
            if desc_conf1 is not None:
                debug_print(f"desc_conf1 shape: {desc_conf1.shape}, dtype: {desc_conf1.dtype}")
                debug_print(f"desc_conf1 range: [{desc_conf1.min():.4f}, {desc_conf1.max():.4f}]")
                debug_print(f"desc_conf1 mean: {desc_conf1.mean():.4f}")
            else:
                debug_print("desc_conf1 is None")
                
            debug_print("=== END CONFIDENCE CHECK ===\n")

            # Extract depth and intrinsics
            gt_depthmap1 = view1['depthmap'].float()
            if gt_depthmap1.ndim == 4: 
                gt_depthmap1 = gt_depthmap1.squeeze(1)

            # 深度统计
            valid_depth_mask = (gt_depthmap1 > MIN_VALID_DEPTH) & (gt_depthmap1 < MAX_VALID_DEPTH)
            valid_depth_ratio = valid_depth_mask.float().mean()

            debug_print(f"  Valid depth statistics:")
            debug_print(f"    Total pixels: {gt_depthmap1.numel()}")
            debug_print(f"    Valid pixels: {valid_depth_mask.sum().item()} ({valid_depth_ratio:.1%})")

            if valid_depth_mask.any():
                valid_depths = gt_depthmap1[valid_depth_mask]
                debug_print(f"    Valid depth range: [{valid_depths.min():.3f}, {valid_depths.max():.3f}]m")
                debug_print(f"    Valid depth mean: {valid_depths.mean():.3f}m")

            # **NEW: Step 2 - confidence weighting**
            confidence_weights = None
            if conf1 is not None and USE_CONFIDENCE_WEIGHTING:
                debug_print("\n=== CONFIDENCE WEIGHTING ===")
                
                H_depth, W_depth = gt_depthmap1.shape[-2:]
                
                # 使用desc_conf作为主要置信度（更有变化范围）
                chosen_conf = desc_conf1 if desc_conf1 is not None else conf1
                debug_print(f"Using {'desc_conf1' if desc_conf1 is not None else 'conf1'} for weighting")
                debug_print(f"Chosen confidence range: [{chosen_conf.min():.4f}, {chosen_conf.max():.4f}]")
                
                # 调整confidence到depth map尺寸
                if chosen_conf.shape[-2:] != (H_depth, W_depth):
                    conf_resized = F.interpolate(chosen_conf.unsqueeze(1), size=(H_depth, W_depth), mode='bilinear', align_corners=False).squeeze(1)
                else:
                    conf_resized = chosen_conf
                
                # 动态权重计算函数
                def compute_confidence_weights(conf_tensor, min_weight=0.1, max_weight=1.0, sharpness=2.0):
                    """计算基于confidence的权重"""
                    # 将confidence归一化到[0,1]
                    conf_min = conf_tensor.min()
                    conf_max = conf_tensor.max()
                    if conf_max > conf_min:
                        conf_normalized = (conf_tensor - conf_min) / (conf_max - conf_min)
                    else:
                        conf_normalized = torch.ones_like(conf_tensor)
                    
                    # 应用非线性变换增强对比度
                    conf_shaped = torch.pow(conf_normalized, sharpness)
                    
                    # 映射到权重范围
                    weights = min_weight + (max_weight - min_weight) * conf_shaped
                    
                    return weights, conf_normalized
                
                # 计算权重
                confidence_weights, conf_normalized = compute_confidence_weights(
                    conf_resized, min_weight=CONFIDENCE_MIN_WEIGHT, 
                    max_weight=CONFIDENCE_MAX_WEIGHT, sharpness=CONFIDENCE_SHARPNESS
                )
                
                # 统计信息
                debug_print(f"Confidence weighting statistics:")
                debug_print(f"  - Weight range: [{confidence_weights.min():.3f}, {confidence_weights.max():.3f}]")
                debug_print(f"  - Mean weight: {confidence_weights.mean():.3f}")
                debug_print(f"  - High weight ratio (>0.7): {(confidence_weights > 0.7).float().mean():.1%}")
                debug_print(f"  - Low weight ratio (<0.3): {(confidence_weights < 0.3).float().mean():.1%}")
                debug_print("=== END CONFIDENCE WEIGHTING ===\n")
        
            intrinsics1 = view1['camera_intrinsics'].float()
            intrinsics2 = view2['camera_intrinsics'].float()

            # Check depth validity
            valid_depth_ratio = (gt_depthmap1 > 0.01).float().mean()
            if valid_depth_ratio < 0.1:  # Less than 10% valid depth
                desc_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                debug_print(f"  WARNING: Less than 10% valid depth! Skipping descriptor loss.")
            else:
                # Handle descriptor shape
                if desc1_orig.ndim == 4 and desc1_orig.shape[3] < desc1_orig.shape[1] and desc1_orig.shape[3] < desc1_orig.shape[2]:
                    # B,H,W,D -> B,D,H,W
                    desc1 = desc1_orig.permute(0, 3, 1, 2).contiguous()
                    desc2 = desc2_orig.permute(0, 3, 1, 2).contiguous()
                elif desc1_orig.ndim == 4 and desc1_orig.shape[1] < desc1_orig.shape[2] and desc1_orig.shape[1] < desc1_orig.shape[3]:
                    # Already B,D,H,W
                    desc1 = desc1_orig.contiguous()
                    desc2 = desc2_orig.contiguous()
                else:
                    desc1 = desc1_orig.contiguous()
                    desc2 = desc2_orig.contiguous()
                
                B, D, H_desc1, W_desc1 = desc1.shape
                _, _, H_desc2, W_desc2 = desc2.shape

                # Calculate 3D points
                pts3d_cam_raw, valid_mask1_raw = depthmap_to_camera_coordinates_torch(gt_depthmap1, intrinsics1)

                # Align spatial dimensions if needed
                pts3d_cam_input, valid_mask1_input = pts3d_cam_raw, valid_mask1_raw
                if pts3d_cam_raw.shape[1] != H_desc1 or pts3d_cam_raw.shape[2] != W_desc1:
                    pts3d_cam_raw_perm = pts3d_cam_raw.permute(0, 3, 1, 2)
                    pts3d_cam_resized_perm = F.interpolate(pts3d_cam_raw_perm, size=(H_desc1, W_desc1), mode='bilinear', align_corners=False)
                    pts3d_cam_input = pts3d_cam_resized_perm.permute(0, 2, 3, 1)
                    valid_mask1_raw_unsqueezed = valid_mask1_raw.unsqueeze(1).float()
                    valid_mask1_resized_unsqueezed = F.interpolate(valid_mask1_raw_unsqueezed, size=(H_desc1, W_desc1), mode='nearest')
                    valid_mask1_input = valid_mask1_resized_unsqueezed.squeeze(1).bool()
                
                # **NEW: Apply confidence weighting (不改变valid mask)**
                confidence_weights_desc = None
                if USE_CONFIDENCE_WEIGHTING and confidence_weights is not None:
                    # 将confidence weights对齐到descriptor尺寸
                    if confidence_weights.shape[-2:] != (H_desc1, W_desc1):
                        conf_weights_unsqueezed = confidence_weights.unsqueeze(1)
                        conf_weights_resized = F.interpolate(conf_weights_unsqueezed, size=(H_desc1, W_desc1), mode='bilinear', align_corners=False)
                        confidence_weights_desc = conf_weights_resized.squeeze(1)
                    else:
                        confidence_weights_desc = confidence_weights
                    
                    debug_print(f"  Confidence weights aligned to descriptor size: {confidence_weights_desc.shape}")
                    debug_print(f"  Weights range: [{confidence_weights_desc.min():.3f}, {confidence_weights_desc.max():.3f}]")
                else:
                    debug_print(f"  No confidence weighting applied")
                
                # Sample anchors with appropriate stride
                sampling_stride_val = 1
                if hasattr(model, 'patch_embed') and hasattr(model.patch_embed, 'patch_size'):
                    patch_sz = model.patch_embed.patch_size[0]
                    sampling_stride_val = max(8, patch_sz // 2)
                debug_print(f"  Sampling stride: {sampling_stride_val}")

                pts_anchor, desc_anchor, valid_anchor_mask = sample_anchors_grid_torch(
                    pts3d_cam_input, desc1, valid_mask1_input, stride=sampling_stride_val)
                
                # 同时采样confidence权重
                conf_weights_anchor = None
                if USE_CONFIDENCE_WEIGHTING and confidence_weights_desc is not None:
                    # 将confidence权重reshape为与描述子相同的格式用于采样
                    conf_weights_for_sampling = confidence_weights_desc.unsqueeze(1)  # Add channel dimension
                    _, conf_weights_anchor_tmp, _ = sample_anchors_grid_torch(
                        pts3d_cam_input, conf_weights_for_sampling, valid_mask1_input, stride=sampling_stride_val)
                    conf_weights_anchor = conf_weights_anchor_tmp.squeeze(-1)  # Remove channel dimension
                    debug_print(f"  Confidence weights sampled: {conf_weights_anchor.shape}")
                    debug_print(f"  Sampled weights range: [{conf_weights_anchor.min():.3f}, {conf_weights_anchor.max():.3f}]")

                debug_print(f"Original depths in cam1: min={pts_anchor[..., 2].min():.3f}, max={pts_anchor[..., 2].max():.3f}")
                debug_print(f"Are all original depths positive? {(pts_anchor[..., 2] > 0).all()}")

                if valid_anchor_mask.sum().item() > 100:  # 确保有足够的有效点
                    # 获取预测的相对位姿
                    pose_pred_c2_from_c1 = output2['pose'].float()
                    
                    # 位姿合理性检查
                    pose_sanity_check = check_pose_sanity(pose_pred_c2_from_c1)
                    if not pose_sanity_check:
                        debug_print(f"WARNING: Pose sanity check failed, skipping descriptor loss")
                        desc_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                    else:
                        # 位姿方向验证
                        pose_pred_c2_from_c1 = verify_pose_direction(
                            output2['pose'], gt_pose_c2_c1, pts_anchor[:, :100]  # 使用前100个点测试
                        )

                        # 尺度归一化
                        with torch.no_grad():
                            # 计算GT姿态和预测姿态的平移尺度
                            gt_trans_norm = gt_pose_c2_c1[:, :3, 3].norm(dim=-1).mean()
                            pred_trans_norm = pose_pred_c2_from_c1[:, :3, 3].norm(dim=-1).mean()
                            
                            debug_print(f"\n--- Scale normalization ---")
                            debug_print(f"GT translation norm: {gt_trans_norm:.4f}")
                            debug_print(f"Pred translation norm: {pred_trans_norm:.4f}")
                            
                            if pred_trans_norm > 0.01 and gt_trans_norm > 0.01:  # 避免除零
                                scale_factor = gt_trans_norm / pred_trans_norm
                                debug_print(f"Scale factor: {scale_factor:.4f}")

                                # 使用软尺度调整
                                adjusted_scale = soft_scale_adjustment(scale_factor, debug_mode=True)
                                if abs(adjusted_scale - 1.0) > 0.01:
                                    debug_print(f"  Applying scale adjustment: {adjusted_scale:.4f}")
                                    pose_pred_c2_from_c1 = pose_pred_c2_from_c1.clone()
                                    pose_pred_c2_from_c1[:, :3, 3] *= adjusted_scale
                                    
                                    # 验证调整后的尺度
                                    new_pred_norm = pose_pred_c2_from_c1[:, :3, 3].norm(dim=-1).mean()
                                    debug_print(f"  After adjustment: pred norm = {new_pred_norm:.4f}")
                            else:
                                debug_print(f"  WARNING: Translation norm too small, skipping scale normalization")
                        
                        # 变换3D点到相机2
                        pts3d_projected_in_cam2 = geotrf_torch(pose_pred_c2_from_c1, pts_anchor)
                        
                        # 变换后深度检查
                        transformed_depths = pts3d_projected_in_cam2[..., 2]
                        negative_depth_ratio = (transformed_depths < 0).float().mean()
                        
                        if negative_depth_ratio > 0.5:  # 超过50%的点在相机后面
                            debug_print(f"WARNING: {negative_depth_ratio:.1%} points behind camera 2, trying inverse pose")
                            # 尝试使用逆位姿
                            pose_pred_c2_from_c1_inv = torch.inverse(pose_pred_c2_from_c1)
                            pts3d_projected_in_cam2_inv = geotrf_torch(pose_pred_c2_from_c1_inv, pts_anchor)
                            neg_ratio_inv = (pts3d_projected_in_cam2_inv[..., 2] < 0).float().mean()
                            
                            if neg_ratio_inv < negative_depth_ratio:
                                pose_pred_c2_from_c1 = pose_pred_c2_from_c1_inv
                                pts3d_projected_in_cam2 = pts3d_projected_in_cam2_inv
                        
                        # 投影到图像2
                        coords_uv2, valid_projection_mask = project_points_torch(
                            pts3d_projected_in_cam2, intrinsics2, (H_desc2, W_desc2)
                        )
                        
                        # 极端坐标过滤
                        extreme_threshold = max(H_desc2, W_desc2) * 5
                        extreme_u = (coords_uv2[..., 0].abs() > extreme_threshold)
                        extreme_v = (coords_uv2[..., 1].abs() > extreme_threshold)
                        extreme_mask = extreme_u | extreme_v
                        
                        # 更新有效投影掩码
                        valid_projection_mask = valid_projection_mask & ~extreme_mask

                        debug_print(f"  Sampled anchors:")
                        debug_print(f"    Points shape: {pts_anchor.shape}")
                        debug_print(f"    Descriptors shape: {desc_anchor.shape}")
                        debug_print(f"    Valid anchors: {valid_anchor_mask.sum().item()}/{valid_anchor_mask.numel()}")

                        if valid_anchor_mask.sum().item() > 0:
                            desc_norms = desc_anchor[valid_anchor_mask].norm(dim=-1)
                            debug_print(f"    Descriptor norms: mean={desc_norms.mean():.3f}, std={desc_norms.std():.3f}")

                            # 检查是否有过多极端投影
                            if extreme_mask.float().mean() > 0.5:
                                debug_print("!!! WARNING: More than 50% of projections are extreme. Skipping descriptor loss for this batch.")
                                desc_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                            else:
                                # 投影和采样描述子
                                B_pts, N_pts = valid_projection_mask.shape
                                coords_uv2_flat = coords_uv2.reshape(B_pts * N_pts, 2)
                                valid_projection_mask_flat = valid_projection_mask.reshape(B_pts * N_pts)
                                
                                # Add boundary check with margin
                                margin = 5
                                u_coords = coords_uv2_flat[:, 0]
                                v_coords = coords_uv2_flat[:, 1]
                                in_bounds = (u_coords >= margin) & (u_coords < W_desc2 - margin) & \
                                           (v_coords >= margin) & (v_coords < H_desc2 - margin)
                                
                                valid_projection_mask_flat = valid_projection_mask_flat & in_bounds
                                
                                # Check how many points are out of bounds
                                out_of_bounds_ratio = (~in_bounds).float().mean()
                                if out_of_bounds_ratio > 0.5:
                                    debug_print(f"!!! Warning: {out_of_bounds_ratio:.1%} of projected points are outside image bounds !!!")
                                    debug_print(f"In-bounds stats: {in_bounds.sum().item()}/{in_bounds.numel()}")
                                
                                # Normalize coordinates for grid_sample
                                norm_coords2_flat = normalize_grid_coords_torch(coords_uv2_flat, (H_desc2, W_desc2))
                                norm_coords2_clamped = torch.clamp(norm_coords2_flat, -1.0, 1.0)
                                
                                # Reshape back to batch format for grid_sample
                                norm_coords2_batch = norm_coords2_clamped.reshape(B_pts, N_pts, 2).unsqueeze(1)

                                # Sample positive descriptors
                                desc_positive_sampled = F.grid_sample(desc2, norm_coords2_batch, 
                                                                     mode='bilinear', 
                                                                     padding_mode='zeros', 
                                                                     align_corners=False)
                                desc_positive = desc_positive_sampled.squeeze(2).permute(0, 2, 1)

                                debug_print(f"  Grid sample results:")
                                debug_print(f"    Sampled shape: {desc_positive_sampled.shape}")
                                debug_print(f"    Non-zero ratio: {(desc_positive_sampled != 0).float().mean():.1%}")

                                # Flatten for processing
                                desc_anchor_flat = desc_anchor.reshape(B_pts * N_pts, D)
                                desc_positive_flat = desc_positive.reshape(B_pts * N_pts, D)
                                valid_anchor_mask_flat = valid_anchor_mask.reshape(B_pts * N_pts)
                                
                                # Check if descriptors are already normalized
                                with torch.no_grad():
                                    anchor_norms = desc_anchor_flat.norm(p=2, dim=-1)
                                    pre_normalized = (anchor_norms - 1.0).abs().mean() < 0.01
                                
                                # L2 normalize descriptors (if not already normalized)
                                if not pre_normalized:
                                    desc_anchor_flat = F.normalize(desc_anchor_flat, p=2, dim=-1)
                                desc_positive_flat = F.normalize(desc_positive_flat, p=2, dim=-1)

                                # Calculate descriptor loss
                                final_valid_pair_mask = valid_anchor_mask_flat & valid_projection_mask_flat
                                num_valid_pairs = final_valid_pair_mask.sum().item()

                                if num_valid_pairs > 0:
                                    desc_anchor_valid = desc_anchor_flat[final_valid_pair_mask]
                                    desc_positive_valid = desc_positive_flat[final_valid_pair_mask]

                                    # Compute dot product similarity
                                    sim = (desc_anchor_valid * desc_positive_valid).sum(dim=-1)
                                    scaled_sim = sim / DESC_LOSS_TEMPERATURE
                                    
                                    # Apply confidence weighting to loss
                                    if USE_CONFIDENCE_WEIGHTING and conf_weights_anchor is not None:
                                        # 获取对应的权重
                                        conf_weights_flat = conf_weights_anchor.reshape(B_pts * N_pts)
                                        conf_weights_valid = conf_weights_flat[final_valid_pair_mask]
                                        
                                        # 加权损失
                                        point_losses = -F.logsigmoid(scaled_sim)
                                        weighted_losses = point_losses * conf_weights_valid
                                        current_desc_loss = weighted_losses.sum() / conf_weights_valid.sum()
                                        
                                        # 统计信息
                                        debug_print(f"  Confidence weighting applied:")
                                        debug_print(f"    - Unweighted loss: {point_losses.mean():.4f}")
                                        debug_print(f"    - Weighted loss: {current_desc_loss:.4f}")
                                        debug_print(f"    - Weight sum: {conf_weights_valid.sum():.1f}")
                                        debug_print(f"    - Effective samples: {conf_weights_valid.sum():.1f}/{num_valid_pairs}")
                                    else:
                                        current_desc_loss = -F.logsigmoid(scaled_sim).mean() 

                                    if epoch % 10 == 0 and data_iter_step < 5:  # 每10个epoch的前5个batch打印
                                        debug_print(f"\n--- LogSigmoid Loss Debug ---")
                                        debug_print(f"Similarity range: [{sim.min():.3f}, {sim.max():.3f}]")
                                        debug_print(f"Linear loss would be: {(1.0 - sim).mean():.4f}")
                                        debug_print(f"LogSigmoid loss is: {current_desc_loss:.4f}")
                                        debug_print(f"% high similarity (>0.8): {(sim > 0.8).float().mean():.1%}")
                                    
                                    if torch.isfinite(current_desc_loss):
                                        desc_loss = current_desc_loss

                                    debug_print(f"  Similarity statistics:")
                                    debug_print(f"    Valid pairs: {num_valid_pairs}")
                                    debug_print(f"    Similarity range: [{sim.min():.3f}, {sim.max():.3f}]")
                                    debug_print(f"    Mean similarity: {sim.mean():.3f}")
                                    debug_print(f"    Descriptor loss: {current_desc_loss:.4f}")

        # ===== FAR-inspired Auxiliary Losses =====
        pose_consistency_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        scale_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        
        # Pose Consistency Loss (T_reg vs T_solver)
        if output1 is not None and output2 is not None and hasattr(model, 'fusion_transformer'):
            try:
                # Get descriptors and generate correspondence weights
                if 'desc' in output1 and 'desc' in output2:
                    desc1 = output1['desc']
                    desc2 = output2['desc']
                    
                    B, D, H, W = desc1.shape
                    desc1_flat = desc1.flatten(2).transpose(1, 2)  # [B, H*W, D]
                    desc2_flat = desc2.flatten(2).transpose(1, 2)  # [B, H*W, D]
                    
                    # Subsample for efficiency
                    stride = 8
                    desc1_sub = desc1_flat[:, ::stride, :]
                    desc2_sub = desc2_flat[:, ::stride, :]
                    
                    # Generate fusion weights (supporting B>1)
                    alpha_list = []
                    w_i_list = []
                    for b in range(B):
                        alpha_b, w_i_b = model.fusion_transformer(desc1_sub[b:b+1], desc2_sub[b:b+1])
                        alpha_list.append(alpha_b)
                        w_i_list.append(w_i_b)
                    alpha = torch.cat(alpha_list, dim=0)  # [B, 1]
                    w_i = torch.cat(w_i_list, dim=0)     # [B, N_sub]
                    
                    # Store alpha and w_i in outputs for potential reuse
                    output1['alpha'] = alpha
                    output1['correspondence_weights'] = w_i
                    output2['alpha'] = alpha
                    output2['correspondence_weights'] = w_i
                    
                    # Run enhanced RANSAC if we have valid correspondences
                    if num_valid_pairs > 50:  # Only if we have enough correspondences
                        T_reg = output1['pose']  # [B, 4, 4]
                        
                        # Use sampled points for RANSAC (supporting B>1)
                        try:
                            # Check if we have the required variables from descriptor loss computation
                            if 'pts_anchor' in locals() and 'coords_uv2' in locals():
                                # Limit points for efficiency
                                max_pts = min(100, pts_anchor.shape[1])
                                pts_anchor_limited = pts_anchor[:, :max_pts]  # [B, max_pts, 3]
                                coords_uv2_limited = coords_uv2[:, :max_pts]  # [B, max_pts, 2]
                                w_i_limited = w_i[:, :min(max_pts, w_i.shape[1])]  # [B, max_pts]
                                
                                # Expand w_i if needed
                                if w_i_limited.shape[1] < max_pts:
                                    # Pad with mean weight
                                    pad_size = max_pts - w_i_limited.shape[1]
                                    pad_weight = w_i_limited.mean(dim=1, keepdim=True).expand(-1, pad_size)
                                    w_i_limited = torch.cat([w_i_limited, pad_weight], dim=1)
                                
                                T_solver, inliers = enhanced_ransac(
                                    pts_anchor_limited,  # [B, N, 3]
                                    coords_uv2_limited,  # [B, N, 2]
                                    w_i_limited,         # [B, N]
                                    T_reg,               # [B, 4, 4]
                                    intrinsics1,         # [B, 3, 3]
                                    num_iterations=50,
                                    threshold=2.0
                                )
                                
                                # Compute pose consistency loss
                                pose_consistency_loss = F.mse_loss(T_solver, T_reg) * 0.1
                                
                                debug_print(f"  Pose consistency loss: {pose_consistency_loss:.4f}")
                                debug_print(f"  RANSAC inliers (avg): {inliers.float().mean().item():.2f}")
                                debug_print(f"  Alpha values: mean={alpha.mean().item():.3f}, std={alpha.std().item():.3f}")
                                
                            else:
                                debug_print(f"  RANSAC skipped: pts_anchor/coords_uv2 not available")
                            
                        except Exception as e:
                            debug_print(f"  RANSAC failed: {e}")
                            
            except Exception as e:
                debug_print(f"  Auxiliary loss computation failed: {e}")
        
        # Scale Loss (if scale prediction is available)
        if output1 is not None and 'scale' in output1:
            try:
                predicted_scale = output1['scale']  # [B, 1]
                # Compute ground truth scale
                gt_trans_norm = gt_pose_c2_c1[:, :3, 3].norm(dim=-1, keepdim=True)  # [B, 1]
                pred_trans_norm = output1['pose'][:, :3, 3].norm(dim=-1, keepdim=True)  # [B, 1]
                
                # Avoid division by zero with proper masking
                valid_pred_mask = pred_trans_norm > 0.01
                valid_gt_mask = gt_trans_norm > 0.01
                valid_mask = valid_pred_mask & valid_gt_mask
                
                if valid_mask.sum() > 0:
                    # Compute scale only for valid samples
                    gt_scale = gt_trans_norm / pred_trans_norm.clamp(min=0.01)
                    
                    # Apply mask to compute loss only on valid samples
                    if valid_mask.all():
                        scale_loss = F.mse_loss(predicted_scale, gt_scale) * 0.05
                    else:
                        scale_loss = F.mse_loss(
                            predicted_scale[valid_mask], 
                            gt_scale[valid_mask]
                        ) * 0.05
                    
                    debug_print(f"  Scale loss: {scale_loss:.4f}")
                    debug_print(f"  Predicted scale: {predicted_scale.mean():.3f}")
                    debug_print(f"  Ground truth scale: {gt_scale.mean():.3f}")
                    debug_print(f"  Valid samples: {valid_mask.sum().item()}/{B}")
                else:
                    debug_print(f"  Scale loss: No valid samples for scale computation")
            except Exception as e:
                debug_print(f"  Scale loss computation failed: {e}")

        # Calculate FAR Loss
        far_loss, far_details = compute_far_loss(output1, output2, device)
        
        # Combine losses with weight scheduling
        weight_desc = 0.1  # Start with small weight
        weight_cycle = 0  # Disable for now
        weight_consistency = 0.05  # Weight for pose consistency
        weight_scale = 0.02  # Weight for scale loss
        weight_far = 0.02  # Weight for FAR loss

        # Normalize weights to ensure they sum to reasonable values
        total_aux_weight = weight_desc + weight_cycle + weight_consistency + weight_scale + weight_far
        weight_pose = max(0.1, 1.0 - total_aux_weight)  # Ensure pose weight is at least 0.1
        
        total_loss = weight_pose * pose_loss + \
                     weight_desc * desc_loss + \
                     weight_cycle * cycle_loss + \
                     weight_consistency * pose_consistency_loss + \
                     weight_scale * scale_loss + \
                     weight_far * far_loss

        # Prepare loss details
        loss_details = {}
        if isinstance(pose_loss_details, dict): 
            loss_details.update(pose_loss_details)
        loss_details['desc_loss'] = desc_loss.item()
        loss_details['cycle_loss'] = cycle_loss.item()
        loss_details['pose_consistency_loss'] = pose_consistency_loss.item()
        loss_details['scale_loss'] = scale_loss.item()
        loss_details['far_loss'] = far_loss.item()
        # Add FAR detailed metrics
        loss_details.update(far_details)
        loss_details['num_valid_pairs'] = float(num_valid_pairs)
        if 'pose_loss' not in loss_details and isinstance(pose_loss, torch.Tensor):
            loss_details['pose_loss'] = pose_loss.item()
        loss_details['total_loss'] = total_loss.item()

    # Result dictionary
    result = dict(view1=view1, view2=view2, pose1=output1, pose2=output2, 
                  loss=total_loss, loss_details=loss_details)

    if ret == 'loss':
        return total_loss, loss_details
    elif ret and ret in result:
        return result.get(ret)
    else:
        return result