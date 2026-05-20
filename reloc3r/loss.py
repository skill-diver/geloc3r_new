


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

# Descriptor loss 形式开关。
#   "sigmoid": -logsigmoid(sim) on positives only  (旧默认; 结构上 collapse-prone, M3 会逐步爬高)
#   "infonce": cross-entropy(anchor @ positive.T / τ, identity)  (in-batch negatives, MASt3R/CLIP 标准)
#   "eq8":     -Σ w_i · sim(d_src, d_proj_via_P_reg)  (Method B; needs fusion_module)
DESC_LOSS_FORM = os.environ.get("RELOC3R_DESC_LOSS", "sigmoid").lower()
# InfoNCE 温度 (仅在 DESC_LOSS_FORM='infonce' 时生效). 0.1 是 CLIP/MASt3R 数量级.
DESC_INFONCE_TAU = float(os.environ.get("RELOC3R_DESC_INFONCE_TAU", "0.1"))
# InfoNCE N×N logits 上限. valid anchor 数常常 >50k -> 矩阵 OOM. 子采样到这个上限避免炸显存.
# 4096 -> 64 MB logits, 训练显存可控. 8192 -> 256 MB.
DESC_INFONCE_MAX_ANCHORS = int(os.environ.get("RELOC3R_DESC_INFONCE_MAX", "4096"))

# FusionTransformer w_i 用法.
#   "off":              不调用 fusion. RANSAC 用 uniform weights. (current 3-loss default)
#   "weight_ransac":    w_i 用作 weighted RANSAC sampling. w_i 自己梯度来自 Eq.8 (Method B).
#   "weight_ransac_bce": 同上, 外加 NLL(w_i, inliers) 监督 w_i (Method C).
FUSION_MODE = os.environ.get("RELOC3R_FUSION_MODE", "off").lower()
# Method C 的 NLL 损失权重 (additive to total_loss).
FUSION_NLL_WEIGHT = float(os.environ.get("RELOC3R_FUSION_NLL_WEIGHT", "0.05"))

# 诊断: 每 N 个 batch 算一次 per-loss 真实梯度 norm (对 pose_head + decoder 上的代表参数).
# 0 = 关闭. 用 RELOC3R_GRAD_LOG_EVERY=50 之类启用.
GRAD_LOG_EVERY = int(os.environ.get("RELOC3R_GRAD_LOG_EVERY", "0"))
_grad_log_step = 0

# ===== CONFIDENCE WEIGHTING CONFIG =====
USE_CONFIDENCE_WEIGHTING = True   # 主开关：是否使用confidence-based weighting
CONFIDENCE_MIN_WEIGHT = 0.1      # 最小权重值
CONFIDENCE_MAX_WEIGHT = 1.0      # 最大权重值
CONFIDENCE_SHARPNESS = 2.0       # 权重分布的锐度

# 全局调试开关 - 设为False完全禁用调试输出
DEBUG_MODE = False  # confidence sampling已验证，关闭调试输出
# 训练时RANSAC一致性分支开关（1:开启, 0:关闭）
TRAIN_RANSAC_CONSISTENCY = os.environ.get("RELOC3R_TRAIN_RANSAC", "1") == "1"
# descriptor-loss 隔离测试开关：1 -> total_loss 只含 pose + desc
# (consistency / far / scale / cycle 权重全部置 0)。见 scripts/train_desc_test.sh
DESC_ONLY_MODE = os.environ.get("RELOC3R_DESC_ONLY", "0") == "1"
# GeLoc3r 3-loss 模式开关 (pose + desc + consistency, 其它 scale/far/cycle = 0).
# 与 DESC_ONLY_MODE 互斥 (DESC_ONLY 优先级更高). 见 scripts/train_3loss.sh
PDC_MODE = os.environ.get("RELOC3R_PDC", "0") == "1"  # pose_desc_consistency

# 描述子区分度监控: 0 = off, N>0 = 每 N 个 loss 调用测一次 M2/M3 gap, 写进 loss_details.
# M2 = GT 真对应点 cosine sim (positive), M3 = 跨图随机非对应 (negative). 正常 ≈ +0.7.
# 若 gap 滑到 0.1 以下 = 描述子坍缩, 应当报警。
DESC_MONITOR_EVERY = int(os.environ.get("RELOC3R_DESC_MONITOR_EVERY", "0"))
_desc_monitor_step = 0

#os.environ.get('RELOC3R_DEBUG', '0') == '1'

def debug_print(msg, force=False):
    """条件调试输出 - 只在DEBUG_MODE时输出"""
    if DEBUG_MODE or force:
        print(msg)


# --- Diagnostic: surface whether/why the FAR RANSAC-consistency block runs ---
import traceback as _traceback
_RANSAC_DIAG = {"budget": 80}


def _ransac_diag(msg):
    """Budget-limited diagnostic print for the FAR/RANSAC consistency block."""
    if _RANSAC_DIAG["budget"] > 0:
        _RANSAC_DIAG["budget"] -= 1
        print(f"[RANSAC-DIAG] {msg}", flush=True)


def _normalize_dataset_names(dataset_field):
    """Return dataset names as a list of lowercase strings."""
    if dataset_field is None:
        return []
    if isinstance(dataset_field, str):
        return [dataset_field.lower()]
    if isinstance(dataset_field, (list, tuple)):
        return [str(name).lower() for name in dataset_field]
    return []


def _is_realestate_batch(view_batch_dict):
    dataset_names = _normalize_dataset_names(view_batch_dict.get('dataset', None))
    if not dataset_names:
        return False
    return all('realestate' in name for name in dataset_names)


@torch.no_grad()
def _compute_desc_gap(view1, view2, output1, output2, n_samples=400):
    """描述子区分度: 一次 forward 内随机采样 n_samples 个点, 算 M2 vs M3。
    返回 (m2_mean, m3_mean, n_valid). 不会反向传播。
    与 /tmp/m2m3_after_asymmetric.py 等价但只用 1 batch、采点更少, 适合训练循环里频繁调用。
    """
    if 'desc' not in output1 or 'desc' not in output2:
        return None
    desc1 = output1['desc'].detach().float()
    desc2 = output2['desc'].detach().float()
    # 统一到 B,D,H,W
    if desc1.ndim == 4 and desc1.shape[3] < desc1.shape[1]:
        desc1 = desc1.permute(0, 3, 1, 2).contiguous()
        desc2 = desc2.permute(0, 3, 1, 2).contiguous()
    B, D, Hd, Wd = desc1.shape
    depth1 = view1['depthmap'].float()
    if depth1.ndim == 4: depth1 = depth1.squeeze(1)
    K1 = view1['camera_intrinsics'].float(); K2 = view2['camera_intrinsics'].float()
    pose1 = view1['camera_pose'].float(); pose2 = view2['camera_pose'].float()
    gt_c2_c1 = torch.inverse(pose2) @ pose1
    pts1, vmask = depthmap_to_camera_coordinates_torch(depth1, K1)
    Hi, Wi = depth1.shape[-2:]
    if (Hi, Wi) != (Hd, Wd):
        pts1 = F.interpolate(pts1.permute(0,3,1,2), size=(Hd,Wd),
                             mode='bilinear', align_corners=False).permute(0,2,3,1)
        vmask = F.interpolate(vmask.unsqueeze(1).float(), size=(Hd,Wd),
                              mode='nearest').squeeze(1).bool()
        K2s = K2.clone(); K2s[:,0,:] *= Wd/Wi; K2s[:,1,:] *= Hd/Hi
    else:
        K2s = K2
    d1n = F.normalize(desc1, dim=1); d2n = F.normalize(desc2, dim=1)
    m2_list, m3_list = [], []
    dev = desc1.device
    for b in range(B):
        flat1 = d1n[b].reshape(D, -1).t()
        flat2 = d2n[b].reshape(D, -1).t()
        # M3 negative
        i = torch.randint(0, flat1.shape[0], (n_samples,), device=dev)
        j = torch.randint(0, flat2.shape[0], (n_samples,), device=dev)
        m3_list.append((flat1[i] * flat2[j]).sum(-1))
        # M2 positive
        vi = vmask[b].reshape(-1).nonzero(as_tuple=False).flatten()
        if vi.numel() < 50:
            continue
        sel = vi[torch.randint(0, vi.numel(), (n_samples,), device=dev)]
        pc1 = pts1[b].reshape(-1, 3)[sel].unsqueeze(0)
        pc2 = geotrf_torch(gt_c2_c1[b:b+1], pc1)
        uv2, vproj = project_points_torch(pc2, K2s[b:b+1], (Hd, Wd))
        nuv = normalize_grid_coords_torch(uv2, (Hd, Wd)).clamp(-1, 1).unsqueeze(1)
        dt = F.grid_sample(d2n[b:b+1], nuv, mode='bilinear', align_corners=False)
        dt = F.normalize(dt.squeeze(2).squeeze(0).t(), dim=-1)
        inb = (uv2[...,0]>=0)&(uv2[...,0]<Wd)&(uv2[...,1]>=0)&(uv2[...,1]<Hd)
        good = (vproj & inb).reshape(-1)
        m2_list.append((flat1[sel] * dt).sum(-1)[good])
    if not m2_list or not m3_list:
        return None
    m2 = torch.cat(m2_list); m3 = torch.cat(m3_list)
    return float(m2.mean()), float(m3.mean()), int(m2.numel())


# ===== GPU RANSAC PnP (DLT-based, fully batched) =====
# 替代 cv2.solvePnP + np.random.choice 那套 (每次 GPU→CPU→numpy→solve→back, 慢).
# 全程在 GPU 上做, 利用 torch.linalg.svd 的 batched 加速.
@torch.no_grad()
def _batched_gpu_pnp_dlt(pts_3d, pts_2d_norm):
    """Batched DLT PnP.
    pts_3d:       (B, N, 3)  3D points in source camera frame
    pts_2d_norm:  (B, N, 2)  normalized 2D points (already premultiplied by K_inv)
    Returns:      T (B, 4, 4)  rigid transform (X_target = T[:3,:3] @ X_source + T[:3,3])
    """
    B, N, _ = pts_3d.shape
    device = pts_3d.device
    X, Y, Z = pts_3d[..., 0:1], pts_3d[..., 1:2], pts_3d[..., 2:3]
    u, v = pts_2d_norm[..., 0:1], pts_2d_norm[..., 1:2]
    o, z = torch.ones_like(X), torch.zeros_like(X)
    # Each correspondence -> 2 linear equations in [R|t] (12 unknowns).
    row1 = torch.cat([X, Y, Z, o, z, z, z, z, -u * X, -u * Y, -u * Z, -u], dim=-1)
    row2 = torch.cat([z, z, z, z, X, Y, Z, o, -v * X, -v * Y, -v * Z, -v], dim=-1)
    A = torch.cat([row1, row2], dim=1)  # (B, 2N, 12)
    # Solve A @ p = 0 via SVD; smallest right singular vector.
    _, Sa, Vh = torch.linalg.svd(A, full_matrices=False)  # Vh: (B, 12, 12)
    p = Vh[:, -1]                       # (B, 12)
    M = p.reshape(B, 3, 4)
    R_raw = M[:, :, :3]                 # (B, 3, 3) (proportional to true R)
    t_raw = M[:, :, 3]                  # (B, 3)
    # Closest rotation by polar decomposition; enforce det = +1 (avoid reflections).
    Ur, Sr, VhR = torch.linalg.svd(R_raw)
    R_orth = Ur @ VhR
    det_R = torch.det(R_orth)                                            # (B,)
    flip = torch.where(det_R >= 0,
                       torch.ones_like(det_R),
                       -torch.ones_like(det_R))                          # (B,)
    Ur_corr = Ur.clone()
    Ur_corr[:, :, -1] = Ur_corr[:, :, -1] * flip.unsqueeze(-1)
    R_final = Ur_corr @ VhR                                              # det = +1
    # Scale t by ||R_raw||_F / sqrt(3); R was raw scaled, t was scaled by same factor.
    scale = (Sr.pow(2).sum(dim=-1) / 3.0).sqrt().clamp(min=1e-6)         # (B,)
    t_final = t_raw / scale.unsqueeze(-1)
    T = torch.eye(4, device=device, dtype=pts_3d.dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, :3, :3] = R_final
    T[:, :3, 3] = t_final
    return T


@torch.no_grad()
def gpu_ransac_pnp(pts_3d, pts_2d, T_reg_fallback, K,
                   num_iterations=50, threshold=2.0, min_inliers=6,
                   sample_weights=None):
    """GPU-only RANSAC PnP. Drop-in replacement for cv2-based enhanced_ransac (single-batch).

    pts_3d:           (N, 3)
    pts_2d:           (N, 2)   pixel coords in target image
    T_reg_fallback:   (4, 4)   returned when RANSAC gives < min_inliers
    K:                (3, 3)   target camera intrinsics
    sample_weights:   (N,) or None.
                       If None, uniform random subset sampling.
                       If given (>=0 each), used as multinomial probs (no replacement within a subset).
                       This is the hook Methods B/C use to feed FusionTransformer's w_i.

    Returns: T_best (4, 4), inlier_mask (N,) bool.
    """
    N = pts_3d.shape[0]
    device = pts_3d.device
    if N < 6:
        return T_reg_fallback, torch.ones(N, dtype=torch.bool, device=device)

    # Normalize 2D points by K^-1 (DLT works in normalized camera coords).
    K_inv = torch.inverse(K)
    pts_2d_h = torch.cat([pts_2d, torch.ones(N, 1, device=device)], dim=-1)
    pts_2d_norm = (K_inv @ pts_2d_h.T).T[:, :2]

    # Sample num_iterations subsets of 6 points each. Two modes:
    #   - uniform:  argsort(rand)   — every pt equally likely
    #   - weighted: argsort(rand / w)— low-w pts get rare ranks; equivalent to multinomial sampling
    if sample_weights is None:
        rand = torch.rand((num_iterations, N), device=device)
        sample_idx = rand.argsort(dim=1)[:, :6]                          # (N_iter, 6)
    else:
        w = sample_weights.clamp(min=1e-8).to(device)                    # (N,)
        # Efraimidis–Spirakis: take top-k of rand**(1/w) is equivalent to weighted sampling w/o replacement.
        # Use the log trick for numerical stability.
        rand = torch.rand((num_iterations, N), device=device)
        key = torch.log(rand.clamp(min=1e-12)) / w.unsqueeze(0)          # higher key -> sample first
        sample_idx = key.argsort(dim=1, descending=True)[:, :6]          # (N_iter, 6)
    sample_3d = pts_3d[sample_idx]                                        # (N_iter, 6, 3)
    sample_2d_norm = pts_2d_norm[sample_idx]                              # (N_iter, 6, 2)

    try:
        T_candidates = _batched_gpu_pnp_dlt(sample_3d, sample_2d_norm)    # (N_iter, 4, 4)
    except Exception:
        return T_reg_fallback, torch.ones(N, dtype=torch.bool, device=device)

    # Evaluate every candidate on all N points.
    pts_3d_h = torch.cat([pts_3d, torch.ones(N, 1, device=device)], dim=-1)  # (N, 4)
    proj_cam = T_candidates[:, :3, :] @ pts_3d_h.T                        # (N_iter, 3, N)
    z_cam = proj_cam[:, 2]                                                # (N_iter, N)
    in_front = z_cam > 0.05
    proj_pix = K @ proj_cam                                               # (N_iter, 3, N)
    proj_pix_2d = proj_pix[:, :2] / proj_pix[:, 2:3].clamp(min=1e-6)      # (N_iter, 2, N)
    err = (proj_pix_2d - pts_2d.T.unsqueeze(0)).norm(dim=1)               # (N_iter, N)
    inlier_per_iter = (err < threshold) & in_front                        # (N_iter, N) bool
    inlier_counts = inlier_per_iter.sum(dim=1)                            # (N_iter,)

    best_iter = inlier_counts.argmax()
    if inlier_counts[best_iter].item() < min_inliers:
        return T_reg_fallback, torch.ones(N, dtype=torch.bool, device=device)
    return T_candidates[best_iter], inlier_per_iter[best_iter]


# Env switch: 1 = use gpu_ransac_pnp (fast, default), 0 = enhanced_ransac (cv2 CPU fallback)
USE_GPU_RANSAC = os.environ.get("RELOC3R_USE_GPU_RANSAC", "1") == "1"


@torch.no_grad()
def _descriptor_mutual_nn_match(desc1, desc2, valid_mask1, max_anchors=400):
    """描述子 mutual NN 匹配 (Approach 2 的对应生成).

    desc1, desc2: (B, D, H, W) L2 normalized
    valid_mask1:  (B, H, W) bool — view1 哪些 pixel 有 GT depth
    max_anchors:  每张图最多采多少个 anchor (控制 PnP 输入规模)

    Return: per-batch list of (uv1, uv2) integer pixel tensors. None 表示有效对应 < 8.
    """
    B, D, H, W = desc1.shape
    out = []
    for b in range(B):
        vi = valid_mask1[b].reshape(-1).nonzero(as_tuple=False).flatten()
        if vi.numel() < 16:
            out.append((None, None)); continue
        if vi.numel() > max_anchors:
            sel = vi[torch.randperm(vi.numel(), device=desc1.device)[:max_anchors]]
        else:
            sel = vi
        d1 = desc1[b].reshape(D, -1).t()             # (HW, D)
        d2 = desc2[b].reshape(D, -1).t()             # (HW, D)
        d1_sub = d1[sel]                              # (M, D)
        # 1→2 nearest neighbor
        sim_1to2 = d1_sub @ d2.t()                    # (M, HW)
        nn_1to2 = sim_1to2.argmax(dim=1)              # (M,)
        # mutual check: 2→1 nearest neighbor 应该回到 sel
        sim_2to1 = d2[nn_1to2] @ d1.t()               # (M, HW)
        nn_2to1 = sim_2to1.argmax(dim=1)              # (M,)
        mutual = (nn_2to1 == sel)
        if mutual.sum() < 8:
            out.append((None, None)); continue
        # convert flat idx -> (u, v) integer pixel coords
        uv1 = torch.stack([sel % W, sel // W], dim=-1).float()[mutual]      # (M', 2)
        uv2 = torch.stack([nn_1to2 % W, nn_1to2 // W], dim=-1).float()[mutual]
        out.append((uv1, uv2))
    return out


def _rotation_geodesic_error(R_a, R_b):
    """SO(3) geodesic 距离, 返回 radians. R_a/R_b: (3, 3). 输出 scalar."""
    cos_ang = (((R_a.t() @ R_b).diagonal().sum() - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_ang)


def _translation_direction_error(t_a, t_b):
    """平移方向夹角, 返回 radians. t_a/t_b: (3,). 输出 scalar."""
    eps = 1e-8
    cos_t = (t_a * t_b).sum() / ((t_a.norm() + eps) * (t_b.norm() + eps))
    return torch.acos(cos_t.clamp(-1.0 + 1e-6, 1.0 - 1e-6))


def compute_geo_consistency_loss(view1, view2, output1, output2,
                                 fusion_module=None,
                                 compute_fusion_nll=False,
                                 ransac_iters=50, ransac_threshold=2.0,
                                 max_anchors=400):
    """Approach 2 — GeLoc3r consistency loss via descriptor matching + RANSAC PnP.

    Pipeline:
      1) MNN match desc1 ↔ desc2  → (uv1, uv2) (描述子决定, 与 P_reg 独立)
      2) GT depth + K1 反投得 3D 锚点 X1 (depth 是 GT geometry, 不是 GT pose)
      3) (可选) FusionTransformer(d_src, d_target) → w_i per correspondence
         若提供 -> weighted RANSAC + 可选 inlier NLL 监督 (Method C 的核心)
      4) RANSAC PnP(X1, uv2)      → T_solver (no_grad)
      5) loss_angular = AngularError(R_reg, R_solver) + AngularError(t_reg, t_solver)  (Eq.7)
      6) (可选) loss_fusion_nll = -log(w_i)[inliers].mean()   (Method C 的 w_i 监督)

    P_solver 完全由网络自己的 descriptor 决定, 与 P_reg 路径独立. consistency 只更新
    P_reg-side. fusion_module 的梯度来自 fusion_nll (Method C) 或 Eq.8 (Method B, 在另一个函数里).
    """
    if 'desc' not in output1 or 'desc' not in output2 or 'depthmap' not in view1:
        return None, None  # 不可用
    desc1, desc2 = output1['desc'].detach().float(), output2['desc'].detach().float()
    if desc1.ndim == 4 and desc1.shape[3] < desc1.shape[1]:
        desc1 = desc1.permute(0, 3, 1, 2).contiguous()
        desc2 = desc2.permute(0, 3, 1, 2).contiguous()
    desc1 = F.normalize(desc1, dim=1)
    desc2 = F.normalize(desc2, dim=1)
    B, D, Hd, Wd = desc1.shape

    depth1 = view1['depthmap'].float()
    if depth1.ndim == 4: depth1 = depth1.squeeze(1)
    K1 = view1['camera_intrinsics'].float()
    K2 = view2['camera_intrinsics'].float()
    Hi, Wi = depth1.shape[-2:]
    if (Hi, Wi) != (Hd, Wd):
        depth1_d = F.interpolate(depth1.unsqueeze(1), size=(Hd, Wd), mode='nearest').squeeze(1)
        K1d = K1.clone(); K1d[:, 0, :] *= Wd / Wi; K1d[:, 1, :] *= Hd / Hi
        K2d = K2.clone(); K2d[:, 0, :] *= Wd / Wi; K2d[:, 1, :] *= Hd / Hi
    else:
        depth1_d, K1d, K2d = depth1, K1, K2
    valid_d = (depth1_d > MIN_VALID_DEPTH) & (depth1_d < MAX_VALID_DEPTH)

    matches = _descriptor_mutual_nn_match(desc1, desc2, valid_d, max_anchors=max_anchors)
    T_reg = output2['pose']  # (B, 4, 4) = T_C2_from_C1 (cam1 → cam2)

    rot_losses, trans_losses, sample_inliers = [], [], []
    fusion_nll_losses, w_i_max_list, w_i_entropy_list = [], [], []
    device = desc1.device
    for b in range(B):
        uv1, uv2 = matches[b]
        if uv1 is None or uv1.shape[0] < 8: continue
        u, v = uv1[:, 0].long().clamp(0, Wd - 1), uv1[:, 1].long().clamp(0, Hd - 1)
        z = depth1_d[b, v, u]
        ok = (z > MIN_VALID_DEPTH) & (z < MAX_VALID_DEPTH)
        if ok.sum() < 8: continue
        u, v, z = u[ok], v[ok], z[ok]
        uv2_b = uv2[ok]
        fx, fy = K1d[b, 0, 0], K1d[b, 1, 1]
        cx, cy = K1d[b, 0, 2], K1d[b, 1, 2]
        X = (u.float() - cx) / fx * z
        Y = (v.float() - cy) / fy * z
        pts_3d = torch.stack([X, Y, z], dim=-1)  # (M, 3) in cam1 frame

        # FusionTransformer on REAL correspondences (Method B/C 路径)
        # desc1/desc2 已经 detached + normalized; w_i 走 fusion_module 自己的参数梯度
        w_i = None
        if fusion_module is not None:
            u2 = uv2_b[:, 0].long().clamp(0, Wd - 1)
            v2 = uv2_b[:, 1].long().clamp(0, Hd - 1)
            d_src = desc1[b, :, v, u].t()         # (M, D)  detached, normalized
            d_tgt = desc2[b, :, v2, u2].t()       # (M, D)
            _, w_i = fusion_module(d_src.unsqueeze(0), d_tgt.unsqueeze(0))  # (1,1), (1,M)
            w_i = w_i.squeeze(0)                  # (M,)  softmax 分布, 求和 = 1

        # RANSAC PnP — P_solver 作为 fixed target, RANSAC 不可导
        # 若有 w_i, 用作 weighted sampling
        with torch.no_grad():
            try:
                if USE_GPU_RANSAC:
                    T_solver, inliers = gpu_ransac_pnp(
                        pts_3d, uv2_b, T_reg[b].detach(), K2d[b],
                        num_iterations=ransac_iters, threshold=ransac_threshold,
                        sample_weights=(w_i.detach() if w_i is not None else None))
                else:
                    weights_legacy = (w_i.detach() if w_i is not None
                                      else torch.ones(uv2_b.shape[0], device=device))
                    T_solver, inliers = enhanced_ransac(
                        pts_3d, uv2_b, weights_legacy,
                        T_reg[b].detach(), K2d[b],
                        num_iterations=ransac_iters, threshold=ransac_threshold)
                if inliers.sum().item() < 6:
                    continue
                T_solver = T_solver.detach()
            except Exception:
                continue
        # Eq.7: AngularError on R + translation direction
        R_reg, t_reg = T_reg[b, :3, :3], T_reg[b, :3, 3]
        R_sol, t_sol = T_solver[:3, :3], T_solver[:3, 3]
        rot_losses.append(_rotation_geodesic_error(R_reg, R_sol))
        trans_losses.append(_translation_direction_error(t_reg, t_sol))
        sample_inliers.append(inliers.float().mean().item())

        # Method C: NLL supervision on w_i — 让 w_i 在 RANSAC 选出的 inliers 上给高概率.
        # softmax 分布的 NLL 等价于 cross-entropy(w_i, uniform over inliers).
        # 梯度只流到 fusion_module 参数 (inliers 是 detach 的 target).
        if compute_fusion_nll and w_i is not None and inliers.sum() > 0:
            inlier_mask_float = inliers.float().detach()
            nll = -(w_i.clamp(min=1e-8).log() * inlier_mask_float).sum() / inlier_mask_float.sum().clamp(min=1.0)
            fusion_nll_losses.append(nll)
            with torch.no_grad():
                w_i_max_list.append(w_i.max().item())
                w_i_entropy_list.append(-(w_i.clamp(min=1e-8).log() * w_i).sum().item())

    if not rot_losses:
        return None, None
    rot_mean = torch.stack(rot_losses).mean()
    trans_mean = torch.stack(trans_losses).mean()
    details = {
        'consistency_rot_rad': rot_mean.item(),
        'consistency_trans_rad': trans_mean.item(),
        'consistency_rot_deg': rot_mean.item() * 180.0 / math.pi,
        'consistency_trans_deg': trans_mean.item() * 180.0 / math.pi,
        'consistency_n_samples': len(rot_losses),
        'consistency_inlier_ratio_mean': float(np.mean(sample_inliers)),
    }
    losses = {'angular': rot_mean + trans_mean}
    if fusion_nll_losses:
        losses['fusion_nll'] = torch.stack(fusion_nll_losses).mean()
        details['fusion_nll'] = losses['fusion_nll'].item()
        details['fusion_w_i_max_mean'] = float(np.mean(w_i_max_list))
        details['fusion_w_i_entropy_mean'] = float(np.mean(w_i_entropy_list))
    return losses, details


def compute_eq8_desc_loss(view1, view2, output1, output2, fusion_module,
                          max_anchors=400):
    """Method B — GeLoc3r Eq.8 descriptor loss.

      ℒ_desc(Eq.8) = -Σ_i w_i · sim(d_i^src, d_i^proj)
        d_i^src  = Descriptor(view1, uv_anchor_i)
        d_i^proj = Descriptor(view2, Π(K2 · P_reg · unproject(uv_anchor_i, depth1, K1)))
                   ↑ note projection uses **predicted** pose P_reg
        w_i      = FusionTransformer(d_src, d_proj)  (softmax over correspondences)

    Gradient flow:
      - P_reg has grad → updates pose_head + decoder via the projection Π(...)
      - fusion_module has grad through w_i
      - desc1/desc2 are detached (heads frozen)

    Note vs Approach 2 consistency:
      - consistency uses descriptor MNN to pick uv2 (independent of P_reg)
      - Eq.8 uses P_reg to pick uv2 (DEPENDENT on P_reg → desc loss pulls P_reg)
    """
    if 'desc' not in output1 or 'desc' not in output2 or 'depthmap' not in view1:
        return None, None
    desc1, desc2 = output1['desc'].detach().float(), output2['desc'].detach().float()
    if desc1.ndim == 4 and desc1.shape[3] < desc1.shape[1]:
        desc1 = desc1.permute(0, 3, 1, 2).contiguous()
        desc2 = desc2.permute(0, 3, 1, 2).contiguous()
    desc1 = F.normalize(desc1, dim=1)
    desc2 = F.normalize(desc2, dim=1)
    B, D, Hd, Wd = desc1.shape

    depth1 = view1['depthmap'].float()
    if depth1.ndim == 4: depth1 = depth1.squeeze(1)
    K1 = view1['camera_intrinsics'].float()
    K2 = view2['camera_intrinsics'].float()
    Hi, Wi = depth1.shape[-2:]
    if (Hi, Wi) != (Hd, Wd):
        depth1_d = F.interpolate(depth1.unsqueeze(1), size=(Hd, Wd), mode='nearest').squeeze(1)
        K1d = K1.clone(); K1d[:, 0, :] *= Wd / Wi; K1d[:, 1, :] *= Hd / Hi
        K2d = K2.clone(); K2d[:, 0, :] *= Wd / Wi; K2d[:, 1, :] *= Hd / Hi
    else:
        depth1_d, K1d, K2d = depth1, K1, K2
    valid_d = (depth1_d > MIN_VALID_DEPTH) & (depth1_d < MAX_VALID_DEPTH)

    P_reg = output2['pose']  # (B, 4, 4) = T_C2_from_C1, has gradient
    losses, n_valid_total, w_max_list = [], 0, []
    device = desc1.device

    for b in range(B):
        vi = valid_d[b].reshape(-1).nonzero(as_tuple=False).flatten()
        if vi.numel() < 16: continue
        sel = vi[torch.randperm(vi.numel(), device=device)[:max_anchors]]
        u_anc = sel % Wd; v_anc = sel // Wd
        z = depth1_d[b, v_anc, u_anc]
        fx, fy = K1d[b, 0, 0], K1d[b, 1, 1]
        cx, cy = K1d[b, 0, 2], K1d[b, 1, 2]
        X = (u_anc.float() - cx) / fx * z
        Y = (v_anc.float() - cy) / fy * z
        pts_3d = torch.stack([X, Y, z], dim=-1)  # (M, 3) cam1

        # Project via P_reg (gradient flows through P_reg into pose_head + decoder)
        pts_3d_h = torch.cat([pts_3d, torch.ones(pts_3d.shape[0], 1, device=device)], dim=-1)
        pts_cam2 = (P_reg[b, :3, :] @ pts_3d_h.T).T  # (M, 3)
        proj_pix_h = (K2d[b] @ pts_cam2.T).T          # (M, 3)
        proj_uv = proj_pix_h[:, :2] / proj_pix_h[:, 2:3].clamp(min=1e-6)

        in_img = ((proj_uv[:, 0] >= 0) & (proj_uv[:, 0] <= Wd - 1) &
                  (proj_uv[:, 1] >= 0) & (proj_uv[:, 1] <= Hd - 1))
        in_front = pts_cam2[:, 2] > 0.05
        good = in_img & in_front
        if good.sum() < 8: continue

        proj_uv_g = proj_uv[good]
        sel_g = sel[good]
        u_g, v_g = sel_g % Wd, sel_g // Wd

        # d_src at anchor pixels (cam1, integer indexing — no grad needed on this side)
        d_src = desc1[b, :, v_g, u_g].t()  # (M, D)

        # d_proj at projected pixels (cam2) via differentiable bilinear sampling
        # grid_sample: normalized coords in [-1, 1], (1, 1, M, 2)
        norm_uv = torch.stack([
            2.0 * proj_uv_g[:, 0] / (Wd - 1) - 1.0,
            2.0 * proj_uv_g[:, 1] / (Hd - 1) - 1.0,
        ], dim=-1).unsqueeze(0).unsqueeze(0)
        d_proj = F.grid_sample(desc2[b:b+1], norm_uv, mode='bilinear', align_corners=True)
        d_proj = d_proj.squeeze(2).squeeze(0).t()  # (M, D)
        d_proj = F.normalize(d_proj, dim=-1)

        sim = (d_src * d_proj).sum(dim=-1)  # (M,)  cos similarity; gradient via d_proj→P_reg

        # FusionTransformer to produce w_i (softmax over M correspondences)
        # 输入用 .detach() 隔断 fusion 的梯度只流到 fusion_module 自己的 params
        _, w_i = fusion_module(d_src.detach().unsqueeze(0), d_proj.detach().unsqueeze(0))
        w_i = w_i.squeeze(0)  # (M,)

        # Eq.8 (negative because we MAXIMIZE sim)
        # SUM, per paper.  With softmax w_i (sum=1), this is a weighted average ∈ [-1, 1].
        eq8 = -(w_i * sim).sum()
        losses.append(eq8)
        n_valid_total += sim.shape[0]
        with torch.no_grad():
            w_max_list.append(w_i.max().item())

    if not losses:
        return None, None
    eq8_mean = torch.stack(losses).mean()
    details = {
        'eq8_desc_loss': eq8_mean.item(),
        'eq8_n_valid_total': n_valid_total,
        'eq8_w_i_max_mean': float(np.mean(w_max_list)),
    }
    return eq8_mean, details


def _realestate_sample_mask(view_batch_dict, batch_size, device):
    """Return per-sample mask that marks RealEstate entries in a collated batch."""
    dataset_names = _normalize_dataset_names(view_batch_dict.get('dataset', None))
    if not dataset_names:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)

    if len(dataset_names) == 1 and batch_size > 1:
        dataset_names = dataset_names * batch_size
    elif len(dataset_names) != batch_size:
        if len(dataset_names) < batch_size:
            dataset_names = dataset_names + [dataset_names[-1]] * (batch_size - len(dataset_names))
        else:
            dataset_names = dataset_names[:batch_size]

    return torch.tensor(['realestate' in name for name in dataset_names], dtype=torch.bool, device=device)


def _select_batch_samples(batch_dict, sample_mask):
    """Select entries whose first dimension matches batch size and keep others untouched."""
    idx_cpu = sample_mask.nonzero(as_tuple=False).flatten().to('cpu')
    idx_list = idx_cpu.tolist()
    batch_size = int(sample_mask.numel())

    selected = {}
    for key, value in batch_dict.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
            idx_t = idx_cpu if value.device.type == 'cpu' else idx_cpu.to(value.device)
            selected[key] = value.index_select(0, idx_t)
        elif isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == batch_size:
            selected[key] = value[idx_list]
        elif isinstance(value, list) and len(value) == batch_size:
            selected[key] = [value[i] for i in idx_list]
        elif isinstance(value, tuple) and len(value) == batch_size:
            selected[key] = tuple(value[i] for i in idx_list)
        else:
            selected[key] = value
    return selected


def _unwrap_model(model):
    """Return the underlying nn.Module (unwrap DDP/DataParallel wrappers)."""
    while hasattr(model, 'module'):
        model = model.module
    return model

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
    
    for iteration in range(num_iterations):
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
        desc1_flat = desc1.reshape(B, H * W, D)  # [B, N_full, D]
        desc2_flat = desc2.reshape(B, H * W, D)  # [B, N_full, D]
        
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
    with torch.amp.autocast('cuda', enabled=bool(use_amp)):
        output1, output2 = model(view1, view2)
    base_model = _unwrap_model(model)

    # --- Loss Calculation ---
    with torch.amp.autocast('cuda', enabled=False):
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

        # Get batch size and per-sample dataset masks.
        B = output1['pose'].shape[0]
        realestate_mask_v1 = _realestate_sample_mask(view1, B, device)
        realestate_mask_v2 = _realestate_sample_mask(view2, B, device)
        realestate_mask = realestate_mask_v1 | realestate_mask_v2
        non_realestate_mask = ~realestate_mask
        is_realestate_batch = bool(realestate_mask.all())
        has_non_realestate = bool(non_realestate_mask.any())

        # Auxiliary (depth/FAR) losses are computed only on non-RealEstate samples.
        if has_non_realestate and bool(realestate_mask.any()):
            aux_view1 = _select_batch_samples(view1, non_realestate_mask)
            aux_view2 = _select_batch_samples(view2, non_realestate_mask)
            aux_output1 = _select_batch_samples(output1, non_realestate_mask)
            aux_output2 = _select_batch_samples(output2, non_realestate_mask)
        else:
            aux_view1, aux_view2 = view1, view2
            aux_output1, aux_output2 = output1, output2

        # Basic pose validation
        debug_print("\n=== POSE DEFINITION CHECK ===")
        debug_print(f"output1['pose'] shape: {output1['pose'].shape}")
        debug_print(f"output2['pose'] shape: {output2['pose'].shape}")
        if is_realestate_batch:
            debug_print("RealEstate batch detected: using pose-only supervision.")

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

        if has_non_realestate and bool(realestate_mask.any()):
            gt_pose_c2_c1_aux = gt_pose_c2_c1[non_realestate_mask]
        else:
            gt_pose_c2_c1_aux = gt_pose_c2_c1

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
        if has_non_realestate and 'pose' in aux_output1 and 'pose' in aux_output2:
            cycle_loss = add_cycle_consistency_loss(aux_output1, aux_output2, weight=0.1)
            if not torch.isfinite(cycle_loss):
                cycle_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

        # Calculate Descriptor Similarity Loss
        desc_prereqs_ok = (has_non_realestate and
                           isinstance(aux_output1, dict) and 'desc' in aux_output1 and aux_output1['desc'] is not None and
                           isinstance(aux_output2, dict) and 'desc' in aux_output2 and aux_output2['desc'] is not None and
                           'camera_intrinsics' in aux_view1 and aux_view1['camera_intrinsics'] is not None and
                           'depthmap' in aux_view1 and aux_view1['depthmap'] is not None and
                           'camera_intrinsics' in aux_view2 and aux_view2['camera_intrinsics'] is not None)

        # Method B: Eq.8 desc loss (replaces InfoNCE / sigmoid).
        # Computed directly from descriptors + fusion_module + P_reg projection — bypass the
        # MNN-based infonce block below.
        loss_details_eq8 = None   # 必须在 if 外初始化, 不然 eq8 return None 时下面 update 会挂
        if desc_prereqs_ok and DESC_LOSS_FORM == 'eq8':
            _fm = getattr(base_model, 'fusion_transformer', None)
            if _fm is None:
                debug_print("Method B (eq8) skipped: no fusion_transformer on base_model")
            else:
                try:
                    eq8_loss, eq8_details = compute_eq8_desc_loss(
                        aux_view1, aux_view2, aux_output1, aux_output2, _fm)
                    if eq8_loss is not None and torch.isfinite(eq8_loss):
                        desc_loss = eq8_loss
                        loss_details_eq8 = eq8_details  # surfaced below
                except Exception as _e:
                    print(f"[EQ8-ERR] {repr(_e)}", flush=True)
            desc_prereqs_ok = False   # 跳过 InfoNCE/sigmoid 块, 防止双重 desc loss

        if desc_prereqs_ok:
            # Extract descriptors
            desc1_orig = aux_output1['desc'].float()
            desc2_orig = aux_output2['desc'].float()

            # **NEW: Step 1 - 检查confidence map**
            debug_print("\n=== CONFIDENCE MAP CHECK ===")
            
            # 检查是否有confidence
            conf1 = aux_output1.get('conf', None)
            conf2 = aux_output2.get('conf', None)
            desc_conf1 = aux_output1.get('desc_conf', None)
            desc_conf2 = aux_output2.get('desc_conf', None)
            
            debug_print(f"Available keys in output1: {list(aux_output1.keys())}")
            debug_print(f"Available keys in output2: {list(aux_output2.keys())}")
            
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
            gt_depthmap1 = aux_view1['depthmap'].float()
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
        
            intrinsics1 = aux_view1['camera_intrinsics'].float()
            intrinsics2 = aux_view2['camera_intrinsics'].float()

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
                # Keep anchor sampling dense for continuity with earlier checkpoints.
                sampling_stride_val = 1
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
                    # 获取预测的相对位姿:回归头预测的 cam1->cam2 = output1['pose']
                    # (output2['pose'] 是 cam2->cam1,方向相反 —— 见 RelativeCameraPoseRegression.get_poses)
                    pose_pred_c2_from_c1 = aux_output1['pose'].float()
                    
                    # 位姿合理性检查
                    pose_sanity_check = check_pose_sanity(pose_pred_c2_from_c1)
                    if not pose_sanity_check:
                        debug_print(f"WARNING: Pose sanity check failed, skipping descriptor loss")
                        desc_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                    else:
                        # ── 投影位姿构造 ──────────────────────────────────────────
                        # 旋转 + 平移方向: 用预测值(可观测、被 pose loss 监督, 梯度照常
                        #   回传 → desc loss 仍能正则化这 5 个自由度)。
                        # 平移模长: 用 per-sample 的 GT 基线替换。两视图下平移模长不可观测
                        #   (单目尺度歧义), reloc3r 的 pose loss 也归一化掉、根本不监督它;
                        #   它属于"场景几何输入", 与 desc loss 已在用的 GT 深度 / GT 内参
                        #   同类 —— 替换它不构成对被监督量(R, t 方向)的 GT 泄漏。
                        # 若不替换: 回归头输出的 ‖t‖ 是任意单位(实测常≈数米), 而 pts_anchor
                        #   是 GT 深度反投影的米制点云 → geotrf 投影点偏差达数米, desc loss
                        #   在几何无意义的投影上计算(参见被删除的旧"尺度归一化"块)。
                        # F.normalize: t / max(‖t‖, 1e-12) —— 正常量级下精确, ‖t‖→0 时安全
                        t_pred_dir = F.normalize(pose_pred_c2_from_c1[:, :3, 3], p=2, dim=-1)   # 方向(保留梯度)
                        t_gt_mag = gt_pose_c2_c1_aux[:, :3, 3].norm(dim=-1, keepdim=True).detach()  # GT 基线模长(不回传)
                        pose_for_proj = pose_pred_c2_from_c1.clone()
                        pose_for_proj[:, :3, 3] = t_pred_dir * t_gt_mag                 # 方向(预测) × 模长(GT)
                        pose_pred_c2_from_c1 = pose_for_proj
                        # 变换3D点到相机2
                        pts3d_projected_in_cam2 = geotrf_torch(pose_pred_c2_from_c1, pts_anchor)
                        
                        # 变换后深度检查 (仅作诊断: 投影到相机2后落在相机后面的点比例)
                        transformed_depths = pts3d_projected_in_cam2[..., 2]
                        negative_depth_ratio = (transformed_depths < 0).float().mean()
                        if negative_depth_ratio > 0.5:
                            debug_print(f"WARNING: {negative_depth_ratio:.1%} points behind camera 2 "
                                        f"(预测位姿较差; 这些点由 project_points_torch 的 "
                                        f"valid_depth_mask (Z>0.1) 自动剔除, 无需在此处理)")

                        # ── 已移除「>50% 点在相机后面 -> 改用 inverse(pose)」兜底块 ──────────
                        # 原因: (1) 它在 loss 看到预测前把 pose 换成 inverse(pose), 属于"预测洗白",
                        #         与已删除的 verify_pose_direction 同类 —— desc loss 无法再监督方向;
                        #       (2) 位姿方向约定已验证 (output1['pose']=cam1->cam2), 收敛模型不会
                        #         系统性预测反向位姿;
                        #       (3) 冷启动期位姿只是"差"而非"反", 却会频繁触发 >50% 阈值 -> 逐 batch
                        #         随机切到 inverse(坏位姿), 梯度时而穿过 torch.inverse 时而不穿
                        #         -> 注入噪声;
                        #       (4) 相机后面的点本就由 project_points_torch 的 valid_depth_mask
                        #         剔除, 无需在此"修正"。
                        # if negative_depth_ratio > 0.5:
                        #     pose_pred_c2_from_c1_inv = torch.inverse(pose_pred_c2_from_c1)
                        #     pts3d_projected_in_cam2_inv = geotrf_torch(pose_pred_c2_from_c1_inv, pts_anchor)
                        #     neg_ratio_inv = (pts3d_projected_in_cam2_inv[..., 2] < 0).float().mean()
                        #     if neg_ratio_inv < negative_depth_ratio:
                        #         pose_pred_c2_from_c1 = pose_pred_c2_from_c1_inv
                        #         pts3d_projected_in_cam2 = pts3d_projected_in_cam2_inv
                        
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

                                    # Cosine sim (both already L2 normalized)
                                    sim = (desc_anchor_valid * desc_positive_valid).sum(dim=-1)

                                    # ---- Loss form switch: InfoNCE vs sigmoid ----
                                    if DESC_LOSS_FORM == "infonce":
                                        # In-batch negatives: anchor_i 的 positive 是 desc_positive_valid[i],
                                        # 其它 desc_positive_valid[j] (j != i) 自动充当负样本.
                                        # logits[i, j] = anchor_i · positive_j / τ   shape (N, N)
                                        # label[i] = i (positive 在对角线上).
                                        # 与 -logsigmoid 不同, InfoNCE 没有「全图同向」最优解 ->
                                        # 必须让 sim+ > sim_negs, 数学上禁止 M3 坍缩到 M2.
                                        #
                                        # OOM 保护: N=80k 时 N×N float32 = 25GB. 子采样到 DESC_INFONCE_MAX_ANCHORS.
                                        if USE_CONFIDENCE_WEIGHTING and conf_weights_anchor is not None:
                                            conf_weights_flat = conf_weights_anchor.reshape(B_pts * N_pts)
                                            conf_weights_valid_full = conf_weights_flat[final_valid_pair_mask]
                                        else:
                                            conf_weights_valid_full = None
                                        N_anchor = desc_anchor_valid.shape[0]
                                        if N_anchor > DESC_INFONCE_MAX_ANCHORS:
                                            idx = torch.randperm(N_anchor, device=desc_anchor_valid.device)[:DESC_INFONCE_MAX_ANCHORS]
                                            desc_anchor_sub = desc_anchor_valid[idx]
                                            desc_positive_sub = desc_positive_valid[idx]
                                            conf_sub = conf_weights_valid_full[idx] if conf_weights_valid_full is not None else None
                                        else:
                                            desc_anchor_sub = desc_anchor_valid
                                            desc_positive_sub = desc_positive_valid
                                            conf_sub = conf_weights_valid_full

                                        logits = (desc_anchor_sub @ desc_positive_sub.t()) / DESC_INFONCE_TAU
                                        labels = torch.arange(desc_anchor_sub.shape[0], device=desc_anchor_sub.device)
                                        if conf_sub is not None:
                                            per_anchor = F.cross_entropy(logits, labels, reduction='none')
                                            current_desc_loss = (per_anchor * conf_sub).sum() / conf_sub.sum().clamp(min=1e-6)
                                        else:
                                            current_desc_loss = F.cross_entropy(logits, labels)

                                        if epoch % 10 == 0 and data_iter_step < 5:
                                            with torch.no_grad():
                                                neg_mask = ~torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
                                                neg_sim_mean = ((logits * DESC_INFONCE_TAU)[neg_mask]).mean()
                                                debug_print(f"\n--- InfoNCE Loss Debug ---")
                                                debug_print(f"N_anchors={logits.shape[0]} τ={DESC_INFONCE_TAU:.3f}")
                                                debug_print(f"sim+ mean={sim.mean():+.3f}   sim- mean={neg_sim_mean:+.3f}")
                                                debug_print(f"InfoNCE loss = {current_desc_loss:.4f}  (lower bound = log({logits.shape[0]}) if random)")
                                    else:
                                        # 旧 sigmoid 形式: -logsigmoid(sim+) 只算正样本.
                                        # 保留作为 baseline / 对照. 已确认 collapse-prone.
                                        scaled_sim = sim / DESC_LOSS_TEMPERATURE
                                        if USE_CONFIDENCE_WEIGHTING and conf_weights_anchor is not None:
                                            conf_weights_flat = conf_weights_anchor.reshape(B_pts * N_pts)
                                            conf_weights_valid = conf_weights_flat[final_valid_pair_mask]
                                            point_losses = -F.logsigmoid(scaled_sim)
                                            weighted_losses = point_losses * conf_weights_valid
                                            current_desc_loss = weighted_losses.sum() / conf_weights_valid.sum()
                                            debug_print(f"  Confidence weighting applied:")
                                            debug_print(f"    - Unweighted loss: {point_losses.mean():.4f}")
                                            debug_print(f"    - Weighted loss: {current_desc_loss:.4f}")
                                            debug_print(f"    - Weight sum: {conf_weights_valid.sum():.1f}")
                                            debug_print(f"    - Effective samples: {conf_weights_valid.sum():.1f}/{num_valid_pairs}")
                                        else:
                                            current_desc_loss = -F.logsigmoid(scaled_sim).mean()
                                        if epoch % 10 == 0 and data_iter_step < 5:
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
        ransac_active = 0.0
        
        # ===== ℒ_consistency (Approach 2 — GeLoc3r Eq.7) =====
        # 旧实现 (sigmoid path, FusionTransformer-based) 整段 silent fail, pose_consistency_loss
        # 恒 = 0. 现替换成 Approach 2: 描述子 mutual NN match -> GT depth 反投 3D ->
        # RANSAC PnP -> P_solver (与 P_reg 路径独立) -> AngularError(R, t).
        # 旧 'pts_anchor in locals()' 之类的 hack 全去掉; 失败时 print, 不静默.
        consistency_details = {}  # always defined (used in loss_details.update)
        fusion_nll_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        # Method B/C 都需要 fusion_module 在 real correspondences 上跑 (拿 w_i 做加权 RANSAC 或 NLL 监督)
        fusion_module = getattr(base_model, 'fusion_transformer', None) if FUSION_MODE != 'off' else None
        compute_nll = (FUSION_MODE == 'weight_ransac_bce')  # Method C
        if TRAIN_RANSAC_CONSISTENCY and has_non_realestate and aux_output1 is not None and aux_output2 is not None:
            try:
                # 选 non-realestate 子集对应的 view (跟 aux_output 对齐)
                aux_view1 = _select_batch_samples(view1, non_realestate_mask)
                aux_view2 = _select_batch_samples(view2, non_realestate_mask)
                cl, cd = compute_geo_consistency_loss(
                    aux_view1, aux_view2, aux_output1, aux_output2,
                    fusion_module=fusion_module,
                    compute_fusion_nll=compute_nll)
                if cl is not None:
                    pose_consistency_loss = cl['angular']
                    if 'fusion_nll' in cl:
                        fusion_nll_loss = cl['fusion_nll']
                    consistency_details = cd
                    ransac_active = 1.0
                    _extra = (f" nll={cd['fusion_nll']:.4f} w_max={cd['fusion_w_i_max_mean']:.3f}"
                              if 'fusion_nll' in cd else "")
                    _ransac_diag(f"OK geo-consistency: rot={cd['consistency_rot_deg']:.2f}° "
                                 f"trans={cd['consistency_trans_deg']:.2f}° "
                                 f"n_samples={cd['consistency_n_samples']} "
                                 f"inlier={cd['consistency_inlier_ratio_mean']:.2f}{_extra}")
                else:
                    _ransac_diag(f"SKIP geo-consistency: no valid matches (desc/depth/MNN gave <8 pts)")
            except Exception as e:
                _ransac_diag(f"EXC geo-consistency: {repr(e)}\n{_traceback.format_exc()}")
        
        # Scale Loss (if scale prediction is available)
        if has_non_realestate and aux_output1 is not None and 'scale' in aux_output1:
            try:
                predicted_scale = aux_output1['scale']  # [B_non_realestate, 1]
                # Compute ground truth scale
                gt_trans_norm = gt_pose_c2_c1_aux[:, :3, 3].norm(dim=-1, keepdim=True)  # [B_non_realestate, 1]
                pred_trans_norm = aux_output1['pose'][:, :3, 3].norm(dim=-1, keepdim=True)  # [B_non_realestate, 1]
                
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
                    debug_print(f"  Valid samples: {valid_mask.sum().item()}/{predicted_scale.shape[0]}")
                else:
                    debug_print(f"  Scale loss: No valid samples for scale computation")
            except Exception as e:
                debug_print(f"  Scale loss computation failed: {e}")

        # Calculate FAR Loss
        if not has_non_realestate:
            far_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            far_details = {}
        else:
            far_loss, far_details = compute_far_loss(aux_output1, aux_output2, device)
        
        # Combine losses with weight scheduling
        if not has_non_realestate:
            weight_desc = 0.0
            weight_cycle = 0.0
            weight_consistency = 0.0
            weight_scale = 0.0
            weight_far = 0.0
            weight_pose = 1.0
        else:
            weight_desc = 0.1   # GeLoc3r paper λ_desc
            weight_cycle = 0    # disabled
            weight_consistency = 0.1   # GeLoc3r paper λ_consistency (Eq.7)
            weight_scale = 0.02
            weight_far = 0.02
            if DESC_ONLY_MODE:
                # descriptor-loss 隔离测试: total_loss = pose + desc only
                weight_cycle = weight_consistency = weight_scale = weight_far = 0.0
            elif PDC_MODE:
                # GeLoc3r 3-loss: pose + desc + consistency, scale/far/cycle 关掉
                weight_cycle = weight_scale = weight_far = 0.0

            # Normalize weights to ensure they sum to reasonable values
            total_aux_weight = weight_desc + weight_cycle + weight_consistency + weight_scale + weight_far
            weight_pose = max(0.1, 1.0 - total_aux_weight)  # Ensure pose weight is at least 0.1
        
        total_loss = weight_pose * pose_loss + \
                     weight_desc * desc_loss + \
                     weight_cycle * cycle_loss + \
                     weight_consistency * pose_consistency_loss + \
                     weight_scale * scale_loss + \
                     weight_far * far_loss + \
                     FUSION_NLL_WEIGHT * fusion_nll_loss   # 0 unless FUSION_MODE='weight_ransac_bce' (Method C)

        # Prepare loss details
        loss_details = {}
        if isinstance(pose_loss_details, dict): 
            loss_details.update(pose_loss_details)
        loss_details['desc_loss'] = desc_loss.item()
        loss_details['cycle_loss'] = cycle_loss.item()
        loss_details['pose_consistency_loss'] = pose_consistency_loss.item()
        loss_details['fusion_nll_loss'] = fusion_nll_loss.item()  # 0 unless Method C active
        # Geo consistency details (Approach 2 — angular errors in deg, sample count, inliers)
        loss_details.update(consistency_details)
        if loss_details_eq8 is not None:
            loss_details.update(loss_details_eq8)  # Method B Eq.8 monitoring
        loss_details['scale_loss'] = scale_loss.item()
        loss_details['far_loss'] = far_loss.item()
        loss_details['ransac_active'] = ransac_active
        loss_details['ransac_switch'] = float(TRAIN_RANSAC_CONSISTENCY)
        # Add FAR detailed metrics
        loss_details.update(far_details)
        loss_details['is_realestate_batch'] = float(is_realestate_batch)
        loss_details['realestate_ratio'] = float(realestate_mask.float().mean().item())
        loss_details['num_valid_pairs'] = float(num_valid_pairs)
        if 'pose_loss' not in loss_details and isinstance(pose_loss, torch.Tensor):
            loss_details['pose_loss'] = pose_loss.item()
        loss_details['total_loss'] = total_loss.item()

        # ===== 诊断: per-loss gradient norm =====
        # 在 total_loss.backward() (在 train.py 外) 之前, 用 torch.autograd.grad(...,
        # retain_graph=True) 算每个 loss 单独对代表参数的梯度 norm. 不进 .grad,不影响优化器.
        # 用来回答 "weight×loss×grad_norm 实际比例是多少" — 比纯看 weight 准.
        if GRAD_LOG_EVERY > 0 and total_loss.requires_grad:
            global _grad_log_step
            _grad_log_step += 1
            if _grad_log_step % GRAD_LOG_EVERY == 1:
                try:
                    # 选 2 个代表参数 (都是 cons 能到的):
                    #   pose_head.fc_t.weight   -> 只有 pose + cons 能到 (desc skip)
                    #   dec_blocks2.11.mlp.fc2.weight -> branch 2 decoder, pose / desc / cons 都到
                    pose_param = None; dec_param = None
                    for _n, _p in base_model.named_parameters():
                        if pose_param is None and _n.endswith('pose_head.fc_t.weight'):
                            pose_param = _p
                        if dec_param is None and _n.endswith('dec_blocks2.11.mlp.fc2.weight'):
                            dec_param = _p
                        if pose_param is not None and dec_param is not None: break

                    def _gn(loss_term, param):
                        if param is None or not param.requires_grad or not loss_term.requires_grad:
                            return None
                        try:
                            g = torch.autograd.grad(loss_term, param,
                                                    retain_graph=True, allow_unused=True)[0]
                            return float(g.norm()) if g is not None else 0.0
                        except Exception as _ex:
                            return None

                    # 三个 loss 各自的"加权后 loss"
                    components = []
                    if isinstance(pose_loss, torch.Tensor):
                        components.append(('pose', weight_pose * pose_loss, float(pose_loss)))
                    if isinstance(desc_loss, torch.Tensor):
                        components.append(('desc', weight_desc * desc_loss, float(desc_loss)))
                    if isinstance(pose_consistency_loss, torch.Tensor):
                        components.append(('cons', weight_consistency * pose_consistency_loss, float(pose_consistency_loss)))

                    line = f"[GRAD-LOG] step={_grad_log_step}"
                    for name, weighted_loss, raw_value in components:
                        gp = _gn(weighted_loss, pose_param)
                        gd = _gn(weighted_loss, dec_param)
                        gp_s = f"{gp:.3e}" if gp is not None else "skip"
                        gd_s = f"{gd:.3e}" if gd is not None else "skip"
                        line += f"  {name}(raw={raw_value:+.3f} w*L={float(weighted_loss):+.4f} |g_pose|={gp_s} |g_dec|={gd_s})"
                    print(line, flush=True)
                except Exception as _ex:
                    print(f"[GRAD-LOG] failed: {_ex}", flush=True)

        # 描述子区分度监控 (M2/M3 gap). 启用方式: 环境变量 RELOC3R_DESC_MONITOR_EVERY=50 之类。
        # gap 应稳定在 +0.7 附近 (训练前测过); 若塌到 <0.1 就是描述子坍缩, 立刻停止训练。
        if DESC_MONITOR_EVERY > 0:
            global _desc_monitor_step
            _desc_monitor_step += 1
            if _desc_monitor_step % DESC_MONITOR_EVERY == 1:
                try:
                    res = _compute_desc_gap(view1, view2, output1, output2, n_samples=400)
                    if res is not None:
                        m2, m3, n_valid = res
                        gap = m2 - m3
                        loss_details['desc_m2_mean'] = m2
                        loss_details['desc_m3_mean'] = m3
                        loss_details['desc_gap'] = gap
                        loss_details['desc_gap_n_valid'] = n_valid
                        if gap < 0.1:
                            print(f"[DESC-MONITOR] ⚠ COLLAPSE WARNING step={_desc_monitor_step} "
                                  f"M2={m2:+.3f} M3={m3:+.3f} gap={gap:+.3f} (gap<0.1, 描述子退化中)", flush=True)
                        else:
                            print(f"[DESC-MONITOR] step={_desc_monitor_step} "
                                  f"M2={m2:+.3f} M3={m3:+.3f} gap={gap:+.3f} ({n_valid} pts)", flush=True)
                except Exception as _e:
                    print(f"[DESC-MONITOR] failed: {_e}", flush=True)

    # Result dictionary
    result = dict(view1=view1, view2=view2, pose1=output1, pose2=output2, 
                  loss=total_loss, loss_details=loss_details)

    if ret == 'loss':
        return total_loss, loss_details
    elif ret and ret in result:
        return result.get(ret)
    else:
        return result
