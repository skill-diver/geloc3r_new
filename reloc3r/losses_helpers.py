
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
    
def ensure_4x4(pose):
    if pose is None: return None
    xp = torch if isinstance(pose, torch.Tensor) else np
    dtype = pose.dtype if hasattr(pose, 'dtype') else (torch.float32 if isinstance(pose, torch.Tensor) else np.float32)
    device = pose.device if isinstance(pose, torch.Tensor) else 'cpu'
    if pose.shape[-2:] == (4, 4): return pose
    elif pose.shape[-2:] == (3, 4):
            B_dims = pose.shape[:-2]
            bottom_row = xp.array([[0.0, 0.0, 0.0, 1.0]], dtype=dtype)
            if is_torch: bottom_row = bottom_row.to(device).expand(*B_dims, 1, 4)
            else: bottom_row = np.broadcast_to(bottom_row, (*B_dims, 1, 4))
            return xp.concatenate([pose, bottom_row], axis=-2)
    else: raise ValueError(f"Pose shape {pose.shape} cannot be converted to 4x4")


def project_points(pts3d, K):
        # --- Using the implementation provided before ---
        is_torch = isinstance(pts3d, torch.Tensor)
        xp = torch if is_torch else np
        _pts3d = pts3d.float()
        _K = K.float()
        batch_dims_pts = _pts3d.shape[:-2]; N = _pts3d.shape[-2]
        batch_dims_K = _K.shape[:-2]
        if batch_dims_K != batch_dims_pts: _K = _K.expand(*batch_dims_pts, -1, -1)
        pts3d_t = _pts3d.transpose(-1, -2)
        p_proj_h = _K @ pts3d_t
        depths = p_proj_h[..., 2:3, :]
        epsilon = 1e-8
        valid_depth_mask = (depths > epsilon).squeeze(-2)
        safe_depths = xp.where(valid_depth_mask.unsqueeze(-2), depths, xp.tensor(epsilon, device=depths.device) if is_torch else epsilon)
        p_proj = p_proj_h[..., :2, :] / safe_depths
        p_proj = p_proj.transpose(-1, -2)
        return p_proj, valid_depth_mask

def unproject_pixels(pixels_uv, K_inv, depth):
        # --- Using the implementation provided before ---
        is_torch = isinstance(pixels_uv, torch.Tensor)
        xp = torch if is_torch else np
        _pixels_uv = pixels_uv.float()
        _depth = depth.float().unsqueeze(-1)
        _K_inv = K_inv.float()
        batch_dims = _pixels_uv.shape[:-2]; N = _pixels_uv.shape[-2]
        uv_hom = xp.concatenate([_pixels_uv, xp.ones(*batch_dims, N, 1, device=_pixels_uv.device if is_torch else 'cpu')], axis=-1).transpose(-1, -2)
        if _K_inv.shape[:-2] != batch_dims: _K_inv = _K_inv.expand(*batch_dims, -1, -1)
        points_cam_norm_t = _K_inv @ uv_hom
        points_cam_t = points_cam_norm_t * _depth.transpose(-1, -2)
        return points_cam_t.transpose(-1, -2)

def create_pixel_grid(H, W, device):
        # --- Using the implementation provided before ---
        coords_u = torch.arange(W, device=device, dtype=torch.float32)
        coords_v = torch.arange(H, device=device, dtype=torch.float32)
        grid_u, grid_v = torch.meshgrid(coords_u, coords_v, indexing='xy')
        grid_uv = torch.stack([grid_u.T, grid_v.T], dim=-1)
        return grid_uv
        
def normalize_coords(coords_uv, H, W):
    # --- Using the implementation provided before ---
    W_eff = W - 1 if W > 1 else 1
    H_eff = H - 1 if H > 1 else 1
    u_norm = (2.0 * coords_uv[..., 0] / W_eff) - 1.0
    v_norm = (2.0 * coords_uv[..., 1] / H_eff) - 1.0
    xp = torch if isinstance(coords_uv, torch.Tensor) else np
    coords_norm = xp.stack([u_norm, v_norm], axis=-1)
    return coords_norm