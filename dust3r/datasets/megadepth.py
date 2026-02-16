# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# Modifications added to compute relative pose and correspondences.
# --------------------------------------------------------
import os.path as osp
import sys
import numpy as np
import cv2 # Make sure cv2 is imported if using imread_cv2
import torch
import torch.nn.functional as F
import PIL # Needed for _crop_resize_if_necessary

# --- Essential Imports ---
# Assuming BaseStereoViewDataset is correctly located
#try:
from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from dust3r.utils.image import imread_cv2
# Import necessary base class helpers if needed by __getitem__ later
from dust3r.datasets.base.base_stereo_view_dataset import transpose_to_landscape

# except ImportError:
#     print("Warning: Could not import base dataset or utils from dust3r. Check paths.")
#     # Define dummy base class if needed for testing structure
#     class BaseStereoViewDataset(torch.utils.data.Dataset):
#          def __init__(self, *args, **kwargs): pass
#          def get_rng_seed(self, idx): return idx
#          # Dummy _crop_resize needed if called by subclass
#          def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
#              print("Warning: Using dummy _crop_resize_if_necessary")
#              # Simple resize to target resolution (ignoring crop, intrinsics update)
#              if isinstance(image, np.ndarray): image = PIL.Image.fromarray(image)
#              img_resized = image.resize(resolution, PIL.Image.LANCZOS)
#              # Basic depth resize (might be incorrect without proper scaling)
#              depth_resized = cv2.resize(depthmap, resolution, interpolation=cv2.INTER_NEAREST)
#              # Return placeholder intrinsics - THIS NEEDS PROPER IMPLEMENTATION
#              intrinsics_out = intrinsics
#              return img_resized, depth_resized, intrinsics_out
#          # Dummy postprocess
#          def postprocess(self, views): return views
#     def transpose_to_landscape(view): pass # Dummy

# Assuming geometry functions are available and correct:
#try:
# From dust3r or other common location
from dust3r.utils.geometry import inv, geotrf, depthmap_to_absolute_camera_coordinates
# Assuming custom losses and helpers are in 'reloc3r' package or a known path
# Adjust 'reloc3r.losses' if your file is named differently (e.g., 'custom_losses')
from reloc3r.losses import ensure_4x4, project_points, unproject_pixels
# Import cropping from dust3r utils if available
import dust3r.datasets.utils.cropping as cropping
# except ImportError as e:
#     print(f"Error importing geometry functions or loss helpers: {e}")
#     print("Please ensure dust3r/reloc3r utils/losses are correctly defined and importable.")
#     # Define dummy functions if needed for testing structure
#     def inv(x): return torch.inverse(x) if isinstance(x, torch.Tensor) else np.linalg.inv(x)
#     def geotrf(pose, pts):
#         # Simplified placeholder for numpy/torch agnostic transform
#         is_torch = isinstance(pose, torch.Tensor)
#         xp = torch if is_torch else np
#         pose_np = pose.cpu().numpy() if is_torch else pose
#         pts_np = pts.cpu().numpy() if is_torch else pts
#         pts_h = np.concatenate([pts_np, np.ones_like(pts_np[..., :1])], axis=-1)
#         # Matrix multiplication: Handle batching simply
#         if pose_np.ndim > 2 and pts_h.ndim == 2: # Batch pose, single set of points
#              pts_tf_h = (pose_np @ pts_h.T).transpose(0, 2, 1)
#         elif pose_np.ndim == 2 and pts_h.ndim == 3: # Single pose, batch points
#              pts_tf_h = (pose_np @ pts_h.transpose(0, 2, 1)).transpose(0, 2, 1)
#         elif pose_np.ndim > 2 and pts_h.ndim == 3: # Batch pose, batch points
#              pts_tf_h = np.einsum('bij,bkj->bki', pose_np, pts_h) # Example, might need checking
#         else: # Single pose, single points
#              pts_tf_h = (pose_np @ pts_h.T).T

#         pts_tf = pts_tf_h[..., :3] / pts_tf_h[..., 3:]
#         return torch.from_numpy(pts_tf).to(pose.device) if is_torch else pts_tf

#     def ensure_4x4(pose):
#         xp = torch if isinstance(pose, torch.Tensor) else np
#         if pose is None: return None
#         if pose.shape[-2:] == (4, 4): return pose
#         elif pose.shape[-2:] == (3, 4):
#             B_dims = pose.shape[:-2]
#             bottom_row = xp.array([[0.0, 0.0, 0.0, 1.0]], dtype=pose.dtype)
#             bottom_row = bottom_row.expand(*B_dims, 1, 4) if is_torch else np.broadcast_to(bottom_row, (*B_dims, 1, 4))
#             return xp.concatenate([pose, bottom_row], axis=-2)
#         else: raise ValueError(f"Pose shape {pose.shape} cannot be converted to 4x4")

#     def project_points(pts3d, K):
#         # Simplified placeholder - needs proper implementation
#         is_torch = isinstance(pts3d, torch.Tensor)
#         xp = torch if is_torch else np
#         valid_mask = xp.ones(pts3d.shape[:-1], dtype=xp.bool)
#         coords = xp.zeros_like(pts3d[..., :2])
#         return coords, valid_mask
#     def unproject_pixels(pixels_uv, K_inv, depth):
#         # Simplified placeholder - needs proper implementation
#         is_torch = isinstance(pixels_uv, torch.Tensor)
#         xp = torch if is_torch else np
#         return xp.zeros(*pixels_uv.shape[:-1], 3, dtype=pixels_uv.dtype)
#     import dust3r.datasets.utils.cropping as cropping # Make sure this exists

# Helper to create pixel grid (can be local or imported)
def create_pixel_grid(H, W, device):
    coords_u = torch.arange(W, device=device, dtype=torch.float32)
    coords_v = torch.arange(H, device=device, dtype=torch.float32)
    grid_u, grid_v = torch.meshgrid(coords_u, coords_v, indexing='xy')
    grid_uv = torch.stack([grid_u.T, grid_v.T], dim=-1)
    return grid_uv

def normalize_coords(coords_uv, H, W):
    W_eff = W - 1 if W > 1 else 1
    H_eff = H - 1 if H > 1 else 1
    # Handle potential tensor input
    u_norm = (2.0 * coords_uv[..., 0] / W_eff) - 1.0
    v_norm = (2.0 * coords_uv[..., 1] / H_eff) - 1.0
    xp = torch if isinstance(coords_uv, torch.Tensor) else np
    coords_norm = xp.stack([u_norm, v_norm], axis=-1)
    return coords_norm

class MegaDepth(BaseStereoViewDataset):
    def __init__(self, *args, split, ROOT, num_correspondences=2048, min_depth_diff=0.05, corres_coord_type='long', **kwargs):
        self.ROOT = ROOT
        self.num_correspondences = num_correspondences
        self.min_depth_diff = min_depth_diff
        self.corres_coord_type = corres_coord_type
        print(f"Initializing MegaDepth Dataset (split={split}, root={ROOT})")
        # Pass only known args to super or ensure it handles kwargs
        known_base_args = {} # Add known args for BaseStereoViewDataset if needed
        super().__init__(*args, split=split, corres_coord_type=corres_coord_type, **known_base_args, **kwargs)
        # Load data *after* super init finishes its setup
        self.loaded_data = self._load_data(self.split)

        # --- Scene Selection Logic ---
        if self.split is None or self.split == 'all':
            print("Using all scenes.")
        elif self.split == 'train':
            self.select_scene(('0015', '0022'), opposite=True)
        elif self.split == 'val':
            self.select_scene(('0015', '0022'))
        elif isinstance(self.split, (list, tuple)):
             print(f"Selecting specific scenes for split: {self.split}")
             self.select_scene(self.split)
        else:
             raise ValueError(f'Unsupported split value: {self.split}')
        print(f"MegaDepth {self.split or 'all'}: {self.get_stats()}")

    # def __init__(self, *args, split, ROOT, num_correspondences=2048, min_depth_diff=0.05, corres_coord_type='long', **kwargs):
    #     """
    #     Args:
    #         num_correspondences (int): Number of correspondences to generate per pair.
    #         min_depth_diff (float): Minimum depth difference ratio required for valid projection.
    #         corres_coord_type (str): 'long' for integer indexing, 'float' for potential subpixel use.
    #         ROOT (str): Path to the root directory of the MegaDepth dataset.
    #         split (str): Dataset split ('train', 'val', 'all', or specific scenes).
    #         ... (other args for BaseStereoViewDataset)
    #     """
    #     # Store ROOT path specific to MegaDepth *before* calling super().__init__
    #     self.ROOT = ROOT
    #     self.num_correspondences = num_correspondences
    #     self.min_depth_diff = min_depth_diff
    #     # corres_coord_type is likely needed by the Base class, so pass it
    #     # print(f"Initializing MegaDepth Dataset (split={split}, root={ROOT})") # Debug print

    #     # Identify keyword arguments intended for the Base class
    #     # Get Base class __init__ signature if possible, or pass known ones
    #     base_kwargs = {
    #         'split': split,
    #         'corres_coord_type': corres_coord_type
    #         # Add other kwargs explicitly expected by BaseStereoViewDataset if known
    #         # e.g., 'resolution', 'transform', 'aug_crop', 'seed', 'load_gt_pts3d'
    #         # It's safer to pass them explicitly if they exist in kwargs
    #     }
    #     for key in ['resolution', 'transform', 'aug_crop', 'seed', 'load_gt_pts3d']:
    #         if key in kwargs:
    #             base_kwargs[key] = kwargs[key]

    #     # Call super().__init__ passing only the arguments it expects
    #     # *args are positional arguments for Base, kwargs contains the rest
    #     # DO NOT pass ROOT=ROOT here unless the Base class actually accepts it.
    #     # Pass only known/expected base_kwargs. Use **kwargs carefully.
    #     # Let's assume BaseStereoViewDataset init looks like:
    #     # def __init__(self, *, split=None, resolution=None, transform=ImgNorm, aug_crop=0, seed=None, load_gt_pts3d=True, corres_coord_type='long', **other_base_kwargs):
    #     super().__init__(*args, **base_kwargs) # Pass only known/expected base args


    #     # Load data using self.ROOT *after* super init finishes its setup
    #     # self.split should be set by super().__init__
    #     if hasattr(self, 'split'): # Ensure split is set
    #         self.loaded_data = self._load_data(self.split)
    #     else:
    #         print("Warning: 'split' attribute not set after super().__init__(). Cannot load data.")
    #         # Or load all data if split is None/all?
    #         self.loaded_data = self._load_data(None)


    #     # --- Scene Selection Logic (needs self.pairs from _load_data)---
    #     if hasattr(self, 'pairs'): # Ensure data was loaded
    #         if self.split is None or self.split == 'all':
    #             print("Using all scenes.")
    #         elif self.split == 'train':
    #             self.select_scene(('0015', '0022'), opposite=True)
    #         elif self.split == 'val':
    #             self.select_scene(('0015', '0022'))
    #         elif isinstance(self.split, (list, tuple)):
    #             print(f"Selecting specific scenes for split: {self.split}")
    #             self.select_scene(self.split)
    #         # else: # If split is handled by base, no need for error here maybe
    #         #      raise ValueError(f'Unsupported split value: {self.split}')
    #         print(f"MegaDepth {self.split or 'all'}: {self.get_stats()}")
    #     else:
    #         print("Warning: Data not loaded, skipping scene selection.")


    def _load_data(self, split):
        # Loads metadata into self.all_scenes, self.all_images, self.pairs
        meta_path = osp.join(self.ROOT, 'all_metadata.npz')
        if not osp.exists(meta_path):
             raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        try:
            with np.load(meta_path) as data:
                self.all_scenes = data['scenes']
                self.all_images = data['images']
                self.pairs = data['pairs']
            print(f"Loaded metadata for {len(self.all_scenes)} scenes, {len(self.all_images)} images, {len(self.pairs)} pairs.")
        except Exception as e:
             print(f"Error loading metadata from {meta_path}: {e}")
             raise e

    def __len__(self):
        return len(self.pairs)

    def get_stats(self):
        if not hasattr(self, 'pairs'): return "Pairs not loaded"
        return f'{len(self.pairs)} pairs from {len(self.all_scenes)} scenes'

    def select_scene(self, scene, *instances, opposite=False):
        # (Select scene implementation - kept brief for clarity)
        # ... Ensure this correctly filters self.pairs ...

        # === DEBUG START ===
        # print(f"\n[DEBUG select_scene] Called with scene={scene}, instances={instances}, opposite={opposite}")
        # if not hasattr(self, 'all_scenes') or self.all_scenes is None:
        #     print("[DEBUG select_scene] ERROR: self.all_scenes is not available!")
        #     raise ValueError("Cannot select scene, all_scenes not loaded.")
        # print(f"[DEBUG select_scene] self.all_scenes[:10]: {self.all_scenes[:10]}") # Print first few loaded scenes
        # === DEBUG END ===

        scenes = (scene,) if isinstance(scene, str) else tuple(scene)
        scene_mask = np.array([any(s.startswith(sc + ' ') or s == sc for sc in scenes) for s in self.all_scenes], dtype=bool)
        scene_indices = np.where(scene_mask)[0]
        if len(scene_indices) == 0: raise ValueError('no scene found')
        valid = np.in1d(self.pairs['scene_id'], scene_indices)
        if instances:
            instance_mask = np.array([any(i.startswith(inst) for inst in instances) for i in self.all_images])
            image_indices = np.where(instance_mask)[0]
            if len(image_indices) == 0: raise ValueError('no instance found')
            im1_match = np.in1d(self.pairs['im1_id'], image_indices)
            im2_match = np.in1d(self.pairs['im2_id'], image_indices)
            if len(instances) == 2: valid &= (im1_match & im2_match)
            else: valid &= (im1_match | im2_match)
        if opposite: valid = ~valid
        if not valid.any(): raise ValueError("No valid pairs found after filtering.")
        self.pairs = self.pairs[valid]
        print(f"Selected {valid.sum()} pairs.")


    def _generate_correspondences(self, view1_np, view2_np, relative_pose_B_A_gt_np, num_pts, device):
        """Generates correspondences. Receives NUMPY, calculates with Tensors, returns NUMPY."""
        try:
            # Convert necessary inputs to Tensors ONCE
            depth_A_t = torch.from_numpy(view1_np['depthmap']).float().to(device)
            K_A_t = torch.from_numpy(view1_np['camera_intrinsics']).float().to(device)
            K_B_t = torch.from_numpy(view2_np['camera_intrinsics']).float().to(device)
            pose_B_A_gt_t = torch.from_numpy(ensure_4x4(relative_pose_B_A_gt_np)).float().to(device)
            K_A_inv_t = torch.inverse(K_A_t)
            H_B, W_B = view2_np['img'].shape[:2]
            H_A, W_A = view1_np['depthmap'].shape[:2]
        except Exception as e:
            print(f"Error preparing data for correspondence generation: {e}")
            return None, None # Return None for both arrays

        # Calculation using Tensors (as implemented before)
        valid_depth_mask_A = depth_A_t > 1e-4
        valid_pixels_v, valid_pixels_u = torch.where(valid_depth_mask_A)
        num_valid_pixels = len(valid_pixels_v)
        if num_valid_pixels == 0: return None, None

        num_to_sample = min(num_pts, num_valid_pixels)
        sample_indices = torch.randperm(num_valid_pixels, device=device)[:num_to_sample]
        sampled_v=valid_pixels_v[sample_indices]; sampled_u=valid_pixels_u[sample_indices]
        p_A_uv = torch.stack([sampled_u, sampled_v], dim=-1).float()
        d_A = depth_A_t[sampled_v, sampled_u]

        P_A = unproject_pixels(p_A_uv.unsqueeze(0), K_A_inv_t.unsqueeze(0), d_A.unsqueeze(0)).squeeze(0)
        P_B_gt = geotrf(pose_B_A_gt_t.unsqueeze(0), P_A.unsqueeze(0)).squeeze(0)
        p_B_proj, valid_proj_mask = project_points(P_B_gt.unsqueeze(0), K_B_t.unsqueeze(0))
        p_B_proj = p_B_proj.squeeze(0); valid_proj_mask = valid_proj_mask.squeeze(0)

        u_B, v_B = p_B_proj[:, 0], p_B_proj[:, 1]
        boundary_mask = (u_B >= 0) & (u_B < W_B - 1) & (v_B >= 0) & (v_B < H_B - 1)
        depth_consistency_mask = P_B_gt[:, 2] > 1e-4 # Simplified check

        final_valid_mask = valid_proj_mask & boundary_mask & depth_consistency_mask
        num_found = final_valid_mask.sum().item()
        final_valid_indices = torch.where(final_valid_mask)[0]

        if num_found == 0: return None, None

        p_A_corres = p_A_uv[final_valid_indices] # Tensor (N_found, 2)
        # Create the boolean output mask (full size N_pts)
        valid_mask_out = torch.zeros(num_to_sample, dtype=torch.bool, device=device)
        valid_mask_out[final_valid_indices] = True

        # Convert coordinates based on type and pad
        if self.corres_coord_type == 'long': p_A_corres_typed = torch.round(p_A_corres).long()
        else: p_A_corres_typed = p_A_corres.float()

        if num_found < num_pts:
            pad_width = num_pts - num_found
            pad_val = -1 if self.corres_coord_type == 'long' else -1.0
            p_A_corres_padded = F.pad(p_A_corres_typed, (0, 0, 0, pad_width), value=pad_val)
            valid_mask_padded = F.pad(valid_mask_out, (0, pad_width), value=False)
        else:
             p_A_corres_padded = p_A_corres_typed
             valid_mask_padded = valid_mask_out

        # Return NUMPY arrays
        return p_A_corres_padded.cpu().numpy(), valid_mask_padded.cpu().numpy()


    # def _get_views(self, pair_idx, resolution, rng):
    #     """ Overrides BaseStereoViewDataset._get_views. Returns list of dicts with NUMPY arrays."""
    #     # --- Load data (simplified loop) ---
    #     scene_id, im1_id, im2_id, _ = self.pairs[pair_idx]
    #     scene, subscene = self.all_scenes[scene_id].split()
    #     seq_path = osp.join(self.ROOT, scene, subscene)
    #     views_np = []
    #     for i, im_id in enumerate([im1_id, im2_id]):
    #         img_name = self.all_images[im_id]
    #         try:
    #             # ... (Load image_np, depthmap_np, intrinsics_np, absolute_pose_np) ...
    #             image_np = imread_cv2(osp.join(seq_path, img_name + '.jpg'))
    #             if image_np is None: raise FileNotFoundError("Image")
    #             depthmap_np = imread_cv2(osp.join(seq_path, img_name + ".exr"), cv2.IMREAD_UNCHANGED)
    #             if depthmap_np is None: raise FileNotFoundError("Depthmap")
    #             if depthmap_np.ndim == 3: depthmap_np = depthmap_np[..., 0]
    #             depthmap_np = depthmap_np.astype(np.float32); depthmap_np[~np.isfinite(depthmap_np)] = 0.0
    #             camera_params = np.load(osp.join(seq_path, img_name + ".npz"))
    #             intrinsics_np = np.float32(camera_params['intrinsics'])
    #             absolute_pose_np = np.float32(camera_params['cam2world'])

    #             # Apply crop/resize using base class method (expects PIL, returns PIL+np)
    #             image_pil = PIL.Image.fromarray(image_np)
    #             image_processed_pil, depthmap_processed_np, intrinsics_processed_np = \
    #                 self._crop_resize_if_necessary(image_pil, depthmap_np, intrinsics_np, resolution, rng, info=(seq_path, img_name))
    #             image_processed_np = np.array(image_processed_pil) # Back to Numpy

    #             views_np.append(dict(
    #                 img=image_processed_np, depthmap=depthmap_processed_np,
    #                 camera_intrinsics=intrinsics_processed_np,
    #                 camera_pose_absolute=absolute_pose_np, # Keep original abs pose
    #                 dataset='MegaDepth', label=osp.relpath(seq_path, self.ROOT), instance=img_name
    #             ))
    #         except Exception as e:
    #             print(f"ERROR loading/processing view {i+1} ({img_name}) for pair {pair_idx}: {type(e).__name__} - {e}")
    #             return None

    #     if len(views_np) != 2: return None
    #     view1_np, view2_np = views_np

    #     # --- Compute GT Relative Pose ---
    #     try:
    #         # Use numpy ensure_4x4 and torch inv/matmul
    #         pose_A_world_t = torch.from_numpy(ensure_4x4(view1_np['camera_pose_absolute']))
    #         pose_B_world_t = torch.from_numpy(ensure_4x4(view2_np['camera_pose_absolute']))
    #         relative_pose_B_A_gt_t = inv(pose_A_world_t) @ pose_B_world_t
    #         relative_pose_A_B_gt_t = inv(relative_pose_B_A_gt_t)

    #         # Store as numpy
    #         view1_np['camera_pose_relative_to_2'] = relative_pose_A_B_gt_t.numpy().astype(np.float32)
    #         view2_np['camera_pose_relative_to_1'] = relative_pose_B_A_gt_t.numpy().astype(np.float32)
    #     except Exception as e:
    #         print(f"Error calculating relative pose for pair {pair_idx}: {e}")
    #         return None

    #     # --- Generate GT Correspondences ---
    #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #     # Pass numpy arrays, function handles internal conversion and returns numpy
    #     p_A_corres_np, valid_mask_np = self._generate_correspondences(
    #          view1_np, view2_np, view2_np['camera_pose_relative_to_1'],
    #          self.num_correspondences, device
    #     )

    #     if p_A_corres_np is None:
    #          print(f"Failed to generate correspondences for pair {pair_idx}.")
    #          return None

    #     # Store numpy results
    #     view1_np['corres'] = p_A_corres_np
    #     view1_np['valid_corres'] = valid_mask_np

    #     return views_np # List of dicts with NumPy arrays
    # Inside class MegaDepth:

# ... (keep __init__, _load_data, __len__, get_stats, select_scene, _generate_correspondences as before) ...

    def _get_views(self, pair_idx, resolution, rng):
        """ Overrides BaseStereoViewDataset._get_views. Returns list of dicts with NUMPY arrays
            and SYMMETRIC keys.
        """
        # --- Load data (simplified loop) ---
        scene_id, im1_id, im2_id, _ = self.pairs[pair_idx]
        scene, subscene = self.all_scenes[scene_id].split()
        seq_path = osp.join(self.ROOT, scene, subscene)
        views_np = []
        view_load_success = [False, False] # Track success for each view

        for i, im_id in enumerate([im1_id, im2_id]):
            img_name = self.all_images[im_id]
            #try:
            # Load image, depth, intrinsics, absolute_pose
            image_np = imread_cv2(osp.join(seq_path, img_name + '.jpg'))
            if image_np is None: raise FileNotFoundError(f"Image not found: {img_name}.jpg")
            depthmap_np = imread_cv2(osp.join(seq_path, img_name + ".exr"), cv2.IMREAD_UNCHANGED)
            if depthmap_np is None: raise FileNotFoundError(f"Depthmap not found: {img_name}.exr")
            if depthmap_np.ndim == 3: depthmap_np = depthmap_np[..., 0] # Keep only one channel if needed
            depthmap_np = depthmap_np.astype(np.float32)
            # Replace non-finite depths with 0 or a specific invalid value if needed by downstream code
            depthmap_np[~np.isfinite(depthmap_np)] = 0.0

            camera_params = np.load(osp.join(seq_path, img_name + ".npz"))
            intrinsics_np = np.float32(camera_params['intrinsics'])
            absolute_pose_np = np.float32(camera_params['cam2world'])

            # Validate intrinsics and pose before cropping
            if not np.all(np.isfinite(intrinsics_np)): raise ValueError("Non-finite intrinsics loaded.")
            if not np.all(np.isfinite(absolute_pose_np)): raise ValueError("Non-finite absolute pose loaded.")

            # Apply crop/resize using base class method (expects PIL, returns PIL+np)
            image_pil = PIL.Image.fromarray(image_np)
            image_processed_pil, depthmap_processed_np, intrinsics_processed_np = \
                self._crop_resize_if_necessary(image_pil, depthmap_np, intrinsics_np, resolution, rng, info=f"{scene}/{subscene}/{img_name}")
            image_processed_np = np.array(image_processed_pil) # Back to Numpy

            # Final check after processing
            if not np.all(np.isfinite(intrinsics_processed_np)): raise ValueError("Non-finite intrinsics after processing.")
            if not np.all(np.isfinite(depthmap_processed_np)): raise ValueError("Non-finite depthmap after processing.")

            views_np.append(dict(
                img=image_processed_np, depthmap=depthmap_processed_np,
                camera_intrinsics=intrinsics_processed_np,
                camera_pose_absolute=absolute_pose_np, # Keep original abs pose
                dataset='MegaDepth', label=osp.relpath(seq_path, self.ROOT), instance=img_name
            ))
            view_load_success[i] = True # Mark this view as successfully loaded/processed

            # except Exception as e:
            #     print(f"ERROR loading/processing view {i+1} ({img_name}) for pair {pair_idx}: {type(e).__name__} - {e}")
            #     # Add a placeholder dictionary if one view fails, to maintain list length
            #     views_np.append(None) # Append None to signal failure for this view

        # Check if both views were loaded successfully
        if not all(view_load_success):
             print(f"Failed to load/process at least one view for pair {pair_idx}. Returning None.")
             return None # Signal failure for the entire pair

        # If we reach here, both views are in views_np[0] and views_np[1]
        view1_np, view2_np = views_np

        # --- Compute GT Relative Pose ---
        relative_pose_A_B_gt_np = np.full((4, 4), np.nan, dtype=np.float32) # Initialize with NaN
        relative_pose_B_A_gt_np = np.full((4, 4), np.nan, dtype=np.float32) # Initialize with NaN
        try:
            pose_A_world_t = torch.from_numpy(ensure_4x4(view1_np['camera_pose_absolute']))
            pose_B_world_t = torch.from_numpy(ensure_4x4(view2_np['camera_pose_absolute']))

            # Additional checks before heavy computation
            if not torch.all(torch.isfinite(pose_A_world_t)) or not torch.all(torch.isfinite(pose_B_world_t)):
                raise ValueError("Non-finite absolute pose detected before relative pose calculation.")
            # Optional: Check determinant if inv might fail
            # if torch.abs(torch.linalg.det(pose_A_world_t)) < 1e-6:
            #    raise ValueError("Pose A is near singular.")

            pose_A_inv_t = inv(pose_A_world_t) # Use inv from geometry utils
            relative_pose_B_A_gt_t = pose_A_inv_t @ pose_B_world_t
            relative_pose_A_B_gt_t = inv(relative_pose_B_A_gt_t) # Use inv from geometry utils

            # Check if relative poses are finite before converting back
            if not torch.all(torch.isfinite(relative_pose_A_B_gt_t)) or not torch.all(torch.isfinite(relative_pose_B_A_gt_t)):
                 raise ValueError("Non-finite relative pose computed.")

            relative_pose_A_B_gt_np = relative_pose_A_B_gt_t.numpy().astype(np.float32)
            relative_pose_B_A_gt_np = relative_pose_B_A_gt_t.numpy().astype(np.float32)

        except Exception as e:
            print(f"Warning: Error calculating relative pose for pair {pair_idx}: {e}. Using NaN placeholders.")
            # Keep the NaN initializations if calculation fails

        # --- ADDED: Ensure symmetric keys for relative pose ---
        view1_np['camera_pose_relative_to_1'] = np.eye(4, dtype=np.float32) # Pose of 1 relative to 1 is identity
        view1_np['camera_pose_relative_to_2'] = relative_pose_A_B_gt_np # Pose of 1 relative to 2
        view2_np['camera_pose_relative_to_1'] = relative_pose_B_A_gt_np # Pose of 2 relative to 1
        view2_np['camera_pose_relative_to_2'] = np.eye(4, dtype=np.float32) # Pose of 2 relative to 2 is identity


        # --- Generate GT Correspondences ---
        # Initialize placeholder correspondence arrays
        corres_shape = (self.num_correspondences, 2)
        coord_fill = -1 if self.corres_coord_type == 'long' else -1.0
        dtype = np.int64 if self.corres_coord_type == 'long' else np.float32
        p_A_corres_np = np.full(corres_shape, coord_fill, dtype=dtype)
        valid_mask_np = np.zeros(self.num_correspondences, dtype=bool)

        # Only attempt generation if relative pose is valid
        if np.all(np.isfinite(relative_pose_B_A_gt_np)):
            try:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                # Pass numpy arrays, function handles internal conversion and returns numpy
                p_A_corres_np_gen, valid_mask_np_gen = self._generate_correspondences(
                     view1_np, view2_np, relative_pose_B_A_gt_np,
                     self.num_correspondences, device
                )

                if p_A_corres_np_gen is None:
                     print(f"Warning: Failed to generate correspondences for pair {pair_idx}. Using placeholders.")
                     # Keep placeholder initializations
                else:
                     p_A_corres_np = p_A_corres_np_gen
                     valid_mask_np = valid_mask_np_gen
            except Exception as corr_e:
                print(f"Warning: Error during correspondence generation for pair {pair_idx}: {corr_e}. Using placeholders.")
                # Keep placeholder initializations

        # --- ADDED: Ensure symmetric keys for correspondences ---
        view1_np['corres'] = p_A_corres_np
        view1_np['valid_corres'] = valid_mask_np
        # Add placeholder keys to view2 (same shape and type)
        view2_np['corres'] = np.full_like(p_A_corres_np, coord_fill)
        view2_np['valid_corres'] = np.zeros_like(valid_mask_np, dtype=bool)


        # --- Final check for essential keys before returning ---
        essential_keys = ['img', 'depthmap', 'camera_intrinsics', 'camera_pose_absolute',
                          'camera_pose_relative_to_1', 'camera_pose_relative_to_2', # Check symmetric pose keys
                          'corres', 'valid_corres'] # Check symmetric corres keys
        for i, v in enumerate([view1_np, view2_np]):
            for key in essential_keys:
                if key not in v:
                    # This should ideally not happen now, but good to keep
                    print(f"FATAL ERROR in _get_views: Essential key '{key}' missing from view {i} before returning for pair {pair_idx}.")
                    return None # Signal failure

        return views_np # List [view1_np, view2_np] with SYMMETRIC keys