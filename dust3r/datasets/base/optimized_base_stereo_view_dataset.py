# dust3r/datasets/base/base_stereo_view_dataset.py (Enhanced with selected MASt3R Augmentations)

import PIL
import PIL.Image # Keep both for safety?
import PIL.Image as Image # Keep both for safety?
import numpy as np
import torch
import cv2 # Ensure cv2 is imported
import os
import pprint
import traceback
import copy # Needed for aug_monocular

# --- Dependency Imports (Keep previous robust imports) ---
try:
    from dust3r.datasets.base.easy_dataset import EasyDataset
except ImportError as e:
    print(f"ERROR: Failed to import EasyDataset: {e}")
    raise
from dust3r.datasets.utils.transforms import ImgNorm
from dust3r.utils.geometry import inv, geotrf # Keep if needed elsewhere
try:
    from reloc3r.losses_helpers import unproject_pixels, ensure_4x4
except ImportError:
    print("Warning: Could not import helpers from reloc3r.losses_helpers. Define fallbacks if needed.")
    # Define fallbacks if necessary
    def unproject_pixels(*args, **kwargs): raise NotImplementedError
    def ensure_4x4(*args, **kwargs): raise NotImplementedError
try:
    import dust3r.datasets.utils.cropping as cropping
except ImportError:
    print("Warning: dust3r.datasets.utils.cropping not found. Cropping/Resizing will fail.")
    cropping = None

# --- Helper Functions ---

def is_good_type(key, v):
    """ returns (is_good, err_msg) - Checks NumPy and Torch types """
    if isinstance(v, (str, int, tuple, float)): return True, None
    # Added np.uint64 for potential track_labels compatibility if used later
    good_types = (np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_, np.uint64,
                  torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.bool)
    if isinstance(v, (np.ndarray, torch.Tensor)):
         if v.size == 0: return True, None # Allow empty
         if hasattr(v, 'dtype') and v.dtype not in good_types:
             if v.dtype == object: return True, None # Allow object arrays (use cautiously)
             return False, f"bad dtype {v.dtype} for key '{key}'"
         elif not hasattr(v, 'dtype'):
             return False, f"tensor/array lacks dtype for key '{key}'"
    elif isinstance(v, PIL.Image.Image): return True, None
    elif isinstance(v, (list, dict)): return True, None # Allow lists/dicts cautiously
    else:
        return False, f"unexpected type {type(v)} for key '{key}'"
    return True, None

def view_name(view, batch_index=None):
    # Keep robust version
    def sel(x): return x[batch_index] if batch_index not in (None, slice(None)) and isinstance(x, (list, tuple, np.ndarray, torch.Tensor)) and hasattr(x, '__len__') and len(x) > batch_index else x
    db = sel(view.get('dataset', 'UnknownDataset'))
    label = sel(view.get('label', 'UnknownLabel'))
    instance = sel(view.get('instance', 'UnknownInstance'))
    return f"{str(db)}/{str(label)}/{str(instance)}"

def create_pixel_grid(H, W, device):
    # Keep previous version
    H, W = int(H), int(W)
    if H <= 0 or W <= 0: print(f"Warning: Invalid dimensions for pixel grid H={H}, W={W}. Returning empty grid."); return torch.empty((0, 0, 2), dtype=torch.float32, device=device)
    coords_u = torch.arange(W, device=device, dtype=torch.float32); coords_v = torch.arange(H, device=device, dtype=torch.float32)
    try: grid_u, grid_v = torch.meshgrid(coords_u, coords_v, indexing='xy'); grid_uv = torch.stack([grid_u.T, grid_v.T], dim=-1)
    except RuntimeError as e: print(f"ERROR creating meshgrid with H={H}, W={W}: {e}"); raise
    return grid_uv

# --- MASt3R Helper Functions (Placed Outside Class) ---

def transpose_to_landscape(view, revert=False):
    """ Transposes necessary TENSORS/ARRAYS if the original image was portrait.
        Handles img, masks, depth, pts3d_cam (or pts3d), intrinsics, and correspondences.
        (Adopted from MASt3R, operates on Tensors/Arrays)
    """
    # <<< Use the MASt3R version provided previously, adapted to handle pts3d_cam if present >>>
    if 'true_shape' not in view: return
    if not isinstance(view['true_shape'], (np.ndarray, tuple, list, torch.Tensor)) or len(view['true_shape']) != 2:
        print(f"Warning: Skipping transpose in view {view_name(view)}, invalid 'true_shape': {view.get('true_shape', 'N/A')}")
        return

    try:
        shape_val = view['true_shape']
        if isinstance(shape_val, torch.Tensor): shape_val = shape_val.cpu().numpy()
        if not all(isinstance(x, (int, np.integer)) or str(x).isdigit() for x in shape_val): raise ValueError(f"Non-integer elements in true_shape {shape_val}")
        height, width = map(int, shape_val)
    except (ValueError, TypeError) as e:
        print(f"Warning: Could not convert true_shape {view['true_shape']} to integers in view {view_name(view)}: {e}. Skipping transpose.")
        return

    if width < height: # Original was portrait
        if revert: height, width = width, height

        print(f"DEBUG: Transposing view {view_name(view)} to landscape (Original: {height}x{width}).")

        # Define keys and expected dim swaps
        keys_to_transpose = {
            'img': (-1, -2),        # CHW -> CWH
            'depth': (-1, -2),      # HW -> WH
            'valid_mask': (-1, -2), # HW -> WH
            'sky_mask': (-1, -2),   # HW -> WH (if present)
            'pts3d_cam': (-3, -2),  # HWC -> WHC (User's key)
            'pts3d': (-3, -2),      # HWC -> WHC (MASt3R's key, handle if present)
        }
        expected_suffix_len = { # For shape validation
            'img': 3, 'depth': 2, 'valid_mask': 2, 'sky_mask': 2, 'pts3d_cam': 3, 'pts3d': 3
        }
        expected_shape_portrait = (height, width) # Base shape for comparison

        for key, axes_swap in keys_to_transpose.items():
            if key in view:
                val = view[key]
                if isinstance(val, (torch.Tensor, np.ndarray)):
                    actual_shape = val.shape
                    suffix_len = expected_suffix_len[key]
                    # Check if last dims match portrait shape
                    if len(actual_shape) >= suffix_len and actual_shape[-suffix_len : (-suffix_len+2) if suffix_len > 1 else None] == expected_shape_portrait[:suffix_len]:
                        print(f"  Transposing key '{key}' with shape {actual_shape}...")
                        try:
                            if isinstance(val, torch.Tensor): view[key] = val.transpose(*axes_swap)
                            else: view[key] = val.swapaxes(*axes_swap) # Numpy
                            print(f"    New shape: {view[key].shape}")
                        except Exception as e: print(f"    ERROR transposing key '{key}': {e}")
                    # else: print(f"    Skipping transpose for key '{key}', shape {actual_shape} mismatch expected portrait suffix {expected_shape_portrait[:suffix_len]}")

        # Transpose Intrinsics (assuming 3x3)
        if 'camera_intrinsics' in view:
             K = view['camera_intrinsics']
             is_tensor = isinstance(K, torch.Tensor)
             xp = torch if is_tensor else np
             if K.shape[-2:] == (3, 3):
                 print(f"  Transposing camera_intrinsics...")
                 try:
                     K_new = K.clone() if is_tensor else K.copy(); fx, fy = K[..., 0, 0], K[..., 1, 1]; cx, cy = K[..., 0, 2], K[..., 1, 2]
                     K_new[..., 0, 0], K_new[..., 1, 1] = fy, fx; K_new[..., 0, 2], K_new[..., 1, 2] = cy, cx
                     view['camera_intrinsics'] = K_new
                 except Exception as e: print(f"    ERROR transposing intrinsics: {e}")
             # else: print(f"  Warning: camera_intrinsics shape {K.shape} not suitable for 3x3 transpose.")

        # Transpose Correspondences (assuming N x 2)
        if 'corres' in view:
            corres = view['corres']
            if isinstance(corres, (torch.Tensor, np.ndarray)) and corres.ndim >= 2 and corres.shape[-1] == 2:
                print(f"  Transposing correspondences (swapping u/v)...")
                try: view['corres'] = corres[..., [1, 0]]
                except Exception as e: print(f"    ERROR transposing correspondences: {e}")
            # else: print(f"  Warning: 'corres' shape {getattr(corres,'shape','N/A')} not suitable for u/v transpose.")


def rotate_90(views, k=1):
    """ Rotates views (list of tensor dicts) by k*90 degrees.
        Handles Tensors for img, depth, masks, pts3d_cam, intrinsics, corres.
        (Adapted from MASt3R for Tensor inputs)
    """
    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        print("Warning: scipy not found. rotate_90 augmentation will not work.")
        return

    if k % 4 == 0: return

    k = k % 4 # Normalize k to 0, 1, 2, 3
    print(f"DEBUG: Applying rotate_90 (k={k})...")

    # Rotation matrix for camera pose (rotation around camera Z)
    RT = torch.eye(4, dtype=torch.float32) # Use torch tensor
    rot_mat = torch.from_numpy(Rotation.from_euler('z', 90 * k, degrees=True).as_matrix().astype(np.float32))
    RT[:3, :3] = rot_mat

    for i, view in enumerate(views):
        print(f"  Rotating view {i}...")
        # Get current H, W from image tensor
        if 'img' not in view or not isinstance(view['img'], torch.Tensor):
            print(f"    Warning: Skipping rotation for view {i} - missing 'img' tensor.")
            continue
        img_tensor = view['img']
        C, H, W = img_tensor.shape # Get shape CHW

        # Rotate image-like tensors (CHW or HW)
        keys_to_rotate = ['img', 'depth', 'valid_mask', 'sky_mask', 'pts3d_cam'] # User's keys
        for key in keys_to_rotate:
            if key in view and isinstance(view[key], torch.Tensor):
                val = view[key]
                print(f"    Rotating key '{key}' with shape {val.shape}...")
                try:
                    if key == 'pts3d_cam' and val.ndim >= 3: # HWC
                        view[key] = torch.rot90(val, k=k, dims=(-3, -2)) # Rotate H, W dims
                    elif val.ndim >= 2: # CHW or HW
                        view[key] = torch.rot90(val, k=k, dims=(-2, -1)) # Rotate H, W dims
                    print(f"      New shape: {view[key].shape}")
                except Exception as e: print(f"      ERROR rotating key '{key}': {e}")

        # Update camera pose
        if 'camera_pose' in view and isinstance(view['camera_pose'], torch.Tensor):
             print(f"    Updating camera_pose...")
             try: view['camera_pose'] = view['camera_pose'] @ RT.to(view['camera_pose'].device)
             except Exception as e: print(f"      ERROR updating camera_pose: {e}")

        # Update camera intrinsics
        if 'camera_intrinsics' in view and isinstance(view['camera_intrinsics'], torch.Tensor):
            print(f"    Updating camera_intrinsics...")
            K = view['camera_intrinsics']
            if K.shape[-2:] == (3,3):
                try:
                    K_new = K.clone()
                    # Principal point transformation
                    cx, cy = K[..., 0, 2], K[..., 1, 2]
                    if k == 1: new_cx, new_cy = cy, W - 1 - cx
                    elif k == 2: new_cx, new_cy = W - 1 - cx, H - 1 - cy
                    elif k == 3: new_cx, new_cy = H - 1 - cy, cx
                    else: new_cx, new_cy = cx, cy
                    K_new[..., 0, 2] = new_cx
                    K_new[..., 1, 2] = new_cy
                    # Swap fx, fy if rotated by 90 or 270
                    if k % 2 == 1:
                        fx_old, fy_old = K_new[..., 0, 0], K_new[..., 1, 1]
                        K_new[..., 0, 0], K_new[..., 1, 1] = fy_old, fx_old
                    view['camera_intrinsics'] = K_new
                except Exception as e: print(f"      ERROR updating intrinsics: {e}")
            # else: print(f"    Skipping intrinsics update, shape not 3x3: {K.shape}")

        # Update correspondences
        if 'corres' in view and isinstance(view['corres'], torch.Tensor):
             print(f"    Updating correspondences...")
             corres = view['corres']
             if corres.ndim >= 2 and corres.shape[-1] == 2:
                 try:
                     u, v = corres[..., 0], corres[..., 1]
                     if k == 1: new_u, new_v = v, W - 1 - u
                     elif k == 2: new_u, new_v = W - 1 - u, H - 1 - v
                     elif k == 3: new_u, new_v = H - 1 - v, u
                     else: new_u, new_v = u, v
                     # Handle long vs float type based on original dtype
                     view['corres'] = torch.stack([new_u, new_v], dim=-1).round().to(corres.dtype)
                 except Exception as e: print(f"      ERROR updating correspondences: {e}")
             # else: print(f"    Skipping corres update, shape not N x 2: {corres.shape}")

        # Update true_shape (now that we have H, W)
        if 'true_shape' in view:
            if k % 2 == 1: # Swapped dimensions
                view['true_shape'] = np.int32((W, H)) # Store WH
            else: # Kept original dimensions
                 view['true_shape'] = np.int32((H, W)) # Store HW

# === BaseStereoViewDataset Class (Enhanced Version) ===
class BaseStereoViewDataset (EasyDataset):
    """ Base Class with MASt3R's _crop_resize_if_necessary and selected augmentations.
        Keeps the original __getitem__ structure where subclass provides processed views.
    """
    def __init__(self, *,
                 split=None,
                 resolution=None,
                 transform=ImgNorm,
                 aug_crop=0, # Kept for compatibility, used by DUSt3R's _crop_resize
                 seed=None,
                 load_gt_pts3d=True,
                 corres_coord_type='long',
                 aug_portrait_or_landscape=True,
                 # --- Added MASt3R Augmentation Params ---
                 aug_swap=False,
                 aug_monocular=False, # Use float (0.0-1.0) for probability, or bool
                 aug_rot90=False, # Use bool or 'same', 'diff'
                 **kwargs):
        print(f"DEBUG: Enhanced BaseStereoViewDataset Init: split={split}, resolution={resolution}, aug_crop={aug_crop}, seed={seed}, load_gt_pts3d={load_gt_pts3d}")
        print(f"  MASt3R Augs: swap={aug_swap}, mono={aug_monocular}, rot90={aug_rot90}, port/land={aug_portrait_or_landscape}")
        self.num_views = 2
        self.split = split
        self._set_resolutions(resolution) # Uses own _set_resolutions

        if isinstance(transform, type): self.transform = transform()
        elif callable(transform): self.transform = transform
        elif isinstance(transform, str):
            try: self.transform = eval(transform)()
            except Exception as e: raise ValueError(f"Could not instantiate transform from string '{transform}'") from e
        else: raise TypeError(f"Unsupported transform type: {type(transform)}")

        self.aug_crop = aug_crop # Store original aug_crop (maybe used by subclass?)
        self.seed = seed if seed is not None else 0
        self.load_gt_pts3d = load_gt_pts3d
        self.corres_coord_type = kwargs.get('corres_coord_type', corres_coord_type)
        self.aug_portrait_or_landscape = aug_portrait_or_landscape

        # --- Store MASt3R Augmentation Flags ---
        self.aug_swap = aug_swap
        self.aug_monocular = aug_monocular
        self.aug_rot90 = aug_rot90

        print(f"DEBUG: Enhanced BaseStereoViewDataset Init finished.")

    # <<< --- Add _swap_view_aug method --- >>>
    def _swap_view_aug(self, views):
        """ Randomly swaps view1 and view2 in the list IN PLACE. """
        # Check instance attribute `self.aug_swap`
        if self.aug_swap and hasattr(self, '_rng') and self._rng.random() < 0.5:
            print("DEBUG: Applying aug_swap.")
            views.reverse() # Operates on the list

    # --- Keep __len__, get_stats, __repr__ from previous version ---
    def __len__(self):
        if hasattr(self, 'pairs') and self.pairs is not None: return len(self.pairs)
        if hasattr(self, 'scenes') and self.scenes is not None: return len(self.scenes)
        if hasattr(self, 'dataset') and hasattr(self.dataset, '__len__'): return len(self.dataset)
        print("Warning: Could not determine dataset length. Returning 0."); return 0
    def get_stats(self):
        try: length = len(self); except: length = 'N/A'; return f"{length} items"
    def __repr__(self):
        resolutions_str = '['+';'.join(f'{w}x{h}' for w, h in self._resolutions)+']' if hasattr(self, '_resolutions') and self._resolutions else 'N/A'
        transform_name = self.transform.__class__.__name__ if self.transform else 'None'
        # Add aug flags to repr
        aug_str = f"augs=[swap={self.aug_swap}, mono={self.aug_monocular}, rot90={self.aug_rot90}]"
        return f"""{type(self).__name__}({self.get_stats()}, split={self.split}, seed={self.seed}, resolutions={resolutions_str}, transform={transform_name}, {aug_str})"""

    # --- Keep _get_views, get_rng_seed, _set_resolutions, _crop_resize_if_necessary ---
    #     (Using the MASt3R version of _crop_resize_if_necessary)
    def _get_views(self, idx, resolution, rng):
        raise NotImplementedError("Subclasses must implement _get_views to load raw data.")
    def get_rng_seed(self, idx):
        base_idx = idx[0] if isinstance(idx, tuple) else idx
        try: base_idx = int(base_idx); except (ValueError, TypeError): print(f"Warning: Invalid base index {base_idx} for RNG seed. Using 0."); base_idx = 0
        current_seed = self.seed if isinstance(self.seed, int) else 0; return current_seed + base_idx
    def _set_resolutions(self, resolutions):
        if resolutions is None: self._resolutions = []; print("Warning: Dataset resolution is None."); return
        if not isinstance(resolutions, list): resolutions = [resolutions]
        self._resolutions = []
        for res in resolutions:
            if isinstance(res, int): width = height = res
            else: width, height = res
            if not (isinstance(width, int) and isinstance(height, int)): raise TypeError("Resolution must be int or tuple/list of ints")
            self._resolutions.append((width, height))
    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        # --- Keep the MASt3R version ---
        if not isinstance(image, PIL.Image.Image):
            try: image = PIL.Image.fromarray(image)
            except Exception as e: print(f"ERROR converting input image to PIL for view {info}: {e}. Skipping crop/resize."); return image, depthmap, intrinsics
        if cropping is None: print(f"Warning: Cropping utils not imported. Skipping crop/resize for view {info}."); return image, depthmap, intrinsics
        W, H = image.size; target_w_req, target_h_req = resolution; final_resolution = resolution
        if self.aug_portrait_or_landscape:
            if H > 1.1 * W and target_w_req > target_h_req: final_resolution = resolution[::-1]
            elif W > 1.1 * H and target_h_req > target_w_req: final_resolution = resolution
            elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
                if rng is not None and rng.integers(2): final_resolution = resolution[::-1]
        target_resolution_np = np.array(final_resolution)
        try: image_r, depthmap_r, intrinsics_r = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution_np)
        except Exception as e: print(f"    Error Crop/Resize [MASt3R]: Rescaling failed: {e}. Returning original."); return image, depthmap, intrinsics
        offset_factor = 0.5
        try:
             if not (final_resolution[0] > 0 and final_resolution[1] > 0): raise ValueError(f"Final resolution {final_resolution} invalid.")
             intrinsics_final = cropping.camera_matrix_of_crop(intrinsics_r, image_r.size, final_resolution, offset_factor=offset_factor)
             crop_bbox_final = cropping.bbox_from_intrinsics_in_out(intrinsics_r, intrinsics_final, final_resolution)
             if not (crop_bbox_final[0] < crop_bbox_final[2] and crop_bbox_final[1] < crop_bbox_final[3]): print(f"    Warning Crop/Resize [MASt3R]: Final crop bbox {crop_bbox_final} invalid."); image_f, depthmap_f, intrinsics_f = image_r, depthmap_r, intrinsics_r
             else: image_f, depthmap_f, intrinsics_f = cropping.crop_image_depthmap(image_r, depthmap_r, intrinsics_r, crop_bbox_final)
        except Exception as e: print(f"    Error Crop/Resize [MASt3R]: Final cropping failed: {e}."); traceback.print_exc(); image_f, depthmap_f, intrinsics_f = image_r, depthmap_r, intrinsics_r
        if image_f.size != final_resolution: print(f"  Warning Crop/Resize [MASt3R]: Final image size {image_f.size} != target {final_resolution}.")
        return image_f, depthmap_f, intrinsics_f


    def __getitem__(self, idx):
        # --- Keep the main structure from the user's enhanced version ---
        # --- 1. Parse Index ---
        try:
            if isinstance(idx, tuple): real_idx, ar_idx = map(int, idx)
            else: real_idx, ar_idx = int(idx), 0
        except (ValueError, TypeError, IndexError): raise IndexError(f"Invalid index format: {idx}")
        print(f"\n--- Entering Enhanced __getitem__ for index: {idx} (Real: {real_idx}, AR: {ar_idx}) ---")

        # --- 2. Validate Resolutions and AR Index ---
        if not hasattr(self, '_resolutions') or not self._resolutions: raise RuntimeError("Dataset resolutions not set.")
        if ar_idx >= len(self._resolutions): print(f"Warning: ar_idx {ar_idx} out of bounds. Using 0."); ar_idx = 0
        resolution = self._resolutions[ar_idx]

        # --- 3. Setup RNG ---
        seed = self.get_rng_seed(real_idx); print(f"  DEBUG: RNG Seed used: {seed}")
        try: self._rng = np.random.default_rng(seed=seed)
        except Exception as rng_e: raise RuntimeError(f"Failed to initialize RNG with seed {seed}") from rng_e

        # --- 4. Call Subclass's _get_views ---
        #    (Subclass _get_views is expected to handle crop/resize and return processed NumPy views)
        views_np = None; get_views_error = None
        try: views_np = self._get_views(real_idx, resolution, self._rng)
        except NotImplementedError: raise
        except Exception as e: print(f"  ERROR: _get_views failed for index {real_idx}: {e}"); traceback.print_exc(); get_views_error = e

        # --- 5. Handle _get_views Failure & Fallback ---
        #    (Keep previous robust fallback logic)
        if views_np is None or not isinstance(views_np, (list, tuple)) or len(views_np) != self.num_views or any(v is None for v in views_np):
             print(f"  WARNING: _get_views returned invalid/failed for index {real_idx}. Attempting fallback."); # ... (rest of fallback logic) ...
             if real_idx == 0: raise RuntimeError(f"FATAL: Cannot load fallback index 0 (_get_views failed). Root cause: {get_views_error}")
             try: return self.__getitem__((0, ar_idx))
             except Exception as fallback_e: raise RuntimeError(f"Fallback failed for index {idx}.") from fallback_e

        # --- 6. Convert to Tensors ---
        processed_views_t = [] # This will be the list of tensor dicts
        print(f"  DEBUG: Processing {self.num_views} views for index {real_idx} (Converting to Tensors)...")
        for v_idx, view_np_data in enumerate(views_np):
            instance_info_str = f"view {v_idx}, index {real_idx}"
            if view_np_data is None: raise ValueError(f"View {v_idx} is None after _get_views for index {real_idx}.")
            view_t_data = {'idx': (real_idx, ar_idx, v_idx)}
            try:
                # --- Start Conversion Logic (same as previous version) ---
                for key, value in view_np_data.items():
                    # Check type before processing
                    is_ok, msg = is_good_type(key, value)
                    if not is_ok and not isinstance(value, PIL.Image.Image): print(f"      Warning: Bad data type: {msg} for key '{key}'. Skipping."); continue

                    if isinstance(value, np.ndarray):
                        if key == 'img': value = PIL.Image.fromarray(value) # Ensure PIL before transform
                        elif key in ('depth', 'depthmap'): view_t_data['depth'] = torch.from_numpy(value.astype(np.float32)).float(); continue
                        elif key == 'camera_intrinsics' or key.startswith('camera_pose'): view_t_data[key] = torch.from_numpy(value.astype(np.float32)).float(); continue
                        elif key == 'corres': view_t_data[key] = torch.from_numpy(value).long() if self.corres_coord_type == 'long' else torch.from_numpy(value).float(); continue
                        elif key == 'valid_corres': view_t_data[key] = torch.from_numpy(value).bool(); continue
                        elif key == 'true_shape': view_t_data[key] = np.array(value, dtype=np.int32); continue # Keep as numpy
                        elif key == 'valid_mask': view_t_data[key] = torch.from_numpy(value).bool(); continue # Convert valid_mask
                        # Convert other simple numpy types
                        elif hasattr(value, 'dtype') and value.dtype in (np.float32, np.float64, np.int32, np.int64, np.bool_): view_t_data[key] = torch.from_numpy(value)
                        # else: print(f"        Skipping unhandled np array key '{key}'") # Skip others

                    if isinstance(value, PIL.Image.Image):
                        if key == 'img':
                            orig_h, orig_w = value.height, value.width
                            if 'true_shape' not in view_t_data: view_t_data['true_shape'] = np.array([orig_h, orig_w], dtype=np.int32)
                            view_t_data['img'] = self.transform(value) # Apply transform -> Tensor
                        else: view_t_data[key] = value # Keep other PIL
                    elif isinstance(value, torch.Tensor): view_t_data[key] = value # Keep existing tensors
                    elif isinstance(value, (str, int, float, bool, list, tuple, dict)): view_t_data[key] = value # Keep basic python types
                    # else: print(f"      Warning: Unhandled data type {type(value)} for key '{key}'. Skipping.")
                # --- End Conversion Logic ---

                # <<< --- ADDED: Calculate sky_mask from depth tensor --- >>>
                if 'depth' in view_t_data:
                    view_t_data['sky_mask'] = (view_t_data['depth'] < 0) # Create boolean tensor
                else:
                     print(f"    Warning: Cannot create sky_mask for view {v_idx}, 'depth' tensor missing.")
                     # Create placeholder if needed downstream? Or assume depth always exists?
                     # Let's assume depth should exist if sky_mask is needed.

                processed_views_t.append(view_t_data)

            except Exception as convert_e: raise RuntimeError(f"Failed during data conversion for {instance_info_str}") from convert_e

        # --- 7. Apply MASt3R Augmentations (on the list of tensor dicts) ---
        print(f"  DEBUG: Applying MASt3R augmentations...")
        try:
            self._swap_view_aug(processed_views_t) # Apply swap augmentation

            if self.aug_monocular: # Handle float or bool
                prob = self.aug_monocular if isinstance(self.aug_monocular, float) else 0.5 # Default prob if True
                if self._rng.random() < prob:
                    print("DEBUG: Applying aug_monocular.")
                    processed_views_t = [copy.deepcopy(processed_views_t[0]) for _ in range(len(processed_views_t))]

            # Apply rotation augmentation
            if self.aug_rot90:
                if self.aug_rot90 == 'same': rotate_90(processed_views_t, k=self._rng.choice(4))
                elif self.aug_rot90 == 'diff':
                    rotate_90(processed_views_t[:1], k=self._rng.choice(4)); rotate_90(processed_views_t[1:], k=self._rng.choice(4))
                elif self.aug_rot90 is True: rotate_90(processed_views_t, k=self._rng.choice(4)) # Default to same if True
                else: raise ValueError(f'Bad value for aug_rot90: {self.aug_rot90}')

        except Exception as aug_e:
             print(f"ERROR during MASt3R augmentation: {aug_e}")
             traceback.print_exc() # Continue without augmentation? Or raise? Let's continue.


        # --- 8. Check Required Tensors ---
        print(f"  DEBUG: Checking required tensors post-conversion/augmentation...")
        for i, view_t in enumerate(processed_views_t):
            # Check essential keys AFTER augmentation
            if 'img' not in view_t or not isinstance(view_t['img'], torch.Tensor): raise ValueError(f"Missing 'img' tensor after processing for view {i}.")
            # Check other keys required by your loss/model
            if self.load_gt_pts3d: # Only check if needed
                 if 'depth' not in view_t or not isinstance(view_t['depth'], torch.Tensor): raise ValueError(f"Missing 'depth' tensor (needed for pts3d) for view {i}.")
                 if 'camera_intrinsics' not in view_t or not isinstance(view_t['camera_intrinsics'], torch.Tensor): raise ValueError(f"Missing 'camera_intrinsics' tensor (needed for pts3d) for view {i}.")


        # --- 9. Compute pts3d_cam ---
        #    (Keep previous logic, computes based on potentially augmented views)
        if self.load_gt_pts3d:
            print(f"  DEBUG: Computing pts3d_cam for index {real_idx} (post-augmentation)...")
            for v_idx, view_t_data in enumerate(processed_views_t):
                info = f"view {v_idx}, index {real_idx}"; device = view_t_data['img'].device
                try:
                    if 'depth' not in view_t_data or 'camera_intrinsics' not in view_t_data:
                         print(f"      Skipping pts3d_cam for {info}: Missing depth or intrinsics."); continue
                    h, w = view_t_data['img'].shape[-2:]
                    K_3x3 = ensure_4x4(view_t_data['camera_intrinsics'])[:3,:3]
                    det = torch.linalg.det(K_3x3)
                    if torch.any(torch.abs(det) < 1e-9): print(f"      WARNING: Small determinant for intrinsics in {info}."); # Continue cautiously
                    K_inv = torch.inverse(K_3x3)
                    grid_uv = create_pixel_grid(h, w, device).view(-1, 2)
                    depth_flat = view_t_data['depth'].view(-1)
                    valid_depth_mask_flat = (depth_flat > 1e-4) & torch.isfinite(depth_flat)
                    pts3d_cam_flat = torch.zeros(h*w, 3, device=device, dtype=torch.float32)
                    valid_mask_flat = torch.zeros(h*w, dtype=torch.bool, device=device)
                    if valid_depth_mask_flat.any():
                         valid_indices = torch.where(valid_depth_mask_flat)[0]
                         pts3d_cam_valid = unproject_pixels(grid_uv[valid_indices].unsqueeze(0), K_inv.unsqueeze(0), depth_flat[valid_indices].unsqueeze(0)).squeeze(0)
                         finite_mask_valid = torch.isfinite(pts3d_cam_valid).all(dim=-1)
                         valid_and_finite_indices = valid_indices[finite_mask_valid]
                         if valid_and_finite_indices.numel() > 0:
                             pts3d_cam_flat[valid_and_finite_indices] = pts3d_cam_valid[finite_mask_valid]
                             valid_mask_flat[valid_and_finite_indices] = True
                    view_t_data['pts3d_cam'] = pts3d_cam_flat.view(h, w, 3)
                    # Overwrite valid_mask with the one computed from pts3d_cam
                    view_t_data['valid_mask'] = valid_mask_flat.view(h, w)
                    print(f"      DEBUG: pts3d_cam calculated for {info}. Valid points: {view_t_data['valid_mask'].sum().item()}")
                except Exception as pts3d_e:
                     print(f"    ERROR: Unexpected error during pts3d_cam for {info}: {pts3d_e}"); traceback.print_exc()
                     # Add placeholders if calculation fails
                     h_err, w_err = view_t_data.get('depth', view_t_data['img'][0]).shape[-2:] # Get shape
                     view_t_data['pts3d_cam'] = torch.zeros((h_err, w_err, 3), dtype=torch.float32, device=device)
                     view_t_data['valid_mask'] = torch.zeros((h_err, w_err), dtype=torch.bool, device=device)

        # --- 10. Final Transpose to Landscape ---
        print(f"  DEBUG: Applying final transpose_to_landscape...")
        for v_idx, view_t_data in enumerate(processed_views_t):
             info = f"view {v_idx}, index {real_idx}"
             try: transpose_to_landscape(view_t_data) # Use enhanced version
             except Exception as transpose_e: raise RuntimeError(f"Failed during final transpose_to_landscape for {info}") from transpose_e

        # --- 11. Final Check and Return ---
        print(f"--- Exiting Enhanced __getitem__ successfully for index: {idx} ---")
        for i, view_t in enumerate(processed_views_t):
             if 'img' not in view_t: raise RuntimeError(f"FATAL: 'img' key missing before returning view {i} for index {idx}")
        # Return as a TUPLE of two dictionaries
        return processed_views_t[0], processed_views_t[1]