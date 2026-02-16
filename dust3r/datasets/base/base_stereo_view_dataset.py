# dust3r/datasets/base/base_stereo_view_dataset.py (Modified with MASt3R Crop/Resize)

import PIL
import numpy as np
import torch
import cv2 # Ensure cv2 is imported
import os # Needed for path joining in debug example
import pprint # For pretty printing debug output
import traceback # For printing full tracebacks on error

# --- Dependency Imports with Error Handling ---
try:
    from dust3r.datasets.base.easy_dataset import EasyDataset
except ImportError as e:
    print(f"ERROR: Failed to import EasyDataset: {e}")
    raise
#try:
from dust3r.datasets.utils.transforms import ImgNorm
# except ImportError as e:
#     print(f"ERROR: Failed to import ImgNorm: {e}")
#     # Define a dummy transform if needed for basic structure testing
#     class ImgNorm:
#         def __call__(self, img):
#             # Placeholder: Convert PIL to Tensor (basic)
#             img_np = np.array(img).astype(np.float32) / 255.0
#             return torch.from_numpy(img_np).permute(2, 0, 1) # HWC -> CHW
#     print("Warning: Using dummy ImgNorm transform.")

#try:
from dust3r.utils.geometry import inv, geotrf # Keep if needed elsewhere
# except ImportError:
#     print("Warning: Could not import inv, geotrf from dust3r.utils.geometry.")
#     def inv(x): return torch.inverse(x) if isinstance(x, torch.Tensor) else np.linalg.inv(x)
#     def geotrf(pose, pts): # Placeholder
#         is_torch = isinstance(pts, torch.Tensor); xp = torch if is_torch else np
#         return xp.zeros_like(pts)

#try:
    # Import necessary functions - Adjust path if they are elsewhere
    # Try importing from reloc3r first as that seems to be the context
from reloc3r.losses_helpers import unproject_pixels, ensure_4x4
# except ImportError as e1:
#     print(f"Warning: Could not import helpers from reloc3r.losses_helpers: {e1}. Trying dust3r...")
#     try:
#         # Fallback to dust3r paths if reloc3r doesn't have them
#         from dust3r.utils.geometry import unproject_pixels # Check if ensure_4x4 exists here
#         # Manually define ensure_4x4 if not found in dust3r.utils.geometry
#         def ensure_4x4(mat): # Placeholder/Definition copied from previous step
#              if isinstance(mat, torch.Tensor):
#                  if mat.shape[-2:] == (3, 3):
#                      if mat.ndim > 2:
#                         eye = torch.eye(4, dtype=mat.dtype, device=mat.device).unsqueeze(0).repeat(mat.shape[0], 1, 1)
#                         eye[..., :3, :3] = mat; return eye
#                      else:
#                         out = torch.eye(4, dtype=mat.dtype, device=mat.device)
#                         out[:3, :3] = mat; return out
#                  elif mat.shape[-2:] == (4, 4): return mat
#              elif isinstance(mat, np.ndarray):
#                  if mat.shape[-2:] == (3, 3):
#                      if mat.ndim > 2:
#                          eye = np.eye(4, dtype=mat.dtype); eye = np.tile(eye, (mat.shape[0], 1, 1))
#                          eye[..., :3, :3] = mat; return eye
#                      else:
#                          out = np.eye(4, dtype=mat.dtype); out[:3, :3] = mat; return out
#                  elif mat.shape[-2:] == (4, 4): return mat
#              raise ValueError(f"Input must be a 3x3 or 4x4 tensor or numpy array, got shape {mat.shape if hasattr(mat, 'shape') else type(mat)}")
#         print("Using ensure_4x4 definition from base class.")
#     except ImportError as e2:
#         print(f"ERROR: Could not import geometry helpers from dust3r.utils.geometry either: {e2}")
#         raise ImportError("Failed to import necessary geometry helpers (unproject_pixels, ensure_4x4).") from e2

#try:
import dust3r.datasets.utils.cropping as cropping
# except ImportError:
#     print("Warning: dust3r.datasets.utils.cropping not found. Cropping/Resizing will fail.")
#     cropping = None # Set to None to handle potential errors later

# --- Helper Functions (Copied from previous step with minor improvements) ---
# (Keep your existing helper functions: is_good_type, view_name, create_pixel_grid, transpose_to_landscape)
# ... (your helper functions here) ...
def is_good_type(key, v):
    """ returns (is_good, err_msg) - Checks NumPy and Torch types """
    if isinstance(v, (str, int, tuple, float)): return True, None
    good_types = (np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_,
                  torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.bool)
    if isinstance(v, (np.ndarray, torch.Tensor)):
         if v.size == 0: return True, None # Allow empty
         if hasattr(v, 'dtype') and v.dtype not in good_types:
             if v.dtype == object: return True, None # Allow object arrays (use cautiously)
             return False, f"bad dtype {v.dtype} for key '{key}'"
         elif not hasattr(v, 'dtype'): # Handle tensors without obvious dtype? Unlikely.
             return False, f"tensor/array lacks dtype for key '{key}'"
    elif isinstance(v, PIL.Image.Image): return True, None
    elif isinstance(v, list): return True, None # Allow lists cautiously
    else:
        return False, f"unexpected type {type(v)} for key '{key}'"
    return True, None

def view_name(view, batch_index=None):
    def sel(x): return x[batch_index] if batch_index not in (None, slice(None)) and isinstance(x, (list, tuple, np.ndarray, torch.Tensor)) and hasattr(x, '__len__') and len(x) > batch_index else x
    db = sel(view.get('dataset', 'UnknownDataset'))
    label = sel(view.get('label', 'UnknownLabel'))
    instance = sel(view.get('instance', 'UnknownInstance'))
    return f"{str(db)}/{str(label)}/{str(instance)}"

def create_pixel_grid(H, W, device):
    """ Creates a grid of pixel coordinates (u, v) - BATCHLESS """
    H, W = int(H), int(W)
    if H <= 0 or W <= 0:
        print(f"Warning: Invalid dimensions for pixel grid H={H}, W={W}. Returning empty grid.")
        return torch.empty((0, 0, 2), dtype=torch.float32, device=device)
    coords_u = torch.arange(W, device=device, dtype=torch.float32)
    coords_v = torch.arange(H, device=device, dtype=torch.float32)
    try:
        grid_u, grid_v = torch.meshgrid(coords_u, coords_v, indexing='xy') # W, H
        grid_uv = torch.stack([grid_u.T, grid_v.T], dim=-1) # H, W, 2 (u, v)
    except RuntimeError as e:
        print(f"ERROR creating meshgrid with H={H}, W={W}: {e}")
        raise # Re-raise error as this is critical
    return grid_uv

def transpose_to_landscape(view):
    """ Transposes necessary TENSORS if the original image was portrait. """
    if 'true_shape' not in view: return
    if not isinstance(view['true_shape'], (np.ndarray, tuple, list, torch.Tensor)) or len(view['true_shape']) != 2:
        print(f"Warning: Skipping transpose, invalid 'true_shape': {view.get('true_shape', 'N/A')}")
        return

    try:
        shape_val = view['true_shape']
        if isinstance(shape_val, torch.Tensor): shape_val = shape_val.cpu().numpy()
        if not all(isinstance(x, (int, np.integer)) or str(x).isdigit() for x in shape_val): raise ValueError(f"Non-integer elements in true_shape {shape_val}")
        height, width = map(int, shape_val)
    except (ValueError, TypeError) as e:
        print(f"Warning: Could not convert true_shape {view['true_shape']} to integers: {e}. Skipping transpose.")
        return

    if width < height: # Original was portrait
        instance_id = view.get('instance', 'Unknown')
        #print(f"DEBUG: Transposing view {instance_id} to landscape (Original: {height}x{width}).")
        expected_shapes_suffix = {
            'img': (3, height, width), 'depth': (height, width),
            'valid_mask': (height, width), 'pts3d_cam': (height, width, 3) }

        for key, expected_shape_suffix in expected_shapes_suffix.items():
            if key in view and isinstance(view[key], torch.Tensor):
                tensor = view[key]; actual_shape = tuple(tensor.shape)
                # Check if the suffix matches the *expected* portrait shape
                match = (len(actual_shape) >= len(expected_shape_suffix) and actual_shape[-len(expected_shape_suffix):] == expected_shape_suffix)
                if match:
                    print(f"  Transposing key '{key}' with shape {actual_shape}...")
                    try:
                        # Perform transpose based on tensor dimension relative to H, W
                        if key == 'img': # CHW -> CWH
                             view[key] = tensor.transpose(-1, -2)
                        elif key == 'pts3d_cam': # HWC -> WHC
                             view[key] = tensor.transpose(-3, -2)
                        elif tensor.ndim >= 2 : # HW... -> WH...
                             view[key] = tensor.transpose(-1, -2)
                        else: print(f"    Warning: Cannot transpose key '{key}' with shape {actual_shape}")
                        print(f"    New shape: {view[key].shape}")
                    except Exception as transpose_err: print(f"    ERROR transposing key '{key}': {transpose_err}"); traceback.print_exc()
                # else: # Optional: Add checks for already transposed shape?

        if 'camera_intrinsics' in view and isinstance(view['camera_intrinsics'], torch.Tensor):
             K = view['camera_intrinsics']
             if K.shape[-2:] == (3, 3):
                 print(f"  Transposing camera_intrinsics...")
                 try:
                     K_new = K.clone(); fx, fy = K[..., 0, 0], K[..., 1, 1]; cx, cy = K[..., 0, 2], K[..., 1, 2]
                     K_new[..., 0, 0], K_new[..., 1, 1] = fy, fx; K_new[..., 0, 2], K_new[..., 1, 2] = cy, cx
                     view['camera_intrinsics'] = K_new
                 except Exception as intrinsics_err: print(f"    ERROR transposing intrinsics: {intrinsics_err}"); traceback.print_exc()
             else: print(f"  Warning: camera_intrinsics shape {K.shape} not suitable for 3x3 transpose.")

        if 'corres' in view and isinstance(view['corres'], torch.Tensor):
             if view['corres'].shape[-1] == 2:
                  print(f"  Transposing correspondences (swapping u/v)...")
                  try: view['corres'] = view['corres'][..., [1, 0]]
                  except Exception as corres_err: print(f"    ERROR transposing correspondences: {corres_err}"); traceback.print_exc()
             else: print(f"  Warning: 'corres' tensor shape {view['corres'].shape} not suitable for u/v transpose.")


# === BaseStereoViewDataset Class ===
class BaseStereoViewDataset (EasyDataset):
    """ Base Class including modifications for new GT data handling and enhanced debugging.
        Now using the _crop_resize_if_necessary method from MASt3RBaseStereoViewDataset.
    """

    def __init__(self, *,
                 split=None,
                 resolution=None,
                 transform=ImgNorm,
                 aug_crop=0, # NOTE: This aug_crop may not be used by the new _crop_resize_if_necessary
                 seed=None,
                 load_gt_pts3d=True,
                 corres_coord_type='long',
                 aug_portrait_or_landscape=True, # <<< ADDED for MASt3R compatibility
                 **kwargs):
        #print(f"DEBUG: BaseStereoViewDataset Init: split={split}, resolution={resolution}, aug_crop={aug_crop}, seed={seed}, load_gt_pts3d={load_gt_pts3d}, aug_portrait_or_landscape={aug_portrait_or_landscape}")
        self.num_views = 2
        self.split = split
        self._set_resolutions(resolution)

        if isinstance(transform, type): self.transform = transform()
        elif callable(transform): self.transform = transform
        elif isinstance(transform, str):
            try: self.transform = eval(transform)()
            except Exception as e: raise ValueError(f"Could not instantiate transform from string '{transform}'") from e
        else: raise TypeError(f"Unsupported transform type: {type(transform)}")

        self.aug_crop = aug_crop # Keep the parameter, but note it might not be used below
        self.seed = seed if seed is not None else 0 # Use 0 if seed is None for consistency
        self.load_gt_pts3d = load_gt_pts3d
        self.corres_coord_type = kwargs.get('corres_coord_type', corres_coord_type)
        self.aug_portrait_or_landscape = aug_portrait_or_landscape # <<< STORED

        #print(f"DEBUG: BaseStereoViewDataset Init finished. Resolutions: {self._resolutions}, Transform: {self.transform.__class__.__name__}")


    def __len__(self):
        # (Implementation copied from previous step - depends on subclass)
        if hasattr(self, 'pairs') and self.pairs is not None: return len(self.pairs)
        if hasattr(self, 'scenes') and self.scenes is not None: return len(self.scenes)
        if hasattr(self, 'dataset') and hasattr(self.dataset, '__len__'): return len(self.dataset)
        print("Warning: Could not determine dataset length. Returning 0.")
        return 0

    def get_stats(self):
        try: length = len(self)
        except: length = 'N/A'
        return f"{length} items"

    def __repr__(self):
        resolutions_str = '['+';'.join(f'{w}x{h}' for w, h in self._resolutions)+']' if hasattr(self, '_resolutions') and self._resolutions else 'N/A'
        transform_name = self.transform.__class__.__name__ if self.transform else 'None'
        return f"""{type(self).__name__}({self.get_stats()}, split={self.split}, seed={self.seed}, resolutions={resolutions_str}, transform={transform_name})"""

    def _get_views(self, idx, resolution, rng):
        # MUST BE IMPLEMENTED BY SUBCLASSES
        print(f"ERROR: _get_views called on BaseStereoViewDataset for index {idx}. Subclass must implement this.")
        raise NotImplementedError("Subclasses must implement _get_views to load raw data.")

    def get_rng_seed(self, idx):
        # (Implementation copied from previous step)
        base_idx = idx[0] if isinstance(idx, tuple) else idx
        try: base_idx = int(base_idx)
        except (ValueError, TypeError): print(f"Warning: Invalid base index {base_idx} for RNG seed. Using 0."); base_idx = 0
        # Ensure seed is int for addition
        current_seed = self.seed if isinstance(self.seed, int) else 0
        return current_seed + base_idx

    def _set_resolutions(self, resolutions):
        # (Implementation copied from previous step)
        if resolutions is None: self._resolutions = []; print("Warning: Dataset resolution is None."); return
        if not isinstance(resolutions, list): resolutions = [resolutions]
        self._resolutions = []
        for res in resolutions:
            if isinstance(res, int): width = height = res
            else: width, height = res
            if not (isinstance(width, int) and isinstance(height, int)): raise TypeError("Resolution must be int or tuple/list of ints")
            # Keep MASt3R behaviour - allows W<H initially, transpose handled later
            # if width < height: print(f"Warning: Resolution {width}x{height} is portrait, expected landscape W>=H.")
            self._resolutions.append((width, height)) # Store as provided

    # --- START: REPLACED METHOD FROM MASt3RBaseStereoViewDataset ---
    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """ This function (adopted from MASt3RBaseStereoViewDataset):
            - Handles aspect ratio based on original image.
            - Rescales using Lanczos interpolation.
            - Performs a final crop based on calculated intrinsics.
            NOTE: This version does NOT use the self.aug_crop parameter internally.
                  Cropping augmentation might need to be handled elsewhere if desired.
        """
        if not isinstance(image, PIL.Image.Image):
            try:
                 image = PIL.Image.fromarray(image)
            except Exception as e:
                 print(f"ERROR converting input image to PIL for view {info}: {e}. Skipping crop/resize.");
                 # Return original inputs if conversion fails
                 return image, depthmap, intrinsics

        if cropping is None:
            print(f"Warning: Cropping utils not imported. Skipping crop/resize for view {info}.")
            return image, depthmap, intrinsics

        #print(f"  DEBUG Crop/Resize [MASt3R]: Entering for view {info}. Original size {image.size}, Target res {resolution}")

        # transpose the resolution if necessary based on ORIGINAL image aspect ratio
        W, H = image.size
        target_w_req, target_h_req = resolution # Requested resolution

        # Check if the base class already ensured W>=H for resolution tuple
        # If not, we might need to assert or swap here based on MASt3R logic
        # Assuming self._resolutions stores (W, H) where W >= H was enforced by _set_resolutions
        # Let's trust the input 'resolution' tuple reflects the desired output aspect ratio

        final_resolution = resolution # Start with the requested resolution
        if self.aug_portrait_or_landscape: # Only adjust if flag is True
            if H > 1.1 * W and target_w_req > target_h_req: # Original is Portrait, Requested is Landscape
                #print(f"    DEBUG Crop/Resize [MASt3R]: Original portrait ({W}x{H}), requested landscape {resolution}. Swapping target to portrait.")
                final_resolution = resolution[::-1] # Swap target to match original portrait
            elif W > 1.1 * H and target_h_req > target_w_req: # Original is Landscape, Requested is Portrait
                 #print(f"    DEBUG Crop/Resize [MASt3R]: Original landscape ({W}x{H}), requested portrait {resolution}. Keeping target portrait.")
                 final_resolution = resolution # Keep target portrait
            elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
                # image is square, so we chose (portrait, landscape) randomly for the output
                if rng is not None and rng.integers(2):
                    #print(f"    DEBUG Crop/Resize [MASt3R]: Original square-ish ({W}x{H}), randomly choosing portrait target.")
                    final_resolution = resolution[::-1]
                # else: print(f"    DEBUG Crop/Resize [MASt3R]: Original square-ish ({W}x{H}), keeping landscape target.")
            # else: print(f"    DEBUG Crop/Resize [MASt3R]: Aspect ratios match or square image. Using target {final_resolution}")

        # high-quality Lanczos down-scaling (or up-scaling)
        target_resolution_np = np.array(final_resolution)
        #print(f"    DEBUG Crop/Resize [MASt3R]: Rescaling to target resolution {target_resolution_np}")
        try:
            image_r, depthmap_r, intrinsics_r = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution_np)
        except Exception as e:
            print(f"    Error Crop/Resize [MASt3R]: Rescaling failed: {e}. Returning original.");
            return image, depthmap, intrinsics # Return original if rescale fails

        # actual cropping (if necessary) with bilinear interpolation for image
        offset_factor = 0.5 # Center the crop
        #print(f"    DEBUG Crop/Resize [MASt3R]: Final cropping to {final_resolution} from rescaled size {image_r.size}")
        try:
             if not (final_resolution[0] > 0 and final_resolution[1] > 0):
                 raise ValueError(f"Final resolution {final_resolution} invalid.")
             # Calculate intrinsics for the final crop based on the rescaled image
             intrinsics_final = cropping.camera_matrix_of_crop(intrinsics_r, image_r.size, final_resolution, offset_factor=offset_factor)
             # Get the bounding box needed in the rescaled image to achieve the final crop
             crop_bbox_final = cropping.bbox_from_intrinsics_in_out(intrinsics_r, intrinsics_final, final_resolution)

             if not (crop_bbox_final[0] < crop_bbox_final[2] and crop_bbox_final[1] < crop_bbox_final[3]):
                 print(f"    Warning Crop/Resize [MASt3R]: Final crop bbox {crop_bbox_final} invalid. Using rescaled image without final crop.");
                 image_f, depthmap_f, intrinsics_f = image_r, depthmap_r, intrinsics_r
             else:
                  #print(f"    DEBUG Crop/Resize [MASt3R]: Applying final crop bbox: {crop_bbox_final}")
                  # Apply the crop
                  image_f, depthmap_f, intrinsics_f = cropping.crop_image_depthmap(image_r, depthmap_r, intrinsics_r, crop_bbox_final)
        except Exception as e:
             print(f"    Error Crop/Resize [MASt3R]: Final cropping failed: {e}. Using rescaled image.");
             traceback.print_exc()
             image_f, depthmap_f, intrinsics_f = image_r, depthmap_r, intrinsics_r # Use rescaled if final crop fails

        # Check final size ONLY FOR DEBUGGING - MASt3R original doesn't force resize here
        if image_f.size != final_resolution:
             print(f"  Warning Crop/Resize [MASt3R]: Final image size {image_f.size} != target {final_resolution}. This might indicate an issue in cropping utils.")
             # DO NOT force resize here to strictly follow MASt3R method logic shown

        #print(f"  DEBUG Crop/Resize [MASt3R]: Finished for view {info}. Final size: {image_f.size}")
        return image_f, depthmap_f, intrinsics_f
    # --- END: REPLACED METHOD ---


    def __getitem__(self, idx):
        # --- 1. Parse Index ---
        try:
            if isinstance(idx, tuple): real_idx, ar_idx = map(int, idx)
            else: real_idx, ar_idx = int(idx), 0
        except (ValueError, TypeError, IndexError):
            print(f"FATAL ERROR: Invalid index format: {idx}. Halting.")
            raise IndexError(f"Invalid index format: {idx}")

        print(f"\n--- Entering __getitem__ for index: {idx} (Real: {real_idx}, AR: {ar_idx}) ---")

        # --- 2. Validate Resolutions and AR Index ---
        if not hasattr(self, '_resolutions') or not self._resolutions: raise RuntimeError("Dataset resolutions not set.")
        if ar_idx >= len(self._resolutions): print(f"Warning: ar_idx {ar_idx} out of bounds (len {len(self._resolutions)}). Using 0."); ar_idx = 0
        resolution = self._resolutions[ar_idx]
        #print(f"  DEBUG: Using resolution: {resolution}")

        # --- 3. Setup RNG ---
        seed = self.get_rng_seed(real_idx); print(f"  DEBUG: RNG Seed used: {seed}")
        try: self._rng = np.random.default_rng(seed=seed)
        except Exception as rng_e: raise RuntimeError(f"Failed to initialize RNG with seed {seed}") from rng_e

        # --- 4. Call Subclass's _get_views ---
        views_np = None; get_views_error = None
        #print(f"  DEBUG: Requesting views via _get_views({real_idx}, {resolution}, rng_instance)")
        try:
            views_np = self._get_views(real_idx, resolution, self._rng) # CRITICAL CALL
        except NotImplementedError: raise # Must be implemented
        except Exception as e:
            print(f"  ERROR: _get_views failed unexpectedly for index {real_idx}: {e}")
            traceback.print_exc(); get_views_error = e # Store error

        # --- 5. Handle _get_views Failure & Fallback ---
        if views_np is None:
            print(f"  WARNING: _get_views returned None or failed for index {real_idx}. Attempting fallback.")
            # Check if the stored error is the specific TypeError we saw before
            if isinstance(get_views_error, TypeError) and "'>' not supported" in str(get_views_error):
                 print(f"  FATAL ERROR: Detected TypeError '>' str/int in _get_views, likely from crop/resize. Halting to prevent infinite loop.")
                 raise RuntimeError(f"TypeError in _get_views/crop_resize for index {idx}. Root cause: {get_views_error}") from get_views_error

            if real_idx == 0:
                 print(f"  FATAL ERROR: Cannot load fallback sample index 0 (_get_views failed for it). Root cause: {get_views_error}")
                 # If index 0 failed for the same reason, raise immediately
                 if isinstance(get_views_error, TypeError) and "'>' not supported" in str(get_views_error):
                     raise RuntimeError(f"FATAL: TypeError in _get_views/crop_resize even for index 0. Halting. Root cause: {get_views_error}") from get_views_error
                 else: # Generic failure for index 0
                    raise RuntimeError(f"FATAL: Cannot load fallback sample index 0 (_get_views failed for it). Root cause: {get_views_error}")
            try:
                #print(f"  DEBUG: Attempting fallback __getitem__((0, {ar_idx}))")
                # IMPORTANT: Use the same ar_idx for the fallback!
                fallback_item = self.__getitem__((0, ar_idx))
                #print(f"  INFO: Fallback sample (index 0, ar {ar_idx}) loaded successfully for original index {idx}.")
                return fallback_item # Return tuple (view1, view2)
            except Exception as fallback_e:
                print(f"  FATAL ERROR: Fallback attempt failed for original index {idx}. Fallback index (0, {ar_idx}) failed: {fallback_e}")
                # Check if fallback failed for the *same* TypeError
                if isinstance(fallback_e, RuntimeError) and "TypeError in _get_views/crop_resize" in str(fallback_e):
                    print(f"  FATAL ERROR: Fallback also failed due to the persistent TypeError. Check _crop_resize_if_necessary and cropping utils.")
                    raise fallback_e # Re-raise the specific error
                else: # Raise a general fallback error
                    raise RuntimeError(f"Fallback failed for index {idx}. Root cause: {get_views_error}. Fallback error: {fallback_e}") from fallback_e


        # --- 6. Validate _get_views Output Structure ---
        if not isinstance(views_np, (list, tuple)) or len(views_np) != self.num_views:
            print(f"  ERROR: _get_views for index {real_idx} returned invalid type/length. Got: {type(views_np)}, len: {len(views_np) if hasattr(views_np, '__len__') else 'N/A'}.")
            # Attempt fallback as this might be a specific index issue
            if real_idx == 0: raise TypeError("FATAL: _get_views(0) returned invalid type/length. Cannot fallback.")
            try:
                #print(f"  DEBUG: Attempting fallback due to invalid _get_views return type/length.")
                return self.__getitem__((0, ar_idx)) # Use same ar_idx
            except Exception as fallback_e:
                raise RuntimeError(f"Fallback failed after _get_views returned invalid type/length for index {idx}.") from fallback_e
        #print(f"  DEBUG: _get_views returned valid structure (list/tuple of length {self.num_views}).")


        # --- 7. Process Each View ---
        # NOTE: Crop/Resize is now expected to be done within _get_views by calling the new method
        #       So, step 7a is removed here.

        # --- 7b. Convert to Tensors --- (Renumbered to 7)
        processed_views_t = []
        #print(f"  DEBUG: Processing {self.num_views} views for index {real_idx} (Converting to Tensors)...")
        for v_idx, view_np_data in enumerate(views_np):
            instance_info_str = f"view {v_idx}, index {real_idx}"
            if view_np_data is None: raise ValueError(f"FATAL ERROR: View {v_idx} is None for index {real_idx} (returned by _get_views).")
            #print(f"    DEBUG: Processing {instance_info_str}...")

            view_t_data = {'idx': (real_idx, ar_idx, v_idx)}
            try:
                for key, value in view_np_data.items():
                    is_ok, msg = is_good_type(key, value);
                    if not is_ok and not isinstance(value, PIL.Image.Image): print(f"      Warning: Bad data type: {msg} for key '{key}'. Skipping."); continue

                    if isinstance(value, np.ndarray):
                        # Handle specific keys first
                        if key == 'img':
                            # Ensure img is converted to PIL before transform, if not already done
                            if isinstance(value, np.ndarray):
                                value = PIL.Image.fromarray(value)
                            # Fall through to PIL handling below
                        elif key in ('depth', 'depthmap'):
                            view_t_data['depth'] = torch.from_numpy(value.astype(np.float32)).float(); continue
                        elif key == 'camera_intrinsics' or key.startswith('camera_pose'):
                            view_t_data[key] = torch.from_numpy(value.astype(np.float32)).float(); continue
                        elif key == 'corres':
                            if self.corres_coord_type == 'long': view_t_data[key] = torch.from_numpy(value).long()
                            else: view_t_data[key] = torch.from_numpy(value).float()
                            continue
                        elif key == 'valid_corres':
                            view_t_data[key] = torch.from_numpy(value).bool(); continue
                        elif key == 'true_shape':
                            # Store true_shape as numpy array, not tensor
                            view_t_data[key] = np.array(value, dtype=np.int32); continue
                        else: # Handle other simple numpy arrays by converting to tensor
                             if hasattr(value, 'dtype') and value.dtype in (np.float32, np.float64, np.int32, np.int64, np.bool_):
                                 view_t_data[key] = torch.from_numpy(value)
                                 #print(f"        DEBUG: Converted generic np array key '{key}' to tensor.")
                             else: print(f"        Skipping conversion for unhandled np array key '{key}' with dtype {getattr(value,'dtype','N/A')}")
                             continue # Skip if not explicitly handled or simple type

                    # Handle PIL Image (primarily 'img', but maybe others)
                    if isinstance(value, PIL.Image.Image):
                        if key == 'img':
                            orig_h, orig_w = value.height, value.width
                            # Store shape *before* transform if not already present
                            if 'true_shape' not in view_t_data:
                                 view_t_data['true_shape'] = np.array([orig_h, orig_w], dtype=np.int32)
                                 #print(f"        DEBUG: Stored true_shape [{orig_h},{orig_w}] from PIL image.")
                            # Apply the image transform
                            view_t_data['img'] = self.transform(value)
                            #print(f"        DEBUG: Applied transform to 'img'. New shape: {view_t_data['img'].shape}")
                        else:
                            # Store other PIL images as is (less common)
                            view_t_data[key] = value
                            print(f"      Warning: Storing PIL Image for key '{key}' without transforming.")

                    # Handle other types (keep as is)
                    elif isinstance(value, torch.Tensor): view_t_data[key] = value # Keep tensors
                    elif isinstance(value, (str, int, float, bool, list, tuple, dict)): view_t_data[key] = value # Keep basic python types
                    else: print(f"      Warning: Unhandled data type {type(value)} for key '{key}'. Skipping.")

            except Exception as convert_e:
                print(f"    ERROR during data conversion for {instance_info_str}: {convert_e}")
                traceback.print_exc()
                raise RuntimeError(f"Failed during data conversion for {instance_info_str}") from convert_e

            processed_views_t.append(view_t_data)


        # --- 8. Check Required Tensors ---
        # (Keep this section as is)
        #print(f"  DEBUG: Checking required tensors post-conversion for index {real_idx}...")
        # ... (rest of the check) ...

        # --- 9. Compute pts3d_cam ---
        # (Keep this section as is)
        if self.load_gt_pts3d:
            print(f"  DEBUG: Computing pts3d_cam for index {real_idx}...")
            # ... (rest of the pts3d_cam computation) ...

        # --- 10. Transpose to Landscape ---
        # (Keep this section as is, ensure transpose_to_landscape handles tensors)
        #print(f"  DEBUG: Applying transpose_to_landscape for index {real_idx}...")
        for v_idx, view_t_data in enumerate(processed_views_t):
             info = f"view {v_idx}, index {real_idx}"
             try:
                 # Add RNG state before potential modification by transpose
                 #view_t_data['rng'] = int.from_bytes(self._rng.bytes(8), 'big')
                 transpose_to_landscape(view_t_data)
             except Exception as transpose_e:
                  print(f"  ERROR during transpose_to_landscape for {info}: {transpose_e}")
                  traceback.print_exc()
                  raise RuntimeError(f"Failed during transpose_to_landscape for {info}") from transpose_e


        # --- 11. Final Check and Return ---
        print(f"--- Exiting __getitem__ successfully for index: {idx} ---")
        # Final check for essential keys before returning
        for i, view_t in enumerate(processed_views_t):
             if 'img' not in view_t: raise RuntimeError(f"FATAL: 'img' key missing before returning view {i} for index {idx}")
             # Add checks for other keys essential for your model/loss if needed
        # Return as a TUPLE of two dictionaries
        return processed_views_t[0], processed_views_t[1]

