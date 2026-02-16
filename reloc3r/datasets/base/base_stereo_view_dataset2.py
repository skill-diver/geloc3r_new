# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# base class for implementing datasets
# --------------------------------------------------------
import PIL
import numpy as np
import torch


from reloc3r.datasets.utils.transforms import ImgNorm
import reloc3r.datasets.utils.cropping as cropping
from .easy_dataset import EasyDataset
from pdb import set_trace as bb

import cv2

class BaseStereoViewDataset (EasyDataset):
    """ Define all basic options. Handles image and depth consistently.

    Usage:
        class MyDataset (BaseStereoViewDataset):
            def _get_views(self, idx, resolution, rng):
                # overload here to load image, depth, intrinsics, pose
                views = []
                view_data = dict(img=..., depth=..., camera_intrinsics=..., camera_pose=...)
                views.append(view_data)
                # ... append second view ...
                return views
    """

    def __init__(self, *,  # only keyword arguments
                 split=None,
                 resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
                 transform=ImgNorm, # Applied only to image
                 aug_crop=0, # Changed default to 0, adjust if needed
                 seed=None):
        self.num_views = 2
        self.split = split
        self._set_resolutions(resolution)

        self.transform = transform
        # Ensure transform is callable if passed as string
        if isinstance(self.transform, str):
            try:
                self.transform = eval(self.transform)
            except Exception as e:
                 print(f"Error evaluating transform string '{self.transform}': {e}")
                 # Fallback or raise error
                 raise ValueError(f"Could not evaluate transform: {self.transform}") from e

        self.aug_crop = aug_crop
        self.seed = seed

    # __len__ should be implemented by EasyDataset or subclass if scenes isn't defined here
    # def __len__(self):
    #     return len(self.scenes) # Assuming self.scenes exists from EasyDataset or subclass

    def get_stats(self):
        # Provide a default implementation or rely on subclass
        try:
             length = len(self)
             return f"{length} items/pairs"
        except TypeError:
             return "Unknown length"


    def __repr__(self):
        resolutions_str = '['+';'.join(f'{w}x{h}' for w, h in self._resolutions)+']'
        # Safely get transform name
        transform_name = getattr(self.transform, '__name__', str(self.transform))
        return f"""{type(self).__name__}({self.get_stats()}, split={self.split}, seed={self.seed}, resolutions={resolutions_str}, transform={transform_name}, aug_crop={self.aug_crop})"""

    def _get_views(self, idx, resolution, rng):
        # This method MUST be implemented by the subclass (e.g., ScanNetpp)
        # It should load and return a list of view dictionaries, including 'depth'
        raise NotImplementedError("Subclasses must implement _get_views")

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, ar_idx = idx
        else:
            # If only one resolution provided, assume ar_idx is 0
            if len(self._resolutions) != 1:
                 print(f"Warning: Received scalar index {idx} but have multiple resolutions {self._resolutions}. Using resolution 0.")
            ar_idx = 0

        # Set-up RNG (Unchanged)
        if self.seed is not None:
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, '_rng'):
            seed = torch.initial_seed()
            self._rng = np.random.default_rng(seed=seed)

        # Call subclass implementation to get raw views (including depth)
        resolution = self._resolutions[ar_idx]
        views = self._get_views(idx, resolution, self._rng)

        # Basic validation of returned views
        if not isinstance(views, list) or len(views) != self.num_views:
             raise ValueError(f"_get_views for index {idx} should return a list of {self.num_views} dictionaries, but got: {views}")

        # Process each view
        processed_views = []
        for v, view in enumerate(views):
            if not isinstance(view, dict):
                 print(f"Warning: Item {v} in list returned by _get_views is not a dict. Skipping.")
                 continue

            view['idx'] = (idx, ar_idx, v) # Add indices

            # --- Image Processing ---
            if 'img' not in view or view['img'] is None:
                raise ValueError(f"'img' is missing or None in view {v} for index {idx}")
            # Ensure image is PIL before transform
            if not isinstance(view['img'], PIL.Image.Image):
                 try:
                     view['img'] = PIL.Image.fromarray(view['img'])
                 except Exception as e:
                     raise ValueError(f"Could not convert view['img'] to PIL Image: {e}")

            # Store original shape before transform
            width, height = view['img'].size
            view['true_shape'] = np.int32((height, width))

            # Apply image transformation (e.g., normalization, tensor conversion)
            try:
                view['img'] = self.transform(view['img']) # Should output Tensor (C, H, W)
            except Exception as e:
                 raise ValueError(f"Error applying transform to image: {e}")

            # --- Intrinsics Check ---
            if 'camera_intrinsics' not in view or view['camera_intrinsics'] is None:
                 raise ValueError(f"'camera_intrinsics' missing or None in view {v} for index {idx}")
            # Ensure float32
            view['camera_intrinsics'] = view['camera_intrinsics'].astype(np.float32)

            # --- Pose Check ---
            if 'camera_pose' not in view or view['camera_pose'] is None:
                print(f"Warning: 'camera_pose' missing in view {v} for index {idx}. Filling with NaN.")
                view['camera_pose'] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                # Ensure 4x4 and float32, check finite
                from reloc3r.losses_helpers import ensure_4x4 # Assuming ensure_4x4 is accessible
                view['camera_pose'] = ensure_4x4(view['camera_pose']).astype(np.float32)
                if not np.isfinite(view['camera_pose']).all():
                    raise ValueError(f'NaN/Inf in camera pose for view {view_name(view)}')

            # --- Depth Processing (if present) ---
            if 'depth' in view and view['depth'] is not None:
                 # Ensure depth is float32 numpy array
                 if not isinstance(view['depth'], np.ndarray):
                     try:
                         view['depth'] = np.array(view['depth'], dtype=np.float32)
                     except Exception as e:
                          raise ValueError(f"Could not convert view['depth'] to NumPy array: {e}")
                 if view['depth'].dtype != np.float32:
                     view['depth'] = view['depth'].astype(np.float32)
                 # Basic shape check (allow H,W or 1,H,W)
                 if not (view['depth'].ndim == 2 or (view['depth'].ndim == 3 and view['depth'].shape[0] == 1)):
                     raise ValueError(f"Depth map has unexpected shape {view['depth'].shape} in view {v}")

            # --- Optional: Type Check (can be verbose) ---
            # for key, val in view.items():
            #     if val is not None: # Skip check for None values like potentially missing depth
            #         res, err_msg = is_good_type(key, val)
            #         if not res:
            #              print(f"Warning: Type issue - {err_msg} with {key}={type(val)} for view {view_name(view)}")
                         # assert res, f"{err_msg} with {key}={val} for view {view_name(view)}"

            processed_views.append(view)

        # Check if we still have the correct number of views after processing
        if len(processed_views) != self.num_views:
             raise RuntimeError(f"Processing views for index {idx} resulted in {len(processed_views)} views, expected {self.num_views}.")

        # Apply landscape transpose to all processed views
        for view in processed_views:
            # This function now needs to handle 'depth' if present
            transpose_to_landscape(view)
            # Add RNG state (Unchanged)
            view['rng'] = int.from_bytes(self._rng.bytes(4), 'big')

            # --- Final Check: Image vs Depth Shape AFTER transpose ---
            if 'depth' in view and view['depth'] is not None:
                 img_c, img_h, img_w = view['img'].shape # Assuming CxHxW tensor
                 depth_h, depth_w = view['depth'].shape[-2:] # Get H,W from depth
                 assert img_h == depth_h and img_w == depth_w, \
                     f"Final shape mismatch: Depth ({depth_h}x{depth_w}) vs Img ({img_h}x{img_w}) in view {view_name(view)}"


        return processed_views # Return the list of processed views

    def _set_resolutions(self, resolutions):
        # (Unchanged from original)
        assert resolutions is not None, 'undefined resolution'
        if not isinstance(resolutions, list): resolutions = [resolutions]
        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int): width = height = resolution
            else: width, height = resolution
            assert isinstance(width, int), f'Bad type for {width=} {type(width)=}, should be int'
            assert isinstance(height, int), f'Bad type for {height=} {type(height)=}, should be int'
            # Ensure landscape W >= H
            if width < height:
                 print(f"Warning: Resolution {width}x{height} is portrait, swapping to {height}x{width}.")
                 width, height = height, width # Store as landscape
            self._resolutions.append((width, height))
        print(f"Dataset configured with resolutions: {self._resolutions}")


    # --------------------------------------------------------------------------
    # MODIFIED _crop_resize_if_necessary
    # --------------------------------------------------------------------------
    # def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
    #     """
    #     Processes image (PIL/NumPy), depthmap (np.ndarray or None), and intrinsics (np.ndarray).
    #     Performs initial cropping, aspect ratio adjustment, rescaling, and a FINAL crop.
    #     Handles depth consistently using NEAREST interpolation for resizing.

    #     Returns:
    #         tuple: (processed_image_pil, processed_depthmap_np_float32 | None, processed_intrinsics_np_float32)
    #                Image and Depth are guaranteed to match the target resolution.
    #     """
    #     if rng is None: rng = self._rng # Use instance RNG if available

    #     has_depth = depthmap is not None
    #     target_resolution_w, target_resolution_h = resolution # Expected landscape (W >= H)

    #     # --- Ensure input types ---
    #     is_input_pil = isinstance(image, PIL.Image.Image)
    #     if not is_input_pil:
    #         try: image_np = np.array(image) # Convert to NumPy if not PIL
    #         except Exception as e: raise ValueError(f"Cannot convert input image to NumPy: {e}")
    #     else:
    #         image_np = np.array(image) # Work with numpy internally for consistency with depth

    #     if has_depth and not isinstance(depthmap, np.ndarray):
    #          try: depthmap = np.array(depthmap)
    #          except Exception as e: raise ValueError(f"Cannot convert input depthmap to NumPy: {e}")

    #     if not np.all(np.isfinite(intrinsics)): raise ValueError(f"NaN/Inf in intrinsics for {info}")


    #     # --- 1. Initial Centered Cropping (Using Numpy Image) ---
    #     H, W = image_np.shape[:2]
    #     cx, cy = intrinsics[:2, 2].round().astype(int)
    #     min_margin_x = max(1, min(cx, W - cx))
    #     min_margin_y = max(1, min(cy, H - cy))
    #     l, t = max(0, cx - min_margin_x), max(0, cy - min_margin_y)
    #     r, b = min(W, cx + min_margin_x), min(H, cy + min_margin_y)
    #     crop_bbox = (l, t, r, b) # l, t, r, b format

    #     try:
    #         # Use Numpy cropping which should be simpler
    #         image_np = image_np[t:b, l:r]
    #         intrinsics[0, 2] -= l # Adjust cx
    #         intrinsics[1, 2] -= t # Adjust cy
    #         if has_depth:
    #             depthmap = depthmap[t:b, l:r]
    #     except Exception as e:
    #         raise RuntimeError(f"Error during initial NumPy cropping for {info}: {e}")

    #     # --- 2. Determine Target Rescaling Resolution (Handling Aspect Ratio) ---
    #     H_crop, W_crop = image_np.shape[:2]
    #     current_target_w, current_target_h = target_resolution_w, target_resolution_h

    #     # Check aspect ratio of cropped image
    #     if H_crop > 1.05 * W_crop: # Portrait
    #         current_target_w, current_target_h = target_resolution_h, target_resolution_w
    #     elif 0.95 < H_crop / W_crop < 1.05 and target_resolution_w != target_resolution_h: # Squareish
    #         if rng.integers(2):
    #             current_target_w, current_target_h = target_resolution_h, target_resolution_w

    #     # This is the size we will RESCALE to (might be slightly different from final crop)
    #     rescale_target_resolution = np.array([current_target_w, current_target_h])

    #     # --- 3. Optional Size Augmentation (Applies to RESCALING target) ---
    #     if self.aug_crop > 1:
    #          offset = rng.integers(0, self.aug_crop, size=2)
    #          rescale_target_resolution += offset
    #          rescale_target_resolution = np.maximum(1, rescale_target_resolution)


    #     # --- 4. Rescaling (Using Numpy/CV2) ---
    #     # Calculate scaling factors needed to reach rescale_target_resolution
    #     scale_w = rescale_target_resolution[0] / W_crop
    #     scale_h = rescale_target_resolution[1] / H_crop

    #     # Rescale using cv2.resize for better control over interpolation
    #     # Target size for cv2.resize is (W, H)
    #     rescale_target_size_cv2 = tuple(rescale_target_resolution.astype(int))

    #     try:
    #         # Use LANCZOS4 for color (similar to PIL LANCZOS), LINEAR could also work
    #         image_rescaled_np = cv2.resize(image_np, rescale_target_size_cv2, interpolation=cv2.INTER_LANCZOS4)
    #         # Update intrinsics for scaling
    #         intrinsics[0, :] *= scale_w
    #         intrinsics[1, :] *= scale_h

    #         if has_depth:
    #             # Use NEAREST for depth
    #             depth_rescaled_np = cv2.resize(depthmap, rescale_target_size_cv2, interpolation=cv2.INTER_NEAREST)
    #         else:
    #             depth_rescaled_np = None

    #     except Exception as e:
    #          raise RuntimeError(f"Error during cv2 rescaling for {info} to {rescale_target_size_cv2}: {e}")

    #     # --- 5. Final Center Crop to Exact Target Resolution ---
    #     # The target size for the FINAL output is the original target (W, H)
    #     final_crop_w, final_crop_h = target_resolution_w, target_resolution_h
    #     rescaled_h, rescaled_w = image_rescaled_np.shape[:2]

    #     # Calculate top-left corner for center crop
    #     crop_t = max(0, (rescaled_h - final_crop_h) // 2)
    #     crop_l = max(0, (rescaled_w - final_crop_w) // 2)

    #     # Ensure crop doesn't go out of bounds (can happen if rescale was smaller)
    #     crop_b = min(rescaled_h, crop_t + final_crop_h)
    #     crop_r = min(rescaled_w, crop_l + final_crop_w)

    #     try:
    #         image_final_np = image_rescaled_np[crop_t:crop_b, crop_l:crop_r]
    #         # Adjust intrinsics for this final crop
    #         intrinsics[0, 2] -= crop_l # Adjust cx
    #         intrinsics[1, 2] -= crop_t # Adjust cy

    #         if has_depth and depth_rescaled_np is not None:
    #             depth_final_np = depth_rescaled_np[crop_t:crop_b, crop_l:crop_r]
    #         else:
    #             depth_final_np = None

    #         # Verify final shape - it MUST match target_resolution now
    #         final_h_actual, final_w_actual = image_final_np.shape[:2]
    #         if final_w_actual != final_crop_w or final_h_actual != final_crop_h:
    #              # This indicates a problem in the cropping logic itself
    #              # Maybe pad if the rescaled image was smaller than the crop?
    #              print(f"Warning ({info}): Final crop resulted in {final_w_actual}x{final_h_actual}, expected {final_crop_w}x{final_crop_h}. Padding might be needed if smaller.")
    #              # --- Optional Padding Logic ---
    #              pad_t = (final_crop_h - final_h_actual) // 2
    #              pad_b = final_crop_h - final_h_actual - pad_t
    #              pad_l = (final_crop_w - final_w_actual) // 2
    #              pad_r = final_crop_w - final_w_actual - pad_l
    #              if pad_t > 0 or pad_b > 0 or pad_l > 0 or pad_r > 0:
    #                  image_final_np = np.pad(image_final_np, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode='constant', constant_values=0)
    #                  if depth_final_np is not None:
    #                      depth_final_np = np.pad(depth_final_np, ((pad_t, pad_b), (pad_l, pad_r)), mode='constant', constant_values=0) # Pad depth with 0? Or NaN?
    #                  # Adjust intrinsics for padding? Typically padding doesn't change intrinsics further.
    #                  print(f"Applied padding for {info}.")


    #     except Exception as e:
    #          raise RuntimeError(f"Error during final cropping for {info} to {final_crop_w}x{final_crop_h}: {e}")


    #     # --- Prepare Outputs ---
    #     # Convert final numpy image back to PIL for the transform function
    #     try:
    #         image_out_pil = PIL.Image.fromarray(image_final_np)
    #     except Exception as e:
    #          raise RuntimeError(f"Could not convert final numpy image back to PIL for {info}: {e}")

    #     depthmap_out_np = depth_final_np.astype(np.float32) if has_depth and depth_final_np is not None else None
    #     intrinsics_out_np = intrinsics.astype(np.float32)

    #     # Final sanity check - the PIL image size should now match
    #     final_w_pil, final_h_pil = image_out_pil.size
    #     if final_w_pil != target_resolution_w or final_h_pil != target_resolution_h:
    #          print(f"!!!ERROR FINAL CHECK!!! ({info}): Output PIL size {(final_w_pil, final_h_pil)} != Target resolution {(target_resolution_w, target_resolution_h)}")


    #     return image_out_pil, depthmap_out_np, intrinsics_out_np

# Inside class BaseStereoViewDataset:

    def _crop_resize_if_necessary(self, image, intrinsics, resolution, rng=None, info=None):
        """
        SIMPLIFIED version for debugging: Rescales image and adjusts intrinsics.
        NO cropping, NO aspect ratio switching. Assumes target resolution is landscape.

        Args:
            image (np.ndarray or PIL.Image): Input image.
            intrinsics (np.ndarray): Input intrinsics (3x3).
            resolution (tuple): Target (Width, Height) landscape resolution.
            rng: Unused in this simplified version.
            info: Debugging info string.

        Returns:
            tuple: (processed_image_pil, processed_depthmap_np | None, processed_intrinsics_np)
                   Depthmap is always returned as None in this version.
        """
        print(f"--- Using SIMPLIFIED _crop_resize_if_necessary for {info} ---")

        target_w, target_h = resolution
        if target_w < target_h:
             print(f"Warning ({info}): Simplified version expects landscape resolution (W>=H). Got {resolution}. Results might be skewed.")
             # Optionally swap target W, H here if you want to enforce landscape output
             # target_w, target_h = target_h, target_w

        # --- Ensure input image is NumPy ---
        if isinstance(image, PIL.Image.Image):
            image_np = np.array(image)
        elif isinstance(image, np.ndarray):
            image_np = image
        else:
            raise TypeError(f"Unsupported image type for simplified processing: {type(image)}")

        H_orig, W_orig = image_np.shape[:2]
        intrinsics_orig = intrinsics.copy() # Work on a copy

        if H_orig <= 0 or W_orig <= 0:
            raise ValueError(f"Invalid original image dimensions for {info}: {W_orig}x{H_orig}")

        # --- Calculate Scaling Factors ---
        scale_w = target_w / W_orig
        scale_h = target_h / H_orig

        # --- Rescale Image using OpenCV ---
        # Target size for cv2.resize is (W, H)
        target_size_cv2 = (target_w, target_h)
        try:
            # Using INTER_LINEAR as a common default, LANCZOS4 also fine.
            image_rescaled_np = cv2.resize(image_np, target_size_cv2, interpolation=cv2.INTER_LINEAR)
        except Exception as e:
            raise RuntimeError(f"Error during simplified cv2.resize for {info} to {target_size_cv2}: {e}")

        # --- Adjust Intrinsics for Scaling ONLY ---
        # fx' = fx * scale_w
        # fy' = fy * scale_h
        # cx' = cx * scale_w
        # cy' = cy * scale_h
        intrinsics_rescaled = intrinsics_orig.copy()
        intrinsics_rescaled[0, 0] *= scale_w  # fx
        intrinsics_rescaled[1, 1] *= scale_h  # fy
        intrinsics_rescaled[0, 2] *= scale_w  # cx
        intrinsics_rescaled[1, 2] *= scale_h  # cy

        # --- Sanity check intrinsics ---
        if not np.all(np.isfinite(intrinsics_rescaled)):
             print(f"!!! WARNING ({info}): NaN/Inf detected in RESCALED intrinsics!")
             print("Original Intrinsics:\n", intrinsics_orig)
             print("Scaling factors:", scale_w, scale_h)
             print("Rescaled Intrinsics:\n", intrinsics_rescaled)
             # Optionally raise an error or return NaN intrinsics
             # raise ValueError("Non-finite intrinsics after rescaling")
             intrinsics_rescaled.fill(np.nan) # Fill with NaN to signal error downstream

        # --- Convert Image back to PIL ---
        try:
            image_out_pil = PIL.Image.fromarray(image_rescaled_np)
        except Exception as e:
             raise RuntimeError(f"Could not convert rescaled numpy image back to PIL for {info}: {e}")

        # --- Return Results ---
        # Return None for depthmap as this simplified version doesn't handle it.
        # The calling function (__getitem__) needs to handle None depth.
        depthmap_out_np = None
        intrinsics_out_np = intrinsics_rescaled.astype(np.float32)

        # Final check on output PIL size
        final_w_pil, final_h_pil = image_out_pil.size
        if final_w_pil != target_w or final_h_pil != target_h:
             print(f"!!! ERROR FINAL CHECK ({info}): Simplified output PIL size {(final_w_pil, final_h_pil)} != Target resolution {(target_w, target_h)}")

        return image_out_pil, depthmap_out_np, intrinsics_out_np

# ==============================================================================
# Helper Functions (Need to be defined or imported)
# ==============================================================================

def is_good_type(key, v):
    """ returns (is_good, err_msg) - ensure it handles types correctly """
    if v is None: return True, None # Allow None
    if isinstance(v, (str, int, tuple)): return True, None
    # Check for common array/tensor types
    if hasattr(v, 'dtype'):
         # Allow common numeric and bool types
         allowed_dtypes = [np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_,
                           torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.bool]
         if v.dtype in allowed_dtypes:
             return True, None
         else:
             return False, f"unsupported dtype={v.dtype}"
    return False, f"unsupported type={type(v)}"


def view_name(view, batch_index=None):
    # (Unchanged from original, assumes 'dataset', 'label', 'instance' keys)
    def sel(x): return x[batch_index] if batch_index is not None and isinstance(x, (list, tuple, np.ndarray, torch.Tensor)) and len(x) > batch_index else x
    try:
        db = sel(view.get('dataset', 'UnknownDB'))
        label = sel(view.get('label', 'UnknownLabel'))
        instance = sel(view.get('instance', 'UnknownInstance'))
        return f"{db}/{label}/{instance}"
    except Exception: # Catch potential errors during selection/formatting
        return "InvalidViewName"


def transpose_to_landscape(view):
    """Transposes image, depth, and intrinsics if original shape was portrait."""
    if 'true_shape' not in view: return # Cannot determine original orientation

    height, width = view['true_shape'] # Original H, W

    if width < height: # Only transpose if original was portrait
        # Image transpose (assuming Tensor C, H, W after transform)
        if 'img' in view and isinstance(view['img'], torch.Tensor) and view['img'].ndim == 3:
            img_c, img_h, img_w = view['img'].shape
            # Check if current shape matches ORIGINAL H, W before swapping axes
            if img_h == height and img_w == width:
                 view['img'] = view['img'].permute(0, 2, 1) # Swap H and W -> C, W, H

        # Depth transpose (handle numpy H,W or 1,H,W)
        if 'depth' in view and view['depth'] is not None and isinstance(view['depth'], np.ndarray):
            if view['depth'].ndim == 2 and view['depth'].shape == (height, width):
                view['depth'] = view['depth'].swapaxes(0, 1) # Swap H, W -> W, H
            elif view['depth'].ndim == 3 and view['depth'].shape[1:] == (height, width): # Shape (1, H, W)
                 view['depth'] = view['depth'].swapaxes(1, 2) # Swap H, W -> (1, W, H)

        # Intrinsics adjustment
        if 'camera_intrinsics' in view and isinstance(view['camera_intrinsics'], np.ndarray):
            K = view['camera_intrinsics']
            # Check if already adjusted - avoid double swapping
            # This check is tricky, maybe rely on true_shape comparison?
            # Let's assume it needs swapping if width < height
            # Swap fx, fy
            K[..., 0, 0], K[..., 1, 1] = K[..., 1, 1].copy(), K[..., 0, 0].copy() # Use copy
            # Swap cx, cy
            K[..., 0, 2], K[..., 1, 2] = K[..., 1, 2].copy(), K[..., 0, 2].copy() # Use copy
            view['camera_intrinsics'] = K

        # Optionally update 'true_shape' to reflect the transposed state, though
        # keeping the original might be more informative. No change here for now.