# import os.path as osp
# import numpy as np
# from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
# from reloc3r.utils.image import imread_cv2
# import cv2
# import traceback
# import PIL

# DATA_ROOT = '/cis/home/cpeng/dust3r/data/scannetpp_processed' 


# class ScanNetpp(BaseStereoViewDataset):
#     """
#     Dataset class for ScanNet++.
#     Inherits from BaseStereoViewDataset and implements _get_views
#     to load specific data (color, depth, pose, intrinsics) for a pair of views.
#     The base class handles __getitem__, processing, and data transformations.
#     """
#     def __init__(self, *args, root_dir=None, **kwargs):
#         """
#         Initializes the ScanNetpp dataset.

#         Args:
#             *args: Positional arguments passed to the base class.
#             root_dir (str, optional): Path to the ScanNet++ dataset root.
#                                      Overrides the global DATA_ROOT if provided. Defaults to None.
#             **kwargs: Keyword arguments passed to the base class (e.g., split, resolution, transform).
#         """
#         # Prefer explicit root_dir argument over global variable
#         self.ROOT = root_dir if root_dir is not None else DATA_ROOT
#         if not osp.isdir(self.ROOT):
#              # Use f-string for cleaner formatting
#              raise FileNotFoundError(f"ScanNet++ DATA_ROOT not found at: {self.ROOT}")
#         print(f"[ScanNetpp __init__] Using data root: {self.ROOT}")

#         # Call base class init *AFTER* setting self.ROOT if base init needs it,
#         # or *BEFORE* if base init doesn't depend on self.ROOT but sets other necessary attrs (like self.split).
#         # Let's assume base init sets self.split, so call it first.
#         super().__init__(*args, **kwargs) # Call base class init

#         current_split = getattr(self, 'split', 'unknown')
#         # Optional: Add checks/warnings based on split if needed

#         # Load metadata in init for efficiency
#         try:
#             self._load_data()
#             print(f"[ScanNetpp __init__] Successfully loaded metadata for split '{current_split}'. Found {len(self.pairs)} pairs.")
#         except Exception as e:
#             print(f"[ERROR ScanNetpp __init__] Failed to load metadata: {e}")
#             # Re-raise the exception to stop initialization if metadata fails
#             raise e

#     def _load_data(self):
#         """Loads the metadata file containing scene information, image paths, pairs, etc."""
#         # Construct metadata path based on the determined root
#         # Adapt filename if metadata is split-specific
#         metadata_path = osp.join(self.ROOT, 'all_metadata.npz')
#         if not osp.exists(metadata_path):
#             raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
#         try:
#             with np.load(metadata_path) as data:
#                 self.scenes = data['scenes'] # List or array of scene names/paths relative to ROOT
#                 self.sceneids = data['sceneids'] # Array mapping image index to scene index
#                 self.images = data['images'] # List or array of image basenames (e.g., 'frame_00100')
#                 self.intrinsics = data['intrinsics'].astype(np.float32) # Array of intrinsics (N, 3, 3) or (N, 4) etc.
#                 self.trajectories = data['trajectories'].astype(np.float32) # Array of World-to-Camera poses (N, 4, 4)
#                 # Ensure pairs are integers and only take first two columns if more exist
#                 self.pairs = data['pairs'][:, :2].astype(int) # Array of paired image indices (M, 2)
#         except Exception as e:
#              print(f"[ERROR ScanNetpp _load_data] Error loading metadata from {metadata_path}: {e}")
#              raise # Re-raise

#     def __len__(self):
#         """Returns the number of image pairs in the dataset."""
#         # Length is determined by the number of pairs found in metadata
#         if not hasattr(self, 'pairs'):
#              print("[WARN ScanNetpp __len__] Metadata (self.pairs) not loaded yet.")
#              return 0
#         return len(self.pairs)

#     # No __getitem__(self, idx) method here! Inherit from BaseStereoViewDataset.

#     def _get_views(self, idx, resolution, rng):
#         """
#         Loads the raw data for a specific pair index.
#         This method is called by the base class's __getitem__.

#         Args:
#             idx (int): The index of the image pair to load.
#             resolution (tuple): The target (W, H) resolution passed from the base class.
#             rng (np.random.Generator): Random number generator instance.

#         Returns:
#             list: A list containing two dictionaries, one for each view.
#                   Each dictionary should contain:
#                   - 'img': PIL Image object (raw loaded image)
#                   - 'depth': NumPy array (float32, H, W) or None if not available/loaded
#                   - 'camera_intrinsics': NumPy array (float32, 3, 3)
#                   - 'camera_pose': NumPy array (float32, 4, 4) World-to-Camera
#                   - 'dataset', 'label', 'instance': Metadata strings
#                   The base class __getitem__ will handle further processing like transforms.
#                   Returns an empty list [] on failure.
#         """
#         # <<< DEBUG >>>: Log entry into _get_views
#         # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, Target Resolution: {resolution}")

#         #try:
#             # Get the indices of the two images forming the pair
#         image_idx1, image_idx2 = self.pairs[idx]
#         # except IndexError:
#         #     print(f"[ERROR ScanNetpp _get_views] Index {idx} out of bounds for pairs (len {len(self.pairs)}).")
#         #     return [] # Returning empty list signals failure to the base __getitem__
#         # except TypeError:
#         #      # This might happen if self.pairs wasn't loaded correctly
#         #      print(f"[ERROR ScanNetpp _get_views] self.pairs is not loaded or not indexable for index {idx}.")
#         #      return []

#         views = []
#         processed_shapes = {'view1': {}, 'view2': {}} # To store shapes for comparison after processing

#         # Iterate through the two view indices for the pair
#         for i, view_idx in enumerate([image_idx1, image_idx2]):
#             view_label = f"view{i+1}" # 'view1' or 'view2'

#             try:
#                 # <<< DEBUG >>>: Log which specific view index is being processed
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, Processing {view_label} (view_idx: {view_idx})")

#                 # --- Get scene info and paths ---
#                 scene_id = self.sceneids[view_idx]
#                 # Use osp.normpath for cross-platform compatibility
#                 scene_dir = osp.normpath(osp.join(self.ROOT, self.scenes[scene_id]))
#                 basename = self.images[view_idx] # Filename without extension (e.g., 'frame_00100')

#                 # --- Load Intrinsics and Pose (make copies) ---
#                 intrinsics = self.intrinsics[view_idx].copy().astype(np.float32)
#                 camera_pose = self.trajectories[view_idx].copy().astype(np.float32) # World-to-Camera pose

#                 # --- Load Color Image ---
#                 color_path = osp.join(scene_dir, 'images', basename + '.jpg')
#                 # <<< DEBUG >>>: Log exact path being loaded
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}: Loading color: {color_path}")
#                 # Use the imported robust imread_cv2 which handles paths and returns RGB uint8 numpy
#                 color_image_np = imread_cv2(color_path)
#                 if color_image_np is None:
#                     # Fail the whole pair immediately if a critical file is missing
#                     print(f"[ERROR ScanNetpp _get_views] Index: {idx}, {view_label}: Failed to load color image: {color_path}")
#                     return [] # Signal failure

#                 # <<< DEBUG >>>: Log raw color image shape
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}: Raw color shape: {color_image_np.shape}, dtype: {color_image_np.dtype}")

#                 # --- Load Depth Map ---
#                 depth_path = osp.join(scene_dir, 'depth', basename + '.png')
#                 depth_image_np = None # Initialize as None
#                 # <<< DEBUG >>>: Log attempt to load depth path
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}: Attempting depth: {depth_path}")
#                 if osp.exists(depth_path):
#                     # Read as is (e.g., 16-bit grayscale) using cv2
#                     depth_image_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
#                     if depth_image_raw is not None:
#                         # Convert to float32 and scale (ScanNet factor is typically 1000)
#                         depth_image_np = depth_image_raw.astype(np.float32) / 1000.0
#                         # <<< DEBUG >>>: Log raw depth shape and type
#                         # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}: Raw depth shape: {depth_image_np.shape}, dtype: {depth_image_np.dtype}")
#                     else:
#                         # This indicates a problem with the file or cv2 install
#                         print(f"[WARN ScanNetpp _get_views] Index: {idx}, {view_label}: cv2 failed to read depth (file exists): {depth_path}")
#                         # Continue without depth, it will be handled during processing check
#                 else:
#                     # <<< DEBUG >>>: Log clearly that depth file is missing
#                      print(f"[WARN ScanNetpp _get_views] Index: {idx}, {view_label}: Depth file not found: {depth_path}. Will proceed without depth.")

#                 # --- Apply Cropping and Resizing ---
#                 # Base class method _crop_resize_if_necessary is expected to handle numpy/PIL inputs
#                 # and return PIL Image, Numpy Depth (or None), Numpy Intrinsics
#                 # <<< DEBUG >>>: Log shapes and types BEFORE processing
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}, BEFORE proc - Color: {color_image_np.shape}/{color_image_np.dtype}, Depth: {depth_image_np.shape if depth_image_np is not None else 'None'}/{depth_image_np.dtype if depth_image_np is not None else 'N/A'}, Intrinsics: {intrinsics.shape}/{intrinsics.dtype}")

#                 try:
#                     # Call the base class's method to perform cropping and resizing
#                     processed_color_pil, processed_depth_np, processed_intrinsics_np = \
#                         self._crop_resize_if_necessary(
#                             color_image_np,     # Pass numpy array (H, W, C)
#                             depth_image_np,     # Pass numpy array (H, W) or None
#                             intrinsics,         # Pass numpy array (3, 3)
#                             resolution,         # Target resolution tuple (W, H)
#                             rng=rng,
#                             info=f"Idx:{idx}, {view_label}" # Pass info for debugging
#                         )

#                     # <<< DEBUG >>>: Log shapes/types/modes AFTER processing - FIXED PRINT STATEMENT
#                     color_size_str = f"{processed_color_pil.size}" if isinstance(processed_color_pil, PIL.Image.Image) else "N/A (Not PIL)"
#                     color_mode_str = f"{processed_color_pil.mode}" if isinstance(processed_color_pil, PIL.Image.Image) else "N/A (Not PIL)"
#                     depth_shape_str = f"{processed_depth_np.shape}" if processed_depth_np is not None else "None"
#                     depth_dtype_str = f"{processed_depth_np.dtype}" if processed_depth_np is not None else "N/A"
#                     intrinsics_shape_str = f"{processed_intrinsics_np.shape}"
#                     intrinsics_dtype_str = f"{processed_intrinsics_np.dtype}"

#                     # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}, AFTER proc - "
#                     #       f"Color: size={color_size_str}/mode={color_mode_str}, "
#                     #       f"Depth: {depth_shape_str}/{depth_dtype_str}, "
#                     #       f"Intrinsics: {intrinsics_shape_str}/{intrinsics_dtype_str}")


#                     # --- Store shapes/sizes for final comparison check ---
#                     processed_shapes[view_label]['img'] = processed_color_pil.size if isinstance(processed_color_pil, PIL.Image.Image) else None # Store (W, H) tuple
#                     processed_shapes[view_label]['depth'] = processed_depth_np.shape if processed_depth_np is not None else None
#                     processed_shapes[view_label]['camera_intrinsics'] = processed_intrinsics_np.shape
#                     processed_shapes[view_label]['camera_pose'] = camera_pose.shape # Original pose shape

#                     # --- Additional Sanity Checks After Processing (Optional but Recommended) ---
#                     if not isinstance(processed_color_pil, PIL.Image.Image):
#                         print(f"[!!!WARN!!! ScanNetpp _get_views] Index: {idx}, {view_label}: Processed color is not a PIL Image!")
#                     if processed_depth_np is not None and not isinstance(processed_depth_np, np.ndarray):
#                          print(f"[!!!WARN!!! ScanNetpp _get_views] Index: {idx}, {view_label}: Processed depth is not a NumPy array!")
#                     if not isinstance(processed_intrinsics_np, np.ndarray):
#                          print(f"[!!!WARN!!! ScanNetpp _get_views] Index: {idx}, {view_label}: Processed intrinsics is not a NumPy array!")

#                     # Check if processed shapes match the target resolution
#                     # Note: resolution is (W, H), PIL size is (W, H), numpy shape is often (H, W) or (..., H, W)
#                     target_w, target_h = resolution
#                     if isinstance(processed_color_pil, PIL.Image.Image):
#                          proc_w, proc_h = processed_color_pil.size
#                          if not (proc_w == target_w and proc_h == target_h):
#                               print(f"[!!!WARN!!! ScanNetpp _get_views] Index: {idx}, {view_label}: Processed color size {(proc_w, proc_h)} does not match target resolution {resolution}!")
#                     if processed_depth_np is not None:
#                          # Check last two dimensions for H, W
#                          proc_depth_h, proc_depth_w = processed_depth_np.shape[-2:]
#                          if not (proc_depth_w == target_w and proc_depth_h == target_h):
#                               print(f"[!!!WARN!!! ScanNetpp _get_views] Index: {idx}, {view_label}: Processed depth shape {processed_depth_np.shape} does not match target resolution {resolution}!")


#                 except Exception as proc_e:
#                      # Catch errors specifically from the processing step
#                      print(f"[ERROR ScanNetpp _get_views] Index: {idx}, {view_label}: Error during _crop_resize_if_necessary: {proc_e}")
#                      traceback.print_exc() # Print full traceback for debugging
#                      return [] # Fail pair on processing error


#                 # --- Assemble view data dictionary to be returned to base __getitem__ ---
#                 view_data = dict(
#                     img=processed_color_pil,           # PIL Image
#                     depth=processed_depth_np,          # NumPy array (H, W or similar) or None
#                     camera_intrinsics=processed_intrinsics_np.astype(np.float32), # NumPy array (3, 3)
#                     camera_pose=camera_pose.astype(np.float32),             # NumPy array (4, 4)
#                     dataset='ScanNet++',                # Metadata
#                     label=osp.normpath(self.scenes[scene_id]) + '_' + basename,
#                     instance=f'{idx}_{view_idx}',       # Unique instance identifier per view
#                 )

#                 # <<< DEBUG >>>: Log the dictionary just before appending (Optional)
#                 # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, {view_label}: Appending view_data (types):")
#                 # for key, value in view_data.items():
#                 #    print(f"  '{key}': {type(value)}")

#                 views.append(view_data)

#             except Exception as e:
#                 # Catch any other unexpected errors during loading/processing for a single view_idx
#                 print(f"[ERROR ScanNetpp _get_views] Index: {idx}, Unhandled error processing {view_label} (view_idx {view_idx}): {e}")
#                 traceback.print_exc()
#                 return [] # Fail the whole pair

#         # --- Final Checks before returning the list of views ---
#         if len(views) != 2:
#             # This case should ideally be caught earlier, but double-check
#             print(f"[ERROR ScanNetpp _get_views] Index: {idx}, Failed to produce 2 views (produced {len(views)}).")
#             return []

#         # <<< DEBUG >>>: Compare final processed shapes/sizes between view1 and view2
#         shape_mismatch = False
#         # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, Final Shape/Size Comparison:")
#         # print(f"  View1 Shapes: {processed_shapes['view1']}")
#         # print(f"  View2 Shapes: {processed_shapes['view2']}")
#         for key in ['img', 'depth', 'camera_intrinsics', 'camera_pose']:
#             shape1 = processed_shapes['view1'].get(key)
#             shape2 = processed_shapes['view2'].get(key)
#             if shape1 != shape2:
#                  # Allow None == None for depth
#                  if not (key == 'depth' and shape1 is None and shape2 is None):
#                      print(f"[!!! ScanNetpp _get_views !!!] Index: {idx}, MISMATCH in '{key}' shape/size: {shape1} vs {shape2}")
#                      shape_mismatch = True # Mark potential issue for collate_fn

#         # Optional: Raise error immediately if mismatch found during debugging
#         # if shape_mismatch:
#         #     raise ValueError(f"Shape/Size mismatch detected for index {idx} in ScanNetpp._get_views. Check processing logic.")

#         # <<< DEBUG >>>: Log successful completion for this index
#         # print(f"[DEBUG ScanNetpp _get_views] Index: {idx}, Successfully processed 2 views.")

#         return views # Return list of two dictionaries (containing PIL image, numpy arrays)


# dataset.py (Combined ScanNetpp and BaseStereoViewDataset with Simplified Preprocessing)

import os.path as osp
import numpy as np
import torch
import PIL # Import PIL for Image type check
import cv2 # Import OpenCV for resizing
import traceback # For detailed error logging
from torch.utils.data import Dataset # Assuming EasyDataset inherits from this

# Assuming these utils are available in your project structure
from reloc3r.utils.image import imread_cv2
from reloc3r.datasets.utils.transforms import ImgNorm # Default image transform
# Import the specific cropping functions if the simplified version needs removal later
# import reloc3r.datasets.utils.cropping as cropping
# from reloc3r.losses_helpers import ensure_4x4 # Import if needed for pose check
# from .easy_dataset import EasyDataset # Assuming EasyDataset is defined elsewhere

# Placeholder for EasyDataset if not defined - Replace with your actual EasyDataset import
class EasyDataset(Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # Add any necessary EasyDataset initialization here
        self.scenes = [] # Example attribute

    def __len__(self):
        # Placeholder length - subclasses should override or define self.scenes/self.pairs etc.
        return 0

# Placeholder for DATA_ROOT - Define it according to your environment
DATA_ROOT = '/cis/home/cpeng/dust3r/data/scannetpp_processed' 
if not osp.isdir(DATA_ROOT):
     print(f"Warning: Default DATA_ROOT '{DATA_ROOT}' not found. Ensure it's set correctly.")

# ==============================================================================
# Base Class (with SIMPLIFIED preprocessor)
# ==============================================================================

class BaseStereoViewDataset (EasyDataset):
    """
    Base class for stereo view datasets. Handles __getitem__ logic,
    resolution management, and basic data processing.
    Relies on subclass implementing _get_views.
    Includes a SIMPLIFIED _crop_resize_if_necessary for debugging.
    """

    def __init__(self, *, # only keyword arguments
                 split=None,
                 resolution=None,  # (width, height) or list of [(width,height), ...]
                 transform=ImgNorm, # Applied only to image
                 aug_crop=0, # Keep augmentation crop param, though simplified func doesn't use it
                 seed=None):
        super().__init__(split=split) # Pass relevant args to EasyDataset if needed
        self.num_views = 2
        self.split = split
        self._set_resolutions(resolution)

        self.transform = transform
        if isinstance(self.transform, str):
            try:
                self.transform = eval(self.transform)
            except Exception as e:
                 raise ValueError(f"Could not evaluate transform string: {self.transform}") from e
        if not callable(self.transform):
             raise TypeError(f"Transform must be callable, got {type(self.transform)}")

        self.aug_crop = aug_crop # Stored but unused by simplified preprocessor
        self.seed = seed
        self._rng = None # Initialize RNG holder

    def _set_resolutions(self, resolutions):
        """Sets and validates target output resolutions."""
        if resolutions is None: raise ValueError('Resolution must be defined')
        if not isinstance(resolutions, list): resolutions = [resolutions]
        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int): width = height = resolution
            elif isinstance(resolution, (tuple, list)) and len(resolution) == 2: width, height = resolution
            else: raise TypeError(f"Resolution must be int or tuple/list of 2 ints, got {resolution}")

            if not (isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0):
                 raise ValueError(f"Width and height must be positive integers, got W={width}, H={height}")

            # Store as landscape (W, H) where W >= H
            if width < height:
                 print(f"Warning: Resolution {width}x{height} is portrait, storing as landscape {height}x{width}.")
                 width, height = height, width
            self._resolutions.append((width, height))
        print(f"Dataset configured with target landscape resolutions: {self._resolutions}")


    def __len__(self):
        # Subclass should define how length is determined (e.g., len(self.pairs))
        raise NotImplementedError("Subclass must implement __len__")

    def get_stats(self):
        try:
             return f"{len(self)} items/pairs"
        except TypeError:
             return "Length not available"

    def __repr__(self):
        resolutions_str = '['+';'.join(f'{w}x{h}' for w, h in self._resolutions)+']'
        transform_name = getattr(self.transform, '__name__', str(self.transform))
        return f"{type(self).__name__}({self.get_stats()}, split={self.split}, seed={self.seed}, resolutions={resolutions_str}, transform={transform_name}, aug_crop={self.aug_crop})"

    def _get_views(self, idx, resolution, rng):
        """Subclass MUST implement this to load raw view data."""
        raise NotImplementedError

    def __getitem__(self, idx):
        # Handle potential tuple index from sampler
        if isinstance(idx, tuple):
            idx, ar_idx = idx
        else:
            ar_idx = 0 # Assume first resolution if index is scalar
            if len(self._resolutions) > 1:
                print(f"Warning: Received scalar index {idx} but multiple resolutions exist. Using resolution 0: {self._resolutions[0]}.")
        if ar_idx >= len(self._resolutions):
             raise IndexError(f"Resolution index {ar_idx} out of bounds for {len(self._resolutions)} resolutions.")

        # Setup RNG for this item
        if self.seed is not None:
            current_seed = self.seed + idx
            self._rng = np.random.default_rng(seed=current_seed)
        elif self._rng is None: # Initialize worker-specific RNG once
             worker_info = torch.utils.data.get_worker_info()
             base_seed = torch.initial_seed()
             worker_id = worker_info.id if worker_info else 0
             # Create a seed potentially unique to worker and item index
             # Note: torch.initial_seed() might be the same across workers if not set carefully
             # Using a combination with worker_id and idx provides better randomness per item across workers.
             current_seed = base_seed + worker_id * 1000000 + idx # Example seeding
             self._rng = np.random.default_rng(seed=current_seed)
             # print(f"Worker {worker_id} initialized RNG with seed based on {base_seed}") # Debug

        # Get target resolution for this item
        resolution = self._resolutions[ar_idx] # (W, H) landscape format

        # --- Call Subclass Implementation ---
        try:
            views = self._get_views(idx, resolution, self._rng)
        except NotImplementedError:
            raise # Re-raise if subclass didn't implement it
        except Exception as e:
             print(f"Error in _get_views for index {idx}: {e}")
             traceback.print_exc()
             # Return None or raise error? Returning None might cause issues in collate_fn
             # It's often better to raise the error to stop problematic data loading.
             raise RuntimeError(f"Failed to get views for index {idx}") from e

        if not isinstance(views, list) or len(views) != self.num_views:
             raise ValueError(f"_get_views for index {idx} must return a list of {self.num_views} dicts, got: {type(views)} len={len(views) if isinstance(views, list) else 'N/A'}")

        # --- Process Views ---
        processed_views = []
        for v_idx, view_data in enumerate(views):
            view_label = f"view{v_idx+1}" # For logging

            if not isinstance(view_data, dict):
                raise TypeError(f"Item {v_idx} in list from _get_views (index {idx}) is not a dict.")

            view_data['idx'] = (idx, ar_idx, v_idx) # Store full index info

            # --- Mandatory fields: Image, Intrinsics, Pose ---
            if 'img' not in view_data or view_data['img'] is None: raise KeyError(f"'img' missing or None in {view_label} for index {idx}")
            if 'camera_intrinsics' not in view_data or view_data['camera_intrinsics'] is None: raise KeyError(f"'camera_intrinsics' missing or None in {view_label} for index {idx}")
            if 'camera_pose' not in view_data or view_data['camera_pose'] is None: raise KeyError(f"'camera_pose' missing or None in {view_label} for index {idx}")

            # --- Store true shape (before transform) ---
            if isinstance(view_data['img'], PIL.Image.Image):
                 width, height = view_data['img'].size
            elif isinstance(view_data['img'], np.ndarray):
                 height, width = view_data['img'].shape[:2]
            else:
                 raise TypeError(f"Unsupported type for view_data['img'] before transform: {type(view_data['img'])}")
            view_data['true_shape'] = np.array([height, width], dtype=np.int32) # Store original H, W

            # --- Transform Image ---
            try:
                 # Ensure image is PIL before transform
                 if not isinstance(view_data['img'], PIL.Image.Image):
                     view_data['img'] = PIL.Image.fromarray(view_data['img'])
                 view_data['img'] = self.transform(view_data['img']) # Expects PIL, returns Tensor
            except Exception as e:
                 raise RuntimeError(f"Error applying transform to image ({view_label}, index {idx}): {e}") from e
            if not isinstance(view_data['img'], torch.Tensor):
                 raise TypeError(f"Transform did not return a torch.Tensor for image ({view_label}, index {idx})")

            # --- Process Intrinsics ---
            try:
                view_data['camera_intrinsics'] = view_data['camera_intrinsics'].astype(np.float32)
                if view_data['camera_intrinsics'].shape != (3, 3):
                    raise ValueError(f"Intrinsics shape incorrect: {view_data['camera_intrinsics'].shape}")
                if not np.isfinite(view_data['camera_intrinsics']).all():
                     raise ValueError("NaN/Inf found in camera_intrinsics.")
            except Exception as e:
                raise ValueError(f"Error processing camera_intrinsics ({view_label}, index {idx}): {e}") from e

            # --- Process Pose ---
            try:
                 # Assuming losses_helpers.ensure_4x4 is available or implement basic check
                 pose = view_data['camera_pose']
                 if not isinstance(pose, np.ndarray): pose = np.array(pose) # Ensure numpy
                 if pose.shape != (4, 4):
                      # Try to handle 3x4 pose by adding [0,0,0,1] row
                      if pose.shape == (3, 4):
                           pose = np.vstack((pose, [[0.0, 0.0, 0.0, 1.0]]))
                      else:
                           raise ValueError(f"Pose shape incorrect: {pose.shape}")
                 view_data['camera_pose'] = pose.astype(np.float32)
                 if not np.isfinite(view_data['camera_pose']).all():
                     raise ValueError("NaN/Inf found in camera_pose.")
            except Exception as e:
                 raise ValueError(f"Error processing camera_pose ({view_label}, index {idx}): {e}") from e


            # --- Process Depth (if exists) ---
            if 'depth' in view_data and view_data['depth'] is not None:
                try:
                    if not isinstance(view_data['depth'], np.ndarray):
                        view_data['depth'] = np.array(view_data['depth'])
                    view_data['depth'] = view_data['depth'].astype(np.float32)
                    # Check if depth is finite (optional, can be slow)
                    # if not np.isfinite(view_data['depth']).all():
                    #     print(f"Warning: NaN/Inf found in depth map ({view_label}, index {idx}).")
                except Exception as e:
                    raise ValueError(f"Error processing depth ({view_label}, index {idx}): {e}") from e

            processed_views.append(view_data)

        # --- Apply Landscape Transpose ---
        # Needs to happen AFTER transform (for image tensor) and other processing
        for view in processed_views:
             transpose_to_landscape(view) # Apply to each view dict
             # Add RNG state after all modifications for reproducibility check
             view['rng'] = int.from_bytes(self._rng.bytes(8), 'big') # Use 8 bytes for wider range

             # --- Final Shape Check (Image vs Depth if Depth exists) ---
             if 'depth' in view and view['depth'] is not None:
                  img_h, img_w = view['img'].shape[-2:] # Get H, W from Tensor C, H, W
                  # Depth should now be numpy array (H, W) after transpose (if needed)
                  if view['depth'].ndim == 2:
                       depth_h, depth_w = view['depth'].shape
                  elif view['depth'].ndim == 3 and view['depth'].shape[0] == 1: # Handle (1, H, W)
                       depth_h, depth_w = view['depth'].shape[1:]
                  else: # Should not happen if transpose is correct
                       depth_h, depth_w = -1, -1 # Indicate error

                  if img_h != depth_h or img_w != depth_w:
                       raise ValueError(f"Final shape mismatch after transpose: Depth ({depth_h}x{depth_w}) vs Img ({img_h}x{img_w}) in view index {view['idx']}")


        return processed_views


    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """
        SIMPLIFIED version for debugging: Rescales image and adjusts intrinsics.
        NO cropping, NO aspect ratio switching. Assumes target resolution is landscape.
        Now correctly handles depthmap input and returns it (rescaled with NEAREST).

        Args:
            image (np.ndarray or PIL.Image): Input image.
            depthmap (np.ndarray or None): Input depth map.
            intrinsics (np.ndarray): Input intrinsics (3x3).
            resolution (tuple): Target (Width, Height) landscape resolution.
            rng: Unused in this simplified version.
            info: Debugging info string.

        Returns:
            tuple: (processed_image_pil, processed_depthmap_np_float32 | None, processed_intrinsics_np_float32)
        """
        print(f"--- Using SIMPLIFIED _crop_resize_if_necessary for {info} ---")

        target_w, target_h = resolution
        if target_w < target_h:
             print(f"Warning ({info}): Simplified version expects landscape resolution (W>=H). Got {resolution}. Using as is.")

        # --- Ensure input image is NumPy ---
        if isinstance(image, PIL.Image.Image):
            image_np = np.array(image)
        elif isinstance(image, np.ndarray):
            image_np = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        H_orig, W_orig = image_np.shape[:2]
        intrinsics_orig = intrinsics.copy()
        has_depth = depthmap is not None

        if H_orig <= 0 or W_orig <= 0: raise ValueError(f"Invalid original dims: {W_orig}x{H_orig}")
        if not np.all(np.isfinite(intrinsics_orig)): raise ValueError(f"NaN/Inf in input intrinsics for {info}")
        if has_depth:
             if not isinstance(depthmap, np.ndarray): raise TypeError(f"Input depthmap must be NumPy array, got {type(depthmap)}")
             if depthmap.shape[:2] != (H_orig, W_orig): raise ValueError(f"Depth/Image shape mismatch: {depthmap.shape[:2]} vs {(H_orig, W_orig)}")
             # Optional check for depth finiteness
             # if not np.all(np.isfinite(depthmap)): print(f"Warning ({info}): Input depthmap contains NaN/Inf.")


        # --- Calculate Scaling Factors ---
        scale_w = target_w / W_orig
        scale_h = target_h / H_orig

        # --- Rescale Image and Depth using OpenCV ---
        target_size_cv2 = (target_w, target_h)
        try:
            image_rescaled_np = cv2.resize(image_np, target_size_cv2, interpolation=cv2.INTER_LINEAR) # Use Linear for speed/simplicity
            if has_depth:
                depth_rescaled_np = cv2.resize(depthmap, target_size_cv2, interpolation=cv2.INTER_NEAREST)
            else:
                depth_rescaled_np = None
        except Exception as e:
            raise RuntimeError(f"Error during simplified cv2.resize for {info} to {target_size_cv2}: {e}") from e

        # --- Adjust Intrinsics for Scaling ONLY ---
        intrinsics_rescaled = intrinsics_orig.copy()
        intrinsics_rescaled[0, 0] *= scale_w  # fx
        intrinsics_rescaled[1, 1] *= scale_h  # fy
        intrinsics_rescaled[0, 2] *= scale_w  # cx
        intrinsics_rescaled[1, 2] *= scale_h  # cy

        # --- Sanity check ---
        if not np.all(np.isfinite(intrinsics_rescaled)):
             print(f"!!! WARNING ({info}): NaN/Inf detected in RESCALED intrinsics!")
             intrinsics_rescaled.fill(np.nan) # Signal error


        # --- Convert Image back to PIL ---
        try:
            image_out_pil = PIL.Image.fromarray(image_rescaled_np)
        except Exception as e:
             raise RuntimeError(f"Could not convert rescaled numpy image back to PIL for {info}: {e}") from e

        # --- Prepare Depth Output ---
        depthmap_out_np = depth_rescaled_np.astype(np.float32) if has_depth else None

        # --- Prepare Intrinsics Output ---
        intrinsics_out_np = intrinsics_rescaled.astype(np.float32)

        return image_out_pil, depthmap_out_np, intrinsics_out_np


# ==============================================================================
# ScanNet++ Dataset Implementation (using the base class)
# ==============================================================================

class ScanNetpp(BaseStereoViewDataset):
    """
    Dataset class for ScanNet++.
    """
    def __init__(self, *args, root_dir=None, **kwargs):
        """ Initializes the ScanNetpp dataset. """
        # Set root directory BEFORE calling super().__init__ if base needs it
        self.ROOT = root_dir if root_dir is not None else DATA_ROOT
        if not osp.isdir(self.ROOT):
             raise FileNotFoundError(f"ScanNet++ DATA_ROOT not found at: {self.ROOT}")
        print(f"[ScanNetpp __init__] Using data root: {self.ROOT}")

        # Call base class init (passes args like split, resolution, etc.)
        super().__init__(*args, **kwargs)

        # Load metadata specific to this dataset
        try:
            self._load_data()
            print(f"[ScanNetpp __init__] Loaded metadata. Found {len(self.pairs)} pairs for split '{self.split}'.")
        except Exception as e:
            print(f"[ERROR ScanNetpp __init__] Failed to load metadata: {e}")
            raise e

    def _load_data(self):
        """Loads ScanNet++ specific metadata."""
        metadata_path = osp.join(self.ROOT, 'all_metadata.npz')
        if not osp.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        try:
            # Use 'with' statement for automatic closing
            with np.load(metadata_path) as data:
                # Check if keys exist before assigning
                required_keys = ['scenes', 'sceneids', 'images', 'intrinsics', 'trajectories', 'pairs']
                for key in required_keys:
                    if key not in data:
                         raise KeyError(f"Metadata file missing required key: '{key}'")

                self.scenes = data['scenes']
                self.sceneids = data['sceneids']
                self.images = data['images']
                self.intrinsics = data['intrinsics'].astype(np.float32)
                self.trajectories = data['trajectories'].astype(np.float32) # World->Cam
                self.pairs = data['pairs'][:, :2].astype(int) # Ensure M x 2 shape
        except Exception as e:
             print(f"[ERROR ScanNetpp _load_data] Error loading data from {metadata_path}: {e}")
             raise

    def __len__(self):
        """Returns the number of pairs."""
        # Ensure pairs attribute exists after loading
        return len(getattr(self, 'pairs', []))

    def _get_views(self, idx, resolution, rng):
        """ Loads raw data (img, depth, intrinsics, pose) for a pair. """
        if not hasattr(self, 'pairs') or idx >= len(self.pairs):
             raise IndexError(f"Index {idx} out of bounds for pairs (len {len(self.pairs)}).")

        image_idx1, image_idx2 = self.pairs[idx]
        views = []

        for i, view_idx in enumerate([image_idx1, image_idx2]):
            view_label = f"view{i+1}"
            try:
                # --- Get metadata ---
                scene_id = self.sceneids[view_idx]
                scene_dir = osp.normpath(osp.join(self.ROOT, self.scenes[scene_id]))
                basename = self.images[view_idx]

                # --- Load Intrinsics and Pose (copy to avoid modifying cached data) ---
                intrinsics_raw = self.intrinsics[view_idx].copy()
                camera_pose_raw = self.trajectories[view_idx].copy() # World-to-Camera

                # --- Load Color Image ---
                color_path = osp.join(scene_dir, 'images', basename + '.jpg')
                color_image_np = imread_cv2(color_path) # Assumes returns HxWx3 RGB uint8
                if color_image_np is None:
                    raise IOError(f"Failed to load color image: {color_path}")

                # --- Load Depth Map ---
                depth_path = osp.join(scene_dir, 'depth', basename + '.png')
                depth_image_np = None # Default to None
                if osp.exists(depth_path):
                    depth_image_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
                    if depth_image_raw is not None:
                        depth_image_np = depth_image_raw.astype(np.float32) / 1000.0
                        if not np.all(np.isfinite(depth_image_np)):
                             # Handle non-finite depth: maybe replace with 0 or a large value? Or keep NaN?
                             # Replacing with 0 might be safer for downstream processing.
                             print(f"Warning ({view_label}, Idx {idx}, ViewIdx {view_idx}): NaN/Inf in raw depth map. Replacing with 0.")
                             depth_image_np = np.nan_to_num(depth_image_np, nan=0.0, posinf=0.0, neginf=0.0)
                    else:
                        print(f"Warning ({view_label}, Idx {idx}, ViewIdx {view_idx}): cv2 failed to read depth: {depth_path}")
                # else:
                     # print(f"Debug ({view_label}, Idx {idx}, ViewIdx {view_idx}): Depth file not found: {depth_path}")


                # --- Apply Simplified Preprocessing (Scaling only) ---
                # Pass Numpy image, Numpy depth (or None), Numpy intrinsics
                processed_color_pil, processed_depth_np, processed_intrinsics_np = \
                    self._crop_resize_if_necessary(
                        color_image_np,         # Pass Numpy image
                        depth_image_np,         # Pass Numpy depth (or None)
                        intrinsics_raw,         # Pass Numpy intrinsics
                        resolution,             # Target (W, H)
                        rng=rng,                # Pass RNG
                        info=f"Idx:{idx}, {view_label}"
                    )

                # --- Assemble view dictionary ---
                view_data = dict(
                    img=processed_color_pil,    # PIL Image (resized)
                    depth=processed_depth_np,   # Numpy array (resized, float32) or None
                    camera_intrinsics=processed_intrinsics_np, # Numpy array (adjusted, float32)
                    camera_pose=camera_pose_raw, # Numpy array (original, float32)
                    dataset='ScanNet++',
                    label=osp.normpath(self.scenes[scene_id]) + '_' + basename,
                    instance=f'{idx}_{view_idx}',
                )
                views.append(view_data)

            except Exception as e:
                 print(f"ERROR processing {view_label} for pair index {idx} (view index {view_idx}): {e}")
                 traceback.print_exc()
                 return [] # Fail the pair if any view has an error

        return views

# ==============================================================================
# Helper functions needed by BaseStereoViewDataset (ensure they are defined)
# ==============================================================================
def is_good_type(key, v):
    """ Basic type check for dataset items. """
    if v is None: return True, None
    if isinstance(v, (str, int, tuple)): return True, None
    if hasattr(v, 'dtype'):
         allowed_dtypes = [np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_,
                           torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.bool]
         if v.dtype in allowed_dtypes: return True, None
         else: return False, f"unsupported dtype={v.dtype}"
    # Allow PIL Images
    if isinstance(v, PIL.Image.Image): return True, None
    return False, f"unsupported type={type(v)}"

def view_name(view, batch_index=None):
    """ Generates a descriptive name for a view. """
    # Simplified version assuming view is a dict and keys exist
    try:
        db = view.get('dataset', 'DB')
        lbl = view.get('label', 'Lbl')
        inst = view.get('instance', 'Inst')
        return f"{db}/{lbl}/{inst}"
    except Exception:
        return "InvalidViewName"

def transpose_to_landscape(view):
    """ Transposes image (Tensor), depth (Numpy), and intrinsics (Numpy) if original was portrait. """
    if 'true_shape' not in view:
        print("Warning: 'true_shape' not in view dict, cannot perform landscape transpose.")
        return

    height, width = view['true_shape'] # Original H, W

    if width < height: # Only transpose if original was portrait
        # --- Image Transpose (Tensor C, H, W -> C, W, H) ---
        if 'img' in view and isinstance(view['img'], torch.Tensor) and view['img'].ndim == 3:
            img_c, img_h, img_w = view['img'].shape
            if img_h == height and img_w == width: # Check if current shape matches original portrait
                view['img'] = view['img'].permute(0, 2, 1).contiguous() # Swap H, W and make contiguous
                # print(f"Debug: Transposed image for {view_name(view)} from {img_h}x{img_w} to {view['img'].shape}")
            elif img_h != width or img_w != height: # Check if it's already landscape but doesn't match swapped dims
                 print(f"Warning: Image shape {view['img'].shape} doesn't match original portrait shape ({height}x{width}) or expected landscape shape ({width}x{height}) during transpose for {view_name(view)}. Skipping image transpose.")

        # --- Depth Transpose (Numpy H, W -> W, H or 1,H,W -> 1,W,H) ---
        if 'depth' in view and view['depth'] is not None and isinstance(view['depth'], np.ndarray):
            if view['depth'].ndim == 2 and view['depth'].shape == (height, width):
                view['depth'] = view['depth'].swapaxes(0, 1).copy() # Add copy for safety
                # print(f"Debug: Transposed depth for {view_name(view)} from {(height, width)} to {view['depth'].shape}")
            elif view['depth'].ndim == 3 and view['depth'].shape[0] == 1 and view['depth'].shape[1:] == (height, width):
                 view['depth'] = view['depth'].swapaxes(1, 2).copy() # Add copy for safety
                 # print(f"Debug: Transposed depth (3D) for {view_name(view)} from {(1, height, width)} to {view['depth'].shape}")
            elif (view['depth'].ndim == 2 and view['depth'].shape != (width, height)) or \
                 (view['depth'].ndim == 3 and view['depth'].shape[1:] != (width, height)):
                 print(f"Warning: Depth shape {view['depth'].shape} doesn't match original portrait shape ({height}x{width}) or expected landscape shape ({width}x{height}) during transpose for {view_name(view)}. Skipping depth transpose.")


        # --- Intrinsics Adjustment ---
        if 'camera_intrinsics' in view and isinstance(view['camera_intrinsics'], np.ndarray):
            K = view['camera_intrinsics']
            # Check if intrinsics roughly correspond to original dimensions (fx ~ W, fy ~ H, cx ~ W/2, cy ~ H/2)
            # This is a heuristic to avoid double swapping if pre-processing already made it landscape
            should_swap = True # Assume swap needed unless evidence suggests otherwise
            # Example check (adjust thresholds as needed):
            # if abs(K[0,0] / width - K[1,1] / height) < 0.1 and abs(K[0,2] / width - 0.5) < 0.1 and abs(K[1,2] / height - 0.5) < 0.1:
                 # Intrinsics might already be landscape relative to original dims
                 # should_swap = False
                 # print(f"Debug: Intrinsics for {view_name(view)} seem potentially already landscape-adjusted relative to true_shape. Skipping swap.")

            if should_swap:
                # print(f"Debug: Swapping intrinsics for {view_name(view)}")
                # Swap fx, fy
                fx, fy = K[0, 0].copy(), K[1, 1].copy()
                K[0, 0], K[1, 1] = fy, fx
                # Swap cx, cy
                cx, cy = K[0, 2].copy(), K[1, 2].copy()
                K[0, 2], K[1, 2] = cy, cx
                view['camera_intrinsics'] = K
            # else:
            #      print(f"Debug: Did NOT swap intrinsics for {view_name(view)}")