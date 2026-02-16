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
from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates


class BaseStereoViewDataset (EasyDataset):
    """ Define all basic options.

    Usage:
        class MyDataset (BaseStereoViewDataset):
            def _get_views(self, idx, rng):
                # overload here
                views = []
                views.append(dict(img=, ...))
                return views
    """

    def __init__(self, *,  # only keyword arguments
                 split=None,
                 resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
                 transform=ImgNorm,
                 aug_crop=False,
                 seed=None):
        self.num_views = 2
        self.split = split
        self._set_resolutions(resolution)

        self.transform = transform
        if isinstance(transform, str):
            transform = eval(transform)

        self.aug_crop = aug_crop
        self.seed = seed

    def __len__(self):
        return len(self.scenes)

    def get_stats(self):
        return f"{len(self)} pairs"

    def __repr__(self):
        resolutions_str = '['+';'.join(f'{w}x{h}' for w, h in self._resolutions)+']'
        return f"""{type(self).__name__}({self.get_stats()},
            {self.split=},
            {self.seed=},
            resolutions={resolutions_str},
            {self.transform=})""".replace('self.', '').replace('\n', '').replace('   ', '')

    def _get_views(self, idx, resolution, rng):
        raise NotImplementedError()

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            # the idx is specifying the aspect-ratio
            idx, ar_idx = idx
        else:
            assert len(self._resolutions) == 1, \
                f"Scalar index {idx} received, but multiple resolutions defined. Ensure BatchedRandomSampler is used or only one resolution is set."
            ar_idx = 0

        # set-up the rng
        if self.seed is not None:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, '_rng'):
            seed = torch.initial_seed()
            self._rng = np.random.default_rng(seed=seed)

        # over-loaded code
        resolution = self._resolutions[ar_idx]
        views = self._get_views(idx, resolution, self._rng)
        assert len(views) == self.num_views, f"Expected {self.num_views} views, got {len(views)}"

        # check data-types and process each view
        for v_idx, view in enumerate(views):
            if not isinstance(view, dict):
                raise TypeError(f"View {v_idx} from _get_views is not a dict, but {type(view)}")

            view['idx'] = (idx, ar_idx, v_idx)

            # Image Processing
            if 'img' not in view or view['img'] is None:
                raise KeyError(f"'img' missing or None in view {view_name(view)}")
            
            if not isinstance(view['img'], PIL.Image.Image):
                try:
                    view['img'] = PIL.Image.fromarray(view['img'])
                except Exception as e:
                    raise ValueError(f"Could not convert view['img'] to PIL Image for view {view_name(view)}: {e}")

            width, height = view['img'].size
            view['true_shape'] = np.int32((height, width))
            
            try:
                view['img'] = self.transform(view['img'])
            except Exception as e:
                raise ValueError(f"Error applying transform to image for view {view_name(view)}: {e}")

            # Intrinsics Check
            if 'camera_intrinsics' not in view or view['camera_intrinsics'] is None:
                raise KeyError(f"'camera_intrinsics' missing or None in view {view_name(view)}")
            view['camera_intrinsics'] = np.asarray(view['camera_intrinsics'], dtype=np.float32)
            if not np.isfinite(view['camera_intrinsics']).all():
                 raise ValueError(f'NaN/Inf in camera_intrinsics for view {view_name(view)}')

            # Pose Check
            if 'camera_pose' not in view or view['camera_pose'] is None:
                view['camera_pose'] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                view['camera_pose'] = np.asarray(view['camera_pose'], dtype=np.float32)
                if view['camera_pose'].shape != (4,4):
                    raise ValueError(f"camera_pose for view {view_name(view)} must be 4x4, got {view['camera_pose'].shape}")
                if not np.isfinite(view['camera_pose']).all():
                    raise ValueError(f'NaN/Inf in camera_pose for view {view_name(view)}')

            # Depthmap Check
            if 'depthmap' in view and view['depthmap'] is not None:
                if not isinstance(view['depthmap'], np.ndarray):
                    try:
                        view['depthmap'] = np.array(view['depthmap'], dtype=np.float32)
                    except Exception as e:
                        raise ValueError(f"Could not convert view['depthmap'] to NumPy array for {view_name(view)}: {e}")
                if view['depthmap'].dtype != np.float32:
                    view['depthmap'] = view['depthmap'].astype(np.float32)

            # Check all datatypes
            for key, val in view.items():
                if val is not None:
                    res, err_msg = is_good_type(key, val)
                    assert res, f"{err_msg} with {key}={type(val)} for view {view_name(view)}"
        
        # transpose to make sure all views are the same size
        for view in views:
            transpose_to_landscape(view)
            view['rng'] = int.from_bytes(self._rng.bytes(4), 'big')
        
        return views

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, 'undefined resolution'

        if not isinstance(resolutions, list):
            resolutions = [resolutions]

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), f'Bad type for {width=} {type(width)=}, should be int'
            assert isinstance(height, int), f'Bad type for {height=} {type(height)=}, should be int'
            assert width >= height
            self._resolutions.append((width, height))

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """
        Crop and resize image with intrinsics adjustment
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)
        
        if depthmap is not None and not isinstance(depthmap, np.ndarray):
            try:
                depthmap = np.array(depthmap, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Could not convert depthmap to NumPy array in _crop_resize for {info}: {e}")
        
        # Original image size
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        
        # Principal point validation
        if not (0 <= cx < W and 0 <= cy < H):
            cx = np.clip(cx, 0, W-1)
            cy = np.clip(cy, 0, H-1)
            intrinsics[:2, 2] = [cx, cy]
        
        # Calculate margins
        min_margin_x = min(cx, W-cx-1)
        min_margin_y = min(cy, H-cy-1)
        
        # Ensure minimum margins
        min_margin_x = max(1, min_margin_x)
        min_margin_y = max(1, min_margin_y)
        
        # First crop
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)
        
        if l < r and t < b:
            image, depthmap, intrinsics = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)
        
        # Handle resolution transpose
        W, H = image.size
        target_res_w, target_res_h = resolution
        
        if H > 1.05 * W and target_res_w != target_res_h:
            current_target_resolution_tuple = (target_res_h, target_res_w)
        else:
            current_target_resolution_tuple = resolution
        
        # Rescale
        rescale_target_resolution_np = np.array(current_target_resolution_tuple)
        if self.aug_crop > 1:
            max_aug = min(self.aug_crop, rescale_target_resolution_np[0]//10, rescale_target_resolution_np[1]//10)
            if max_aug > 0:
                aug_offset = rng.integers(0, max_aug, size=2)
                rescale_target_resolution_np += aug_offset
        
        image, depthmap, intrinsics = cropping.rescale_image_depthmap(image, depthmap, intrinsics, rescale_target_resolution_np)
        
        # Final crop
        final_output_resolution_tuple = current_target_resolution_tuple
        
        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, image.size, final_output_resolution_tuple, offset_factor=0.5)
        crop_bbox2 = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, final_output_resolution_tuple)
        
        image, depthmap, intrinsics2 = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox2)
        
        return image, depthmap, intrinsics2


def is_good_type(key, v):
    """ returns (is_good, err_msg) 
    """
    if isinstance(v, (str, int, tuple)):
        return True, None
    if v.dtype not in (np.float32, torch.float32, bool, np.int32, np.int64, np.uint8):
        return False, f"bad {v.dtype=}"
    return True, None


def view_name(view, batch_index=None):
    def sel(x): return x[batch_index] if batch_index not in (None, slice(None)) else x
    db = sel(view['dataset'])
    label = sel(view['label'])
    instance = sel(view['instance'])
    return f"{db}/{label}/{instance}"


def transpose_to_landscape(view):
    """
    Transposes image, depth, and intrinsics if original shape was portrait.
    Portrait -> Landscape conversion rotates image coordinates 90 degrees counterclockwise.
    """
    if 'true_shape' not in view:
        return

    height, width = view['true_shape']

    if width < height:  # Only transpose if original was portrait
        # Camera Pose Transformation
        if 'camera_pose' in view and isinstance(view['camera_pose'], np.ndarray):
            # Portrait->Landscape: rotate image coordinates 90 degrees counterclockwise
            R_camera_adjustment = np.array([[0, -1, 0, 0],
                                           [1,  0, 0, 0],
                                           [0,  0, 1, 0],
                                           [0,  0, 0, 1]], dtype=np.float32)
            
            view['camera_pose'] = view['camera_pose'] @ R_camera_adjustment

        # Image Transpose
        if 'img' in view and isinstance(view['img'], torch.Tensor) and view['img'].ndim == 3:
            img_c, img_h, img_w = view['img'].shape
            
            if img_h == height and img_w == width:
                view['img'] = view['img'].permute(0, 2, 1)  # C,H,W -> C,W,H
            else:
                if img_h > img_w:  # Current H > W (portrait)
                    view['img'] = view['img'].permute(0, 2, 1)

        # Depthmap Transpose
        if 'depthmap' in view and view['depthmap'] is not None and isinstance(view['depthmap'], np.ndarray):
            depth_shape = view['depthmap'].shape
            
            if depth_shape == (height, width):
                view['depthmap'] = view['depthmap'].T  # H,W -> W,H
            elif len(depth_shape) == 3 and depth_shape[0] == 1 and depth_shape[1:] == (height, width):
                view['depthmap'] = view['depthmap'].transpose(0, 2, 1)  # 1,H,W -> 1,W,H
            else:
                current_h, current_w = depth_shape[-2:]
                if current_h > current_w:  # Portrait depth
                    if len(depth_shape) == 2:
                        view['depthmap'] = view['depthmap'].T
                    elif len(depth_shape) == 3:
                        view['depthmap'] = view['depthmap'].transpose(0, 2, 1)

        # Intrinsics Adjustment
        if 'camera_intrinsics' in view and isinstance(view['camera_intrinsics'], np.ndarray):
            K = view['camera_intrinsics'].copy()
            
            # Portrait->Landscape conversion: swap x and y parameters
            K[0,0], K[1,1] = K[1,1], K[0,0]  # swap fx, fy
            K[0,2], K[1,2] = K[1,2], K[0,2]  # swap cx, cy
            
            view['camera_intrinsics'] = K