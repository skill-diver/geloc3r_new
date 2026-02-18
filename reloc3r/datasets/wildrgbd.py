# # Copyright (C) 2024-present Naver Corporation. All rights reserved.
# # Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# #
# # --------------------------------------------------------
# # Dataloader for preprocessed WildRGB-D
# # dataset at https://github.com/wildrgbd/wildrgbd/
# # See datasets_preprocess/preprocess_wildrgbd.py
# # --------------------------------------------------------
# import os.path as osp

# import cv2
# import numpy as np

# from reloc3r.datasets.co3d import Co3d
# from reloc3r.utils.image import imread_cv2

# Data_ROOT = "/data1/dataset/wildrgb_processed" 

# # class WildRGBD(Co3d):
# #     def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
# #         super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
# #         self.dataset_label = 'WildRGBD'

# #     def _get_metadatapath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:0>5d}.npz')

# #     def _get_impath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:0>5d}.jpg')

# #     def _get_depthpath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:0>5d}.png')

# #     def _get_maskpath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:0>5d}.png')

# #     def _read_depthmap(self, depthpath, input_metadata):
# #         # We store depths in the depth scale of 1000.
# #         # That is, when we load depth image and divide by 1000, we could get depth in meters.
# #         depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
# #         depthmap = depthmap.astype(np.float32) / 1000.0
# #         return depthmap

# class WildRGBD(Co3d):
#     """WildRGB-D 数据集 —— 与 Co3D 加载流程一致，只是文件命名方式不同"""

#     def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
#         super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
#         self.dataset_label = 'WildRGBD'    # 写入 view['dataset']
#         # Initialize invalidate dictionary for each scene
#         self.invalidate = {scene: {} for scene in self.scene_list}

#     # ---------- 路径构造辅助 --------------------------------------------------
#     def _get_metadatapath(self, obj, instance, view_idx):
#         # 00012 → '00012.npz'（总是 5 位；按需改 6 位等）
#         return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:05d}.npz')

#     def _get_impath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:05d}.jpg')

#     def _get_depthpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:05d}.png')

#     def _get_maskpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:05d}.png')

#     # ---------- 读取深度 ------------------------------------------------------
#     def _read_depthmap(self, depthpath, _input_metadata):
#         """WildRGB-D 深度以 1000 为比例因子，单位最后转成米"""
#         depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
#         depthmap = depthmap.astype(np.float32) / 1000.0   # mm → m
#         return depthmap

#     # ---------- 主函数：按索引取双视图 --------------------------------------
#     def _get_views(self, idx, resolution, rng):
#         # 1) 选定场景与帧对 ----------------------------------------------------
#         obj, instance = self.scene_list[idx // len(self.combinations)]
#         image_pool = self.scenes[obj, instance]                 # 该视频/物体里的全部帧序号
#         im1_idx, im2_idx = self.combinations[idx % len(self.combinations)]

#         last = len(image_pool) - 1
        
#         # Check if we have invalidate list for this resolution
#         if resolution not in self.invalidate[obj, instance]:
#             self.invalidate[obj, instance][resolution] = [False for _ in range(len(image_pool))]
#         invalidate_list = self.invalidate[obj, instance][resolution]

#         mask_bg = (self.mask_bg is True) or (self.mask_bg == 'rand' and rng.choice(2))

#         # 2) 随机 ±4 帧抖动，失败重试 -----------------------------------------
#         views, imgs_idxs = [], [max(0, min(k + rng.integers(-4, 5), last))
#                                 for k in (im2_idx, im1_idx)]
#         from collections import deque
#         imgs_idxs = deque(imgs_idxs)

#         while imgs_idxs:
#             im_idx = imgs_idxs.pop()

#             # 若之前被标记为无效，则向前/后搜索替代帧
#             if invalidate_list[im_idx]:
#                 direction = 2 * rng.choice(2) - 1
#                 for off in range(1, len(image_pool)):
#                     alt = (im_idx + direction * off) % len(image_pool)
#                     if not invalidate_list[alt]:
#                         im_idx = alt
#                         break

#             view_idx = image_pool[im_idx]

#             # --------- 路径 ---------------------------------------------------
#             impath      = self._get_impath(obj, instance, view_idx)
#             depthpath   = self._get_depthpath(obj, instance, view_idx)
#             maskpath    = self._get_maskpath(obj, instance, view_idx)
#             meta_path   = self._get_metadatapath(obj, instance, view_idx)

#             # --------- 读取元数据 & 图像深度 ---------------------------------
#             meta          = np.load(meta_path)
#             camera_pose   = meta['camera_pose'].astype(np.float32)      # 4×4
#             intrinsics    = meta['camera_intrinsics'].astype(np.float32)

#             rgb_image     = imread_cv2(impath)                          # H×W×3
#             depthmap      = self._read_depthmap(depthpath, meta)

#             if mask_bg:
#                 maskmap  = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(np.float32)
#                 maskmap  = (maskmap / 255.0) > 0.1
#                 depthmap *= maskmap

#             # 3) 裁剪 / 缩放 ---------------------------------------------------
#             rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                 rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath)

#             # 若全为无效深度，则标记弃用并重抽
#             if (depthmap > 0).sum() == 0:
#                 invalidate_list[im_idx] = True
#                 imgs_idxs.append(im_idx)
#                 continue

#             # 4) 组装 view dict ----------------------------------------------
#             views.append(dict(
#                 img               = rgb_image,
#                 depthmap          = depthmap.astype(np.float32),
#                 camera_pose       = camera_pose,
#                 camera_intrinsics = intrinsics.astype(np.float32),
#                 dataset           = self.dataset_label,
#                 label             = osp.join(obj, instance),
#                 instance          = f'{view_idx:05d}',
#             ))

#         return views

# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed WildRGB-D
# dataset at https://github.com/wildrgbd/wildrgbd/
# See datasets_preprocess/preprocess_wildrgbd.py
# --------------------------------------------------------
# import os.path as osp

# import cv2
# import numpy as np

# from reloc3r.datasets.co3d import Co3d
# from reloc3r.utils.image import imread_cv2

# Data_ROOT = "/data1/dataset/wildrgb_processed" 

# # class WildRGBD(Co3d):
# #     def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
# #         super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
# #         self.dataset_label = 'WildRGBD'

# #     def _get_metadatapath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:0>5d}.npz')

# #     def _get_impath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:0>5d}.jpg')

# #     def _get_depthpath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:0>5d}.png')

# #     def _get_maskpath(self, obj, instance, view_idx):
# #         return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:0>5d}.png')

# #     def _read_depthmap(self, depthpath, input_metadata):
# #         # We store depths in the depth scale of 1000.
# #         # That is, when we load depth image and divide by 1000, we could get depth in meters.
# #         depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
# #         depthmap = depthmap.astype(np.float32) / 1000.0
# #         return depthmap

# class WildRGBD(Co3d):
#     """WildRGB-D 数据集 —— 与 Co3D 加载流程一致，只是文件命名方式不同"""

#     def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
#         super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
#         self.dataset_label = 'WildRGBD'    # 写入 view['dataset']
#         # Initialize invalidate dictionary for each scene
#         self.invalidate = {scene: {} for scene in self.scene_list}

#     # ---------- 路径构造辅助 --------------------------------------------------
#     def _get_metadatapath(self, obj, instance, view_idx):
#         # 00012 → '00012.npz'（总是 5 位；按需改 6 位等）
#         return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:05d}.npz')

#     def _get_impath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:05d}.jpg')

#     def _get_depthpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:05d}.png')

#     def _get_maskpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:05d}.png')

#     # ---------- 读取深度 ------------------------------------------------------
#     def _read_depthmap(self, depthpath, _input_metadata):
#         """WildRGB-D 深度以 1000 为比例因子，单位最后转成米"""
#         depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
#         depthmap = depthmap.astype(np.float32) / 1000.0   # mm → m
#         return depthmap

#     # ---------- 主函数：按索引取双视图 --------------------------------------
#     def _get_views(self, idx, resolution, rng):
#         # 1) 选定场景与帧对 ----------------------------------------------------
#         obj, instance = self.scene_list[idx // len(self.combinations)]
#         image_pool = self.scenes[obj, instance]                 # 该视频/物体里的全部帧序号
#         im1_idx, im2_idx = self.combinations[idx % len(self.combinations)]

#         last = len(image_pool) - 1
        
#         # Check if we have invalidate list for this resolution
#         if resolution not in self.invalidate[obj, instance]:
#             self.invalidate[obj, instance][resolution] = [False for _ in range(len(image_pool))]
#         invalidate_list = self.invalidate[obj, instance][resolution]

#         mask_bg = (self.mask_bg is True) or (self.mask_bg == 'rand' and rng.choice(2))

#         # 2) 随机 ±4 帧抖动，失败重试 -----------------------------------------
#         views, imgs_idxs = [], [max(0, min(k + rng.integers(-4, 5), last))
#                                 for k in (im2_idx, im1_idx)]
#         from collections import deque
#         imgs_idxs = deque(imgs_idxs)
        
#         # 添加最大重试次数和尝试记录
#         max_retries = 20
#         retry_count = 0
#         attempted_indices = set()

#         while imgs_idxs and retry_count < max_retries:
#             retry_count += 1
#             im_idx = imgs_idxs.pop()
            
#             # 避免重复尝试同一个索引太多次
#             if im_idx in attempted_indices:
#                 if len(attempted_indices) >= len(image_pool):
#                     print(f"Warning: All frames in {obj}/{instance} seem invalid")
#                     break
#             attempted_indices.add(im_idx)

#             # 若之前被标记为无效，则向前/后搜索替代帧
#             if invalidate_list[im_idx]:
#                 direction = 2 * rng.choice(2) - 1
#                 found_valid = False
#                 for off in range(1, len(image_pool)):
#                     alt = (im_idx + direction * off) % len(image_pool)
#                     if not invalidate_list[alt]:
#                         im_idx = alt
#                         found_valid = True
#                         break
                
#                 # 如果所有帧都无效，跳出
#                 if not found_valid:
#                     print(f"Warning: No valid frames found in {obj}/{instance}")
#                     break

#             view_idx = image_pool[im_idx]

#             try:
#                 # --------- 路径 ---------------------------------------------------
#                 impath      = self._get_impath(obj, instance, view_idx)
#                 depthpath   = self._get_depthpath(obj, instance, view_idx)
#                 maskpath    = self._get_maskpath(obj, instance, view_idx)
#                 meta_path   = self._get_metadatapath(obj, instance, view_idx)

#                 # --------- 读取元数据 & 图像深度 ---------------------------------
#                 meta          = np.load(meta_path)
#                 camera_pose   = meta['camera_pose'].astype(np.float32)      # 4×4
#                 intrinsics    = meta['camera_intrinsics'].astype(np.float32)

#                 rgb_image     = imread_cv2(impath)                          # H×W×3
#                 depthmap      = self._read_depthmap(depthpath, meta)

#                 if mask_bg:
#                     maskmap  = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(np.float32)
#                     maskmap  = (maskmap / 255.0) > 0.1
#                     depthmap *= maskmap

#                 # 3) 裁剪 / 缩放 ---------------------------------------------------
#                 rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                     rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath)

#                 # 若全为无效深度，则标记弃用并重抽
#                 if (depthmap > 0).sum() == 0:
#                     invalidate_list[im_idx] = True
#                     imgs_idxs.append(im_idx)
#                     continue

#                 # 4) 组装 view dict ----------------------------------------------
#                 views.append(dict(
#                     img               = rgb_image,
#                     depthmap          = depthmap.astype(np.float32),
#                     camera_pose       = camera_pose,
#                     camera_intrinsics = intrinsics.astype(np.float32),
#                     dataset           = self.dataset_label,
#                     label             = osp.join(obj, instance),
#                     instance          = f'{view_idx:05d}',
#                 ))
                
#             except Exception as e:
#                 print(f"Error loading view {view_idx} from {obj}/{instance}: {e}")
#                 invalidate_list[im_idx] = True
#                 # 尝试另一个索引
#                 if len(views) < 2:
#                     new_idx = rng.choice([i for i in range(len(image_pool)) if i != im_idx])
#                     if new_idx not in attempted_indices:
#                         imgs_idxs.append(new_idx)
#                 continue

#         # 如果无法获得足够的视图，返回已有的或抛出异常
#         if len(views) < 2:
#             print(f"Warning: Only got {len(views)} views for {obj}/{instance}")
#             if len(views) == 0:
#                 # 返回默认的空视图以避免训练崩溃
#                 raise RuntimeError(f"Failed to load any valid views from {obj}/{instance}")
        
#         return views



# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed WildRGB-D
# dataset at https://github.com/wildrgbd/wildrgbd/
# See datasets_preprocess/preprocess_wildrgbd.py
# --------------------------------------------------------
import os.path as osp

import cv2
import numpy as np

from reloc3r.datasets.co3d import Co3d
from reloc3r.utils.image import imread_cv2

Data_ROOT = "/data1/dataset/wildrgb_processed" 

# class WildRGBD(Co3d):
#     def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
#         super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
#         self.dataset_label = 'WildRGBD'

#     def _get_metadatapath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:0>5d}.npz')

#     def _get_impath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:0>5d}.jpg')

#     def _get_depthpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:0>5d}.png')

#     def _get_maskpath(self, obj, instance, view_idx):
#         return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:0>5d}.png')

#     def _read_depthmap(self, depthpath, input_metadata):
#         # We store depths in the depth scale of 1000.
#         # That is, when we load depth image and divide by 1000, we could get depth in meters.
#         depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
#         depthmap = depthmap.astype(np.float32) / 1000.0
#         return depthmap

class WildRGBD(Co3d):
    """WildRGB-D 数据集 —— 与 Co3D 加载流程一致，只是文件命名方式不同"""

    def __init__(self, mask_bg=True, *args, ROOT=Data_ROOT, **kwargs):
        super().__init__(mask_bg, *args, ROOT=ROOT, **kwargs)
        self.dataset_label = 'WildRGBD'    # 写入 view['dataset']
        # Initialize invalidate dictionary for each scene
        self.invalidate = {scene: {} for scene in self.scene_list}

    # ---------- 路径构造辅助 --------------------------------------------------
    def _get_metadatapath(self, obj, instance, view_idx):
        # 00012 → '00012.npz'（总是 5 位；按需改 6 位等）
        return osp.join(self.ROOT, obj, instance, 'metadata', f'{view_idx:05d}.npz')

    def _get_impath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'rgb', f'{view_idx:05d}.jpg')

    def _get_depthpath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'depth', f'{view_idx:05d}.png')

    def _get_maskpath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'masks', f'{view_idx:05d}.png')

    # ---------- 读取深度 ------------------------------------------------------
    def _read_depthmap(self, depthpath, _input_metadata):
        """WildRGB-D 深度以 1000 为比例因子，单位最后转成米"""
        depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
        depthmap = depthmap.astype(np.float32) / 1000.0   # mm → m
        return depthmap

    # ---------- 主函数：按索引取双视图 --------------------------------------
    def _get_views(self, idx, resolution, rng):
        """获取一对有效视图，如果任何一个视图无效则跳过整对"""
        max_attempts = 50  # 最多尝试50个不同的组合
        
        for attempt in range(max_attempts):
            # 轮换不同的scene和combination
            current_idx = (idx + attempt) % len(self.scene_list)
            obj, instance = self.scene_list[current_idx // len(self.combinations)]
            image_pool = self.scenes[obj, instance]
            im1_idx, im2_idx = self.combinations[current_idx % len(self.combinations)]
            
            last = len(image_pool) - 1
            
            # 检查invalidate列表
            if resolution not in self.invalidate[obj, instance]:
                self.invalidate[obj, instance][resolution] = [False for _ in range(len(image_pool))]
            invalidate_list = self.invalidate[obj, instance][resolution]
            
            mask_bg = (self.mask_bg is True) or (self.mask_bg == 'rand' and rng.choice([True, False]))
            
            # 随机抖动
            imgs_idxs = [max(0, min(k + rng.integers(-4, 5), last)) for k in (im2_idx, im1_idx)]
            
            views = []
            pair_valid = True
            
            # 尝试加载这一对视图
            for im_idx in imgs_idxs:
                view_loaded = False
                
                # 如果被标记为无效，尝试附近的帧
                search_indices = [im_idx]
                if invalidate_list[im_idx]:
                    # 添加附近的帧
                    for offset in range(1, min(10, len(image_pool))):
                        search_indices.extend([
                            (im_idx + offset) % len(image_pool),
                            (im_idx - offset) % len(image_pool)
                        ])
                
                # 尝试加载视图
                for search_idx in search_indices:
                    if invalidate_list[search_idx]:
                        continue
                        
                    view_idx = image_pool[search_idx]
                    
                    try:
                        # 路径和数据加载
                        impath = self._get_impath(obj, instance, view_idx)
                        depthpath = self._get_depthpath(obj, instance, view_idx)
                        maskpath = self._get_maskpath(obj, instance, view_idx)
                        meta_path = self._get_metadatapath(obj, instance, view_idx)
                        
                        meta = np.load(meta_path)
                        camera_pose = meta['camera_pose'].astype(np.float32)
                        intrinsics = meta['camera_intrinsics'].astype(np.float32)
                        
                        rgb_image = imread_cv2(impath)
                        depthmap = self._read_depthmap(depthpath, meta)
                        
                        if mask_bg:
                            maskmap = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(np.float32)
                            maskmap = (maskmap / 255.0) > 0.1
                            depthmap *= maskmap
                        
                        # 裁剪和调整大小
                        rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                            rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath)
                        
                        # 验证视图有效性
                        if (rgb_image is not None and 
                            depthmap is not None and 
                            np.isfinite(camera_pose).all() and
                            (depthmap > 0).sum() > 500):  # 至少500个有效深度点
                            
                            views.append(dict(
                                img=rgb_image,
                                depthmap=depthmap.astype(np.float32),
                                camera_pose=camera_pose,
                                camera_intrinsics=intrinsics.astype(np.float32),
                                dataset=self.dataset_label,
                                label=osp.join(obj, instance),
                                instance=f'{view_idx:05d}'
                            ))
                            view_loaded = True
                            break
                        else:
                            # 数据无效，标记并继续
                            invalidate_list[search_idx] = True
                            
                    except Exception:
                        # 加载失败，标记并继续
                        invalidate_list[search_idx] = True
                        continue
                
                # 如果这个视图加载失败，整对无效
                if not view_loaded:
                    pair_valid = False
                    break
            
            # 如果这一对视图都有效，返回
            if pair_valid and len(views) == 2:
                return views
        
        # 所有尝试都失败，抛出异常
        raise RuntimeError(f"Failed to load valid view pair after {max_attempts} attempts")