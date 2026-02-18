# # Copyright (C) 2024-present Naver Corporation. All rights reserved.
# # Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# #
# # --------------------------------------------------------
# # Dataloader for preprocessed habitat
# # dataset at https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
# # See datasets_preprocess/habitat for more details
# # --------------------------------------------------------
# import os.path as osp
# import os
# os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # noqa
# import cv2  # noqa
# import numpy as np
# from PIL import Image
# import json

# from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset

# DATA_ROOT = "/cis/home/cpeng/dust3r/data/habitat_processed"  

# # class Habitat(BaseStereoViewDataset):
# #     def __init__(self, size, *args, ROOT=DATA_ROOT, **kwargs):
# #         self.ROOT = ROOT
# #         super().__init__(*args, **kwargs)
# #         assert self.split is not None
# #         # loading list of scenes
# #         with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
# #             self.scenes = f.read().splitlines()
# #         self.instances = list(range(1, 5))

# #     def filter_scene(self, label, instance=None):
# #         if instance:
# #             subscene, instance = instance.split('_')
# #             label += '/' + subscene
# #             self.instances = [int(instance) - 1]
# #         valid = np.bool_([scene.startswith(label) for scene in self.scenes])
# #         assert sum(valid), 'no scene was selected for {label=} {instance=}'
# #         self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

# #     def _get_views(self, idx, resolution, rng):
# #         scene = self.scenes[idx]
# #         data_path, key = osp.split(osp.join(self.ROOT, scene))
# #         views = []
# #         two_random_views = [0, rng.choice(self.instances)]  # view 0 is connected with all other views
# #         for view_index in two_random_views:
# #             # load the view (and use the next one if this one's broken)
# #             for ii in range(view_index, view_index + 5):
# #                 image, depthmap, intrinsics, camera_pose = self._load_one_view(data_path, key, ii % 5, resolution, rng)
# #                 if np.isfinite(camera_pose).all():
# #                     break
# #             views.append(dict(
# #                 img=image,
# #                 depthmap=depthmap,
# #                 camera_pose=camera_pose,  # cam2world
# #                 camera_intrinsics=intrinsics,
# #                 dataset='Habitat',
# #                 label=osp.relpath(data_path, self.ROOT),
# #                 instance=f"{key}_{view_index}"))
# #         return views

# #     def _load_one_view(self, data_path, key, view_index, resolution, rng):
# #         view_index += 1  # file indices starts at 1
# #         impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
# #         image = Image.open(impath)

# #         depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
# #         depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)

# #         camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
# #         with open(camera_params_filename, 'r') as f:
# #             camera_params = json.load(f)

# #         intrinsics = np.float32(camera_params['camera_intrinsics'])
# #         camera_pose = np.eye(4, dtype=np.float32)
# #         camera_pose[:3, :3] = camera_params['R_cam2world']
# #         camera_pose[:3, 3] = camera_params['t_cam2world']

# #         image, depthmap, intrinsics = self._crop_resize_if_necessary(
# #             image, depthmap, intrinsics, resolution, rng, info=impath)
# #         return image, depthmap, intrinsics, camera_pose

# class Habitat(BaseStereoViewDataset):
#     def __init__(self, size, *args, ROOT=DATA_ROOT, **kwargs):
#         self.ROOT = ROOT
#         super().__init__(*args, **kwargs)
#         assert self.split is not None
#         # loading list of scenes
#         with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
#             self.scenes = f.read().splitlines()
#         self.instances = list(range(1, 5))

#     def filter_scene(self, label, instance=None):
#         if instance:
#             subscene, instance = instance.split('_')
#             label += '/' + subscene
#             self.instances = [int(instance) - 1]
#         valid = np.bool_([scene.startswith(label) for scene in self.scenes])
#         assert sum(valid), 'no scene was selected for {label=} {instance=}'
#         self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

#     def _get_views(self, idx, resolution, rng):
#         scene = self.scenes[idx]
#         data_path, key = osp.split(osp.join(self.ROOT, scene))
#         views = []
#         two_random_views = [0, rng.choice(self.instances)]  # view 0 is connected with all other views
        
#         for view_index in two_random_views:
#             # load the view (and use the next one if this one's broken)
#             view_loaded = False
#             for ii in range(view_index, view_index + 5):
#                 try:
#                     image, depthmap, intrinsics, camera_pose = self._load_one_view(data_path, key, ii % 5, resolution, rng)
#                     if image is not None and np.isfinite(camera_pose).all():
#                         views.append(dict(
#                             img=image,
#                             depthmap=depthmap,
#                             camera_pose=camera_pose,  # cam2world
#                             camera_intrinsics=intrinsics,
#                             dataset='Habitat',
#                             label=osp.relpath(data_path, self.ROOT),
#                             instance=f"{key}_{ii % 5}"))
#                         view_loaded = True
#                         break
#                 except Exception as e:
#                     print(f"Warning: Failed to load view {ii % 5} for {data_path}/{key}: {e}")
#                     continue
            
#             # 如果所有尝试都失败了，跳过这个场景或返回有效的视图
#             if not view_loaded:
#                 print(f"Error: Could not load any valid view for {data_path}/{key}, view_index={view_index}")
#                 # 如果已经有一个视图，返回它；否则尝试下一个场景
#                 if len(views) > 0:
#                     return views
#                 else:
#                     # 递归尝试下一个场景
#                     next_idx = (idx + 1) % len(self.scenes)
#                     if next_idx != idx:  # 避免无限循环
#                         return self._get_views(next_idx, resolution, rng)
#                     else:
#                         raise RuntimeError(f"No valid views found in any scene")
        
#         return views

#     def _load_one_view(self, data_path, key, view_index, resolution, rng):
#         view_index += 1  # file indices starts at 1
        
#         try:
#             # 尝试加载图像
#             impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
#             image = Image.open(impath)
            
#             # 尝试加载深度图
#             depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
#             depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
            
#             # 尝试加载相机参数
#             camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
#             with open(camera_params_filename, 'r') as f:
#                 camera_params = json.load(f)
            
#             intrinsics = np.float32(camera_params['camera_intrinsics'])
#             camera_pose = np.eye(4, dtype=np.float32)
#             camera_pose[:3, :3] = camera_params['R_cam2world']
#             camera_pose[:3, 3] = camera_params['t_cam2world']
            
#             # 裁剪和调整大小
#             image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                 image, depthmap, intrinsics, resolution, rng, info=impath)
            
#             return image, depthmap, intrinsics, camera_pose
            
#         except FileNotFoundError as e:
#             print(f"Warning: File not found - {e}")
#             # 返回无效的标识值
#             return None, None, None, np.full((4, 4), np.nan)
#         except Exception as e:
#             print(f"Warning: Error loading view - {e}")
#             # 返回无效的标识值
#             return None, None, None, np.full((4, 4), np.nan)





# # Copyright (C) 2024-present Naver Corporation. All rights reserved.
# # Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# #
# # --------------------------------------------------------
# # Dataloader for preprocessed habitat
# # dataset at https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
# # See datasets_preprocess/habitat for more details
# # --------------------------------------------------------
# import os.path as osp
# import os
# os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # noqa
# import cv2  # noqa
# import numpy as np
# from PIL import Image
# import json

# from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset

# DATA_ROOT = "/data1/dataset/habitat/habitat_processed"  

# # class Habitat(BaseStereoViewDataset):
# #     def __init__(self, size, *args, ROOT=DATA_ROOT, **kwargs):
# #         self.ROOT = ROOT
# #         super().__init__(*args, **kwargs)
# #         assert self.split is not None
# #         # loading list of scenes
# #         with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
# #             self.scenes = f.read().splitlines()
# #         self.instances = list(range(1, 5))

# #     def filter_scene(self, label, instance=None):
# #         if instance:
# #             subscene, instance = instance.split('_')
# #             label += '/' + subscene
# #             self.instances = [int(instance) - 1]
# #         valid = np.bool_([scene.startswith(label) for scene in self.scenes])
# #         assert sum(valid), 'no scene was selected for {label=} {instance=}'
# #         self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

# #     def _get_views(self, idx, resolution, rng):
# #         scene = self.scenes[idx]
# #         data_path, key = osp.split(osp.join(self.ROOT, scene))
# #         views = []
# #         two_random_views = [0, rng.choice(self.instances)]  # view 0 is connected with all other views
# #         for view_index in two_random_views:
# #             # load the view (and use the next one if this one's broken)
# #             for ii in range(view_index, view_index + 5):
# #                 image, depthmap, intrinsics, camera_pose = self._load_one_view(data_path, key, ii % 5, resolution, rng)
# #                 if np.isfinite(camera_pose).all():
# #                     break
# #             views.append(dict(
# #                 img=image,
# #                 depthmap=depthmap,
# #                 camera_pose=camera_pose,  # cam2world
# #                 camera_intrinsics=intrinsics,
# #                 dataset='Habitat',
# #                 label=osp.relpath(data_path, self.ROOT),
# #                 instance=f"{key}_{view_index}"))
# #         return views

# #     def _load_one_view(self, data_path, key, view_index, resolution, rng):
# #         view_index += 1  # file indices starts at 1
# #         impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
# #         image = Image.open(impath)

# #         depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
# #         depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)

# #         camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
# #         with open(camera_params_filename, 'r') as f:
# #             camera_params = json.load(f)

# #         intrinsics = np.float32(camera_params['camera_intrinsics'])
# #         camera_pose = np.eye(4, dtype=np.float32)
# #         camera_pose[:3, :3] = camera_params['R_cam2world']
# #         camera_pose[:3, 3] = camera_params['t_cam2world']

# #         image, depthmap, intrinsics = self._crop_resize_if_necessary(
# #             image, depthmap, intrinsics, resolution, rng, info=impath)
# #         return image, depthmap, intrinsics, camera_pose

# class Habitat(BaseStereoViewDataset):
#     def __init__(self, size, *args, ROOT=DATA_ROOT, **kwargs):
#         self.ROOT = ROOT
#         super().__init__(*args, **kwargs)
#         assert self.split is not None
#         # loading list of scenes
#         with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
#             self.scenes = f.read().splitlines()
#         self.instances = list(range(1, 5))

#     def filter_scene(self, label, instance=None):
#         if instance:
#             subscene, instance = instance.split('_')
#             label += '/' + subscene
#             self.instances = [int(instance) - 1]
#         valid = np.bool_([scene.startswith(label) for scene in self.scenes])
#         assert sum(valid), 'no scene was selected for {label=} {instance=}'
#         self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

#     def _get_views(self, idx, resolution, rng):
#         max_scene_attempts = 5  # 最多尝试5个不同的场景
#         scene_attempt = 0
        
#         while scene_attempt < max_scene_attempts:
#             current_idx = (idx + scene_attempt) % len(self.scenes)
#             scene = self.scenes[current_idx]
#             data_path, key = osp.split(osp.join(self.ROOT, scene))
            
#             views = []
#             two_random_views = [0, rng.choice(self.instances)]  # view 0 is connected with all other views
            
#             for view_index in two_random_views:
#                 # load the view (and use the next one if this one's broken)
#                 view_loaded = False
#                 max_view_attempts = 5
                
#                 for attempt in range(max_view_attempts):
#                     ii = (view_index + attempt) % 5
#                     try:
#                         image, depthmap, intrinsics, camera_pose = self._load_one_view(
#                             data_path, key, ii, resolution, rng)
                        
#                         if image is not None and depthmap is not None and np.isfinite(camera_pose).all():
#                             # 验证深度图是否有效
#                             if (depthmap > 0).sum() > 100:  # 至少有100个有效深度值
#                                 views.append(dict(
#                                     img=image,
#                                     depthmap=depthmap,
#                                     camera_pose=camera_pose,  # cam2world
#                                     camera_intrinsics=intrinsics,
#                                     dataset='Habitat',
#                                     label=osp.relpath(data_path, self.ROOT),
#                                     instance=f"{key}_{ii}"))
#                                 view_loaded = True
#                                 break
#                             else:
#                                 print(f"Warning: Depthmap has too few valid pixels for {data_path}/{key}__{ii}")
#                     except Exception as e:
#                         print(f"Warning: Failed to load view {ii} for {data_path}/{key}: {e}")
#                         continue
                
#                 # 如果无法加载当前视图，记录错误
#                 if not view_loaded:
#                     print(f"Error: Could not load any valid view for {data_path}/{key}, view_index={view_index}")
            
#             # 如果成功加载了2个视图，返回
#             if len(views) >= 2:
#                 return views
#             elif len(views) == 1:
#                 # 只有一个视图，尝试从其他索引加载第二个
#                 for backup_idx in range(1, 5):
#                     if backup_idx not in two_random_views:
#                         try:
#                             image, depthmap, intrinsics, camera_pose = self._load_one_view(
#                                 data_path, key, backup_idx, resolution, rng)
#                             if image is not None and depthmap is not None and np.isfinite(camera_pose).all():
#                                 if (depthmap > 0).sum() > 100:
#                                     views.append(dict(
#                                         img=image,
#                                         depthmap=depthmap,
#                                         camera_pose=camera_pose,
#                                         camera_intrinsics=intrinsics,
#                                         dataset='Habitat',
#                                         label=osp.relpath(data_path, self.ROOT),
#                                         instance=f"{key}_{backup_idx}"))
#                                     return views
#                         except:
#                             continue
            
#             # 如果当前场景失败，尝试下一个
#             scene_attempt += 1
#             print(f"Failed to get valid views from scene {scene}, trying next scene...")
        
#         # 如果所有尝试都失败，抛出异常
#         raise RuntimeError(f"Failed to load valid views after {max_scene_attempts} scene attempts")

#     def _load_one_view(self, data_path, key, view_index, resolution, rng):
#         view_index += 1  # file indices starts at 1
        
#         try:
#             # 尝试加载图像
#             impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
#             if not osp.exists(impath):
#                 return None, None, None, np.full((4, 4), np.nan)
#             image = Image.open(impath)
            
#             # 尝试加载深度图
#             depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
#             if not osp.exists(depthmap_filename):
#                 return None, None, None, np.full((4, 4), np.nan)
            
#             depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
#             if depthmap is None:
#                 print(f"Warning: Failed to read depth map from {depthmap_filename}")
#                 return None, None, None, np.full((4, 4), np.nan)
            
#             # 尝试加载相机参数
#             camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
#             if not osp.exists(camera_params_filename):
#                 return None, None, None, np.full((4, 4), np.nan)
                
#             with open(camera_params_filename, 'r') as f:
#                 camera_params = json.load(f)
            
#             # 验证相机参数
#             if 'camera_intrinsics' not in camera_params or 'R_cam2world' not in camera_params or 't_cam2world' not in camera_params:
#                 print(f"Warning: Invalid camera params in {camera_params_filename}")
#                 return None, None, None, np.full((4, 4), np.nan)
            
#             intrinsics = np.float32(camera_params['camera_intrinsics'])
#             camera_pose = np.eye(4, dtype=np.float32)
#             camera_pose[:3, :3] = np.float32(camera_params['R_cam2world'])
#             camera_pose[:3, 3] = np.float32(camera_params['t_cam2world'])
            
#             # 验证相机位姿是否有效
#             if not np.isfinite(camera_pose).all():
#                 print(f"Warning: Invalid camera pose in {camera_params_filename}")
#                 return None, None, None, np.full((4, 4), np.nan)
            
#             # 裁剪和调整大小
#             image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                 image, depthmap, intrinsics, resolution, rng, info=impath)
            
#             # 最终验证
#             if image is None or depthmap is None:
#                 return None, None, None, np.full((4, 4), np.nan)
            
#             return image, depthmap, intrinsics, camera_pose
            
#         except Exception as e:
#             print(f"Warning: Unexpected error loading view {view_index} from {data_path}/{key}: {e}")
#             return None, None, None, np.full((4, 4), np.nan)


# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed habitat
# dataset at https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
# See datasets_preprocess/habitat for more details
# --------------------------------------------------------
import os.path as osp
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # noqa
import cv2  # noqa
import numpy as np
from PIL import Image
import json

from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset

DATA_ROOT = "/data1/dataset/habitat/habitat_processed"  

class Habitat(BaseStereoViewDataset):
    def __init__(self, size, *args, ROOT=DATA_ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        assert self.split is not None
        # loading list of scenes
        with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
            self.scenes = f.read().splitlines()
        self.instances = list(range(1, 5))

    def filter_scene(self, label, instance=None):
        if instance:
            subscene, instance = instance.split('_')
            label += '/' + subscene
            self.instances = [int(instance) - 1]
        valid = np.bool_([scene.startswith(label) for scene in self.scenes])
        assert sum(valid), 'no scene was selected for {label=} {instance=}'
        self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

    def _get_views(self, idx, resolution, rng):
        """获取一对有效视图，如果任何一个视图无效则跳过整对"""
        max_scene_attempts = 20
        
        for scene_offset in range(max_scene_attempts):
            scene_idx = (idx + scene_offset) % len(self.scenes)
            scene = self.scenes[scene_idx]
            data_path, key = osp.split(osp.join(self.ROOT, scene))
            two_random_views = [0, rng.choice(self.instances)]
            
            views = []
            pair_valid = True
            
            # 尝试加载这一对视图
            for view_index in two_random_views:
                view_loaded = False
                
                # 尝试从当前 view_index 开始的 5 个连续帧
                for ii in range(view_index, view_index + 5):
                    try:
                        image, depthmap, intrinsics, camera_pose = self._load_one_view(
                            data_path, key, ii % 5, resolution, rng)
                        
                        # 验证视图有效性
                        if (image is not None and 
                            depthmap is not None and 
                            np.isfinite(camera_pose).all() and
                            (depthmap > 0).sum() > 500):  # 至少500个有效深度点
                            
                            views.append(dict(
                                img=image,
                                depthmap=depthmap,
                                camera_pose=camera_pose,
                                camera_intrinsics=intrinsics,
                                dataset='Habitat',
                                label=osp.relpath(data_path, self.ROOT),
                                instance=f"{key}_{ii % 5}"))
                            view_loaded = True
                            break
                            
                    except Exception:
                        continue
                
                # 如果这个视图加载失败，整对无效
                if not view_loaded:
                    pair_valid = False
                    break
            
            # 如果这一对视图都有效，返回
            if pair_valid and len(views) == 2:
                return views
            
            # 否则继续尝试下一个场景
        
        # 所有尝试都失败，抛出异常
        raise RuntimeError(f"Failed to load valid view pair after {max_scene_attempts} scene attempts")

    def _load_one_view(self, data_path, key, view_index, resolution, rng):
        view_index += 1  # file indices starts at 1
        
        try:
            # 尝试加载图像
            impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
            if not osp.exists(impath):
                return None, None, None, np.full((4, 4), np.nan)
            image = Image.open(impath)
            
            # 尝试加载深度图
            depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
            if not osp.exists(depthmap_filename):
                return None, None, None, np.full((4, 4), np.nan)
            
            depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
            if depthmap is None:
                print(f"Warning: Failed to read depth map from {depthmap_filename}")
                return None, None, None, np.full((4, 4), np.nan)
            
            # 尝试加载相机参数
            camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
            if not osp.exists(camera_params_filename):
                return None, None, None, np.full((4, 4), np.nan)
                
            with open(camera_params_filename, 'r') as f:
                camera_params = json.load(f)
            
            # 验证相机参数
            if 'camera_intrinsics' not in camera_params or 'R_cam2world' not in camera_params or 't_cam2world' not in camera_params:
                print(f"Warning: Invalid camera params in {camera_params_filename}")
                return None, None, None, np.full((4, 4), np.nan)
            
            intrinsics = np.float32(camera_params['camera_intrinsics'])
            camera_pose = np.eye(4, dtype=np.float32)
            camera_pose[:3, :3] = np.float32(camera_params['R_cam2world'])
            camera_pose[:3, 3] = np.float32(camera_params['t_cam2world'])
            
            # 验证相机位姿是否有效
            if not np.isfinite(camera_pose).all():
                print(f"Warning: Invalid camera pose in {camera_params_filename}")
                return None, None, None, np.full((4, 4), np.nan)
            
            # 裁剪和调整大小
            image, depthmap, intrinsics = self._crop_resize_if_necessary(
                image, depthmap, intrinsics, resolution, rng, info=impath)
            
            # 最终验证
            if image is None or depthmap is None:
                return None, None, None, np.full((4, 4), np.nan)
            
            return image, depthmap, intrinsics, camera_pose
            
        except Exception as e:
            print(f"Warning: Unexpected error loading view {view_index} from {data_path}/{key}: {e}")
            return None, None, None, np.full((4, 4), np.nan)