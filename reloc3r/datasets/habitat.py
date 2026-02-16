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

DATA_ROOT = "/cis/home/cpeng/dust3r/data/habitat_processed"  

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
#             for ii in range(view_index, view_index + 5):
#                 image, depthmap, intrinsics, camera_pose = self._load_one_view(data_path, key, ii % 5, resolution, rng)
#                 if np.isfinite(camera_pose).all():
#                     break
#             views.append(dict(
#                 img=image,
#                 depthmap=depthmap,
#                 camera_pose=camera_pose,  # cam2world
#                 camera_intrinsics=intrinsics,
#                 dataset='Habitat',
#                 label=osp.relpath(data_path, self.ROOT),
#                 instance=f"{key}_{view_index}"))
#         return views

#     def _load_one_view(self, data_path, key, view_index, resolution, rng):
#         view_index += 1  # file indices starts at 1
#         impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
#         image = Image.open(impath)

#         depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
#         depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)

#         camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
#         with open(camera_params_filename, 'r') as f:
#             camera_params = json.load(f)

#         intrinsics = np.float32(camera_params['camera_intrinsics'])
#         camera_pose = np.eye(4, dtype=np.float32)
#         camera_pose[:3, :3] = camera_params['R_cam2world']
#         camera_pose[:3, 3] = camera_params['t_cam2world']

#         image, depthmap, intrinsics = self._crop_resize_if_necessary(
#             image, depthmap, intrinsics, resolution, rng, info=impath)
#         return image, depthmap, intrinsics, camera_pose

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
        scene = self.scenes[idx]
        data_path, key = osp.split(osp.join(self.ROOT, scene))
        views = []
        two_random_views = [0, rng.choice(self.instances)]  # view 0 is connected with all other views
        
        for view_index in two_random_views:
            # load the view (and use the next one if this one's broken)
            view_loaded = False
            for ii in range(view_index, view_index + 5):
                try:
                    image, depthmap, intrinsics, camera_pose = self._load_one_view(data_path, key, ii % 5, resolution, rng)
                    if image is not None and np.isfinite(camera_pose).all():
                        views.append(dict(
                            img=image,
                            depthmap=depthmap,
                            camera_pose=camera_pose,  # cam2world
                            camera_intrinsics=intrinsics,
                            dataset='Habitat',
                            label=osp.relpath(data_path, self.ROOT),
                            instance=f"{key}_{ii % 5}"))
                        view_loaded = True
                        break
                except Exception as e:
                    print(f"Warning: Failed to load view {ii % 5} for {data_path}/{key}: {e}")
                    continue
            
            # 如果所有尝试都失败了，跳过这个场景或返回有效的视图
            if not view_loaded:
                print(f"Error: Could not load any valid view for {data_path}/{key}, view_index={view_index}")
                # 如果已经有一个视图，返回它；否则尝试下一个场景
                if len(views) > 0:
                    return views
                else:
                    # 递归尝试下一个场景
                    next_idx = (idx + 1) % len(self.scenes)
                    if next_idx != idx:  # 避免无限循环
                        return self._get_views(next_idx, resolution, rng)
                    else:
                        raise RuntimeError(f"No valid views found in any scene")
        
        return views

    def _load_one_view(self, data_path, key, view_index, resolution, rng):
        view_index += 1  # file indices starts at 1
        
        try:
            # 尝试加载图像
            impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
            image = Image.open(impath)
            
            # 尝试加载深度图
            depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
            depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
            
            # 尝试加载相机参数
            camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
            with open(camera_params_filename, 'r') as f:
                camera_params = json.load(f)
            
            intrinsics = np.float32(camera_params['camera_intrinsics'])
            camera_pose = np.eye(4, dtype=np.float32)
            camera_pose[:3, :3] = camera_params['R_cam2world']
            camera_pose[:3, 3] = camera_params['t_cam2world']
            
            # 裁剪和调整大小
            image, depthmap, intrinsics = self._crop_resize_if_necessary(
                image, depthmap, intrinsics, resolution, rng, info=impath)
            
            return image, depthmap, intrinsics, camera_pose
            
        except FileNotFoundError as e:
            print(f"Warning: File not found - {e}")
            # 返回无效的标识值
            return None, None, None, np.full((4, 4), np.nan)
        except Exception as e:
            print(f"Warning: Error loading view - {e}")
            # 返回无效的标识值
            return None, None, None, np.full((4, 4), np.nan)