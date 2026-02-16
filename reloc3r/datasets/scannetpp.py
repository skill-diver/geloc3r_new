# import os.path as osp
# import numpy as np
# from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
# from reloc3r.utils.image import imread_cv2
# import cv2

# #DATA_ROOT = './data/scannetpp_processed' 
# DATA_ROOT = '/cis/home/cpeng/dust3r/data/scannetpp_processed' 

# MIN_VALID_DEPTH = 0.1  # 10cm
# MAX_VALID_DEPTH = 10.0  # 10m
# DEPTH_UNIT_SCALE = 1000.0  # PNG存储单位到米的转换




# class ScanNetpp(BaseStereoViewDataset):
#     def __init__(self, *args, ROOT=DATA_ROOT, **kwargs):
#         self.ROOT = DATA_ROOT
#         super().__init__(*args, **kwargs)
#         assert self.split == 'train' # only include training data for scannetpp
#         self.loaded_data = self._load_data()

#     def _load_data(self):
#         with np.load(osp.join(self.ROOT, 'all_metadata.npz')) as data:
#             self.scenes = data['scenes']
#             self.sceneids = data['sceneids']
#             self.images = data['images']
#             self.intrinsics = data['intrinsics'].astype(np.float32)
#             self.trajectories = data['trajectories'].astype(np.float32)
#             self.pairs = data['pairs'][:, :2].astype(int)

#     def __len__(self):
#         return len(self.pairs)

#     # def _get_views(self, idx, resolution, rng):

#     #     image_idx1, image_idx2 = self.pairs[idx]

#     #     views = []
#     #     for view_idx in [image_idx1, image_idx2]:
#     #         scene_id = self.sceneids[view_idx]
#     #         scene_dir = osp.join(self.ROOT, self.scenes[scene_id])

#     #         intrinsics = self.intrinsics[view_idx]
#     #         camera_pose = self.trajectories[view_idx]
#     #         basename = self.images[view_idx]

#     #         color_image = imread_cv2(osp.join(scene_dir, 'images', basename + '.jpg'))
#     #         # color_image, intrinsics = self._crop_resize_if_necessary(color_image, 
#     #         #                                                          intrinsics, 
#     #         #                                                          resolution, 
#     #         #                                                          rng=rng)
            
#     #         # Load depthmap
#     #         depthmap = imread_cv2(osp.join(scene_dir, 'depth', basename + '.png'), cv2.IMREAD_UNCHANGED)
#     #         depthmap = depthmap.astype(np.float32) / 1000
#     #         depthmap[~np.isfinite(depthmap)] = 0  # invalid

#     #         color_image, depthmap, intrinsics = self._crop_resize_if_necessary(
#     #                             color_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx)
            


#     #         views.append(dict(
#     #             img=color_image,
#     #             depthmap=depthmap.astype(np.float32),
#     #             camera_pose=camera_pose.astype(np.float32),
#     #             camera_intrinsics=intrinsics.astype(np.float32),
#     #             dataset='ScanNet++',
#     #             label=self.scenes[scene_id] + '_' + basename,
#     #             instance=f'{str(idx)}_{str(view_idx)}',
#     #         ))
#     #     return views
#     def _get_views(self, idx, resolution, rng):
#         image_idx1, image_idx2 = self.pairs[idx]
        
#         views = []
#         for view_idx in [image_idx1, image_idx2]:
#             scene_id = self.sceneids[view_idx]
#             scene_dir = osp.join(self.ROOT, self.scenes[scene_id])
            
#             intrinsics = self.intrinsics[view_idx]
#             camera_pose = self.trajectories[view_idx]
#             basename = self.images[view_idx]

#                         # === 坐标系转换：OpenGL (-Z forward) to OpenCV (+Z forward) ===
#             # ScanNet++ 使用 OpenGL 坐标系，但模型期望 OpenCV 坐标系
#             # 创建转换矩阵：翻转 Y 和 Z 轴
            # coord_transform = np.array([[1,  0,  0, 0],
            #                            [0, -1,  0, 0],
            #                            [0,  0, -1, 0],
            #                            [0,  0,  0, 1]], dtype=np.float32)
            
            # # 应用转换：T_opencv = T_opengl @ coord_transform
            # camera_pose = camera_pose @ coord_transform
            
#             # === 添加调试信息 ===
#             debug = (idx < 5)  # 只对前5个样本输出调试信息
            
#             if debug:
#                 print(f"\n=== LOADING VIEW {view_idx} (pair {idx}) ===")
#                 print(f"  Scene: {self.scenes[scene_id]}")
#                 print(f"  Image: {basename}")
            
#             color_image = imread_cv2(osp.join(scene_dir, 'images', basename + '.jpg'))
            
#             # Load depthmap with validation
#             depth_path = osp.join(scene_dir, 'depth', basename + '.png')
#             depthmap_raw = imread_cv2(depth_path, cv2.IMREAD_UNCHANGED)
            
#             if debug:
#                 print(f"  Raw depth stats:")
#                 print(f"    Shape: {depthmap_raw.shape}")
#                 print(f"    Dtype: {depthmap_raw.dtype}")
#                 print(f"    Range: [{depthmap_raw.min()}, {depthmap_raw.max()}]")
            
#             # Convert to meters
#             depthmap = depthmap_raw.astype(np.float32) / DEPTH_UNIT_SCALE
            
#             # Depth validation
#             original_invalid = ~np.isfinite(depthmap)
#             depthmap[original_invalid] = 0
            
#             # Range validation
#             too_close = (depthmap > 0) & (depthmap < MIN_VALID_DEPTH)
#             too_far = depthmap > MAX_VALID_DEPTH
            
#             if debug:
#                 print(f"  Depth validation:")
#                 print(f"    Invalid (NaN/Inf): {original_invalid.sum()} pixels ({original_invalid.mean():.1%})")
#                 print(f"    Too close (<{MIN_VALID_DEPTH}m): {too_close.sum()} pixels ({too_close.mean():.1%})")
#                 print(f"    Too far (>{MAX_VALID_DEPTH}m): {too_far.sum()} pixels ({too_far.mean():.1%})")
            
#             depthmap[too_close | too_far] = 0
            
#             # Final stats
#             valid_depth = depthmap > 0
#             if debug:
#                 if valid_depth.any():
#                     print(f"  Final depth stats:")
#                     print(f"    Valid pixels: {valid_depth.sum()} ({valid_depth.mean():.1%})")
#                     print(f"    Valid range: [{depthmap[valid_depth].min():.3f}, {depthmap[valid_depth].max():.3f}]m")
#                     # ===== 在这里添加新代码 =====
#                     # 深度分布直方图
#                     depth_bins = [0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
#                     hist, _ = np.histogram(depthmap[valid_depth], bins=depth_bins)
#                     print(f"  Depth distribution (meters):")
#                     for i in range(len(depth_bins)-1):
#                         if hist[i] > 0:
#                             percentage = hist[i] / valid_depth.sum() * 100
#                             print(f"    [{depth_bins[i]:.2f}, {depth_bins[i+1]:.2f}): {hist[i]:6d} pixels ({percentage:5.1f}%)")
                    
#                     # 检查极小深度值
#                     very_small_depth = (depthmap > 0) & (depthmap < 0.01)
#                     if very_small_depth.any():
#                         print(f"  WARNING: {very_small_depth.sum()} pixels have depth < 0.01m!")
#                         print(f"    These may cause extreme UV projections")
#                     # ===== 新代码结束 =====



#                 else:
#                     print(f"  WARNING: No valid depth values!")
            
#             color_image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                 color_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
#             )
            
#             if debug:
#                 print(f"  After resize: image {color_image.size}, depth {depthmap.shape}")
#                 print("=== END VIEW LOADING ===\n")
            
#             views.append(dict(
#                 img=color_image,
#                 depthmap=depthmap.astype(np.float32),
#                 camera_pose=camera_pose.astype(np.float32),
#                 camera_intrinsics=intrinsics.astype(np.float32),
#                 dataset='ScanNet++',
#                 label=self.scenes[scene_id] + '_' + basename,
#                 instance=f'{str(idx)}_{str(view_idx)}',
#             ))
        
#         return views


import os.path as osp
import numpy as np
from reloc3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from reloc3r.utils.image import imread_cv2
import cv2

DATA_ROOT = '/home/jingxing/data/scannetpp_processed'   

MIN_VALID_DEPTH = 0.1  # 10cm
MAX_VALID_DEPTH = 10.0  # 10m
DEPTH_UNIT_SCALE = 1000.0  # PNG存储单位到米的转换

class ScanNetpp(BaseStereoViewDataset):
    def __init__(self, *args, ROOT=DATA_ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        assert self.split == 'train'  # only include training data for scannetpp
        self.loaded_data = self._load_data()

    def _load_data(self):
        with np.load(osp.join(self.ROOT, 'all_metadata.npz')) as data:
            self.scenes = data['scenes']
            self.sceneids = data['sceneids']
            self.images = data['images']
            self.intrinsics = data['intrinsics'].astype(np.float32)
            self.trajectories = data['trajectories'].astype(np.float32)
            self.pairs = data['pairs'][:, :2].astype(int)

    def __len__(self):
        return len(self.pairs)

    def _get_views(self, idx, resolution, rng):
        image_idx1, image_idx2 = self.pairs[idx]
        
        views = []
        for view_idx in [image_idx1, image_idx2]:
            scene_id = self.sceneids[view_idx]
            scene_dir = osp.join(self.ROOT, self.scenes[scene_id])
            
            intrinsics = self.intrinsics[view_idx]
            camera_pose = self.trajectories[view_idx]
            basename = self.images[view_idx]
            
            # === 调试信息（可选） ===
            debug = False  # 只对前5个样本输出调试信息
            
            if debug:
                print(f"\n=== LOADING VIEW {view_idx} (pair {idx}) ===")
                print(f"  Scene: {self.scenes[scene_id]}")
                print(f"  Image: {basename}")
            
            # 加载彩色图像
            color_image = imread_cv2(osp.join(scene_dir, 'images', basename + '.jpg'))
            
            # 加载深度图
            depth_path = osp.join(scene_dir, 'depth', basename + '.png')
            depthmap_raw = imread_cv2(depth_path, cv2.IMREAD_UNCHANGED)
            
            if debug:
                print(f"  Raw depth stats:")
                print(f"    Shape: {depthmap_raw.shape}")
                print(f"    Dtype: {depthmap_raw.dtype}")
                print(f"    Range: [{depthmap_raw.min()}, {depthmap_raw.max()}]")
            
            # 转换深度单位到米
            depthmap = depthmap_raw.astype(np.float32) / DEPTH_UNIT_SCALE
            
            # 深度验证
            original_invalid = ~np.isfinite(depthmap)
            depthmap[original_invalid] = 0
            
            # 范围验证
            too_close = (depthmap > 0) & (depthmap < MIN_VALID_DEPTH)
            too_far = depthmap > MAX_VALID_DEPTH
            
            if debug:
                print(f"  Depth validation:")
                print(f"    Invalid (NaN/Inf): {original_invalid.sum()} pixels ({original_invalid.mean():.1%})")
                print(f"    Too close (<{MIN_VALID_DEPTH}m): {too_close.sum()} pixels ({too_close.mean():.1%})")
                print(f"    Too far (>{MAX_VALID_DEPTH}m): {too_far.sum()} pixels ({too_far.mean():.1%})")
            
            # 将无效深度设为0
            depthmap[too_close | too_far] = 0
            
            # 最终统计
            valid_depth = depthmap > 0
            if debug:
                if valid_depth.any():
                    print(f"  Final depth stats:")
                    print(f"    Valid pixels: {valid_depth.sum()} ({valid_depth.mean():.1%})")
                    print(f"    Valid range: [{depthmap[valid_depth].min():.3f}, {depthmap[valid_depth].max():.3f}]m")
                else:
                    print(f"  WARNING: No valid depth values!")
            
            # 裁剪和调整大小
            color_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                color_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
            )
            
            if debug:
                print(f"  After resize: image {color_image.size}, depth {depthmap.shape}")
                print("=== END VIEW LOADING ===\n")
            
            # === 重要：不进行坐标系转换 ===
            # ScanNet++的数据已经在正确的格式中，直接使用原始相机位姿
            
            views.append(dict(
                img=color_image,
                depthmap=depthmap.astype(np.float32),
                camera_pose=camera_pose.astype(np.float32),  # 使用原始位姿
                camera_intrinsics=intrinsics.astype(np.float32),
                dataset='ScanNet++',
                label=self.scenes[scene_id] + '_' + basename,
                instance=f'{str(idx)}_{str(view_idx)}',
            ))
        
        return views