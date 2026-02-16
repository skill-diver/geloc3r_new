#!/usr/bin/env python3
"""
测试 reloc3r_FAR 项目关键修复
"""

import sys
import os
import torch
import numpy as np

def test_imports():
    """测试关键导入是否正常"""
    print("🧪 测试导入修复...")
    
    try:
        # 测试 OpenCV 导入
        import cv2
        print("✅ OpenCV 导入成功")
        
        # 测试 scipy rotation 导入
        from scipy.spatial.transform import Rotation as SciPyRotation
        from scipy.spatial.transform import Slerp
        print("✅ SciPy Rotation 导入成功")
        
        # 测试项目模块导入
        from reloc3r.loss import enhanced_ransac, se3_interpolation
        print("✅ 增强 RANSAC 函数导入成功")
        
        from reloc3r.reloc3r_relpose import FusionTransformer
        print("✅ FusionTransformer 导入成功")
        
        return True
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 其他错误: {e}")
        return False

def test_fusion_transformer():
    """测试 FusionTransformer 是否完整"""
    print("\n🧪 测试 FusionTransformer...")
    
    try:
        from reloc3r.reloc3r_relpose import FusionTransformer
        
        # 创建模型
        model = FusionTransformer(dim=256)
        print("✅ FusionTransformer 创建成功")
        
        # 测试前向传播
        B, N, D = 2, 100, 256
        desc1 = torch.randn(B, N, D)
        desc2 = torch.randn(B, N, D)
        
        alpha, w_i = model(desc1, desc2)
        print(f"✅ 前向传播成功: alpha shape={alpha.shape}, w_i shape={w_i.shape}")
        
        # 验证输出形状
        assert alpha.shape == (B, 1), f"Alpha shape error: {alpha.shape}"
        assert w_i.shape == (B, N), f"w_i shape error: {w_i.shape}"
        print("✅ 输出形状验证通过")
        
        return True
        
    except Exception as e:
        print(f"❌ FusionTransformer 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_ransac_function():
    """测试增强 RANSAC 函数"""
    print("\n🧪 测试增强 RANSAC...")
    
    try:
        from reloc3r.loss import enhanced_ransac
        import cv2
        
        # 创建测试数据
        num_points = 20
        pts_3d = torch.randn(num_points, 3) * 5.0  # 3D points
        
        # 创建虚拟相机内参
        intrinsics = torch.tensor([
            [500.0, 0, 320.0],
            [0, 500.0, 240.0],
            [0, 0, 1.0]
        ]).float()
        
        # 创建虚拟 2D 投影点
        pts_2d = torch.randn(num_points, 2) * 100.0 + 300.0
        
        # 权重和先验位姿
        weights = torch.ones(num_points)
        T_reg = torch.eye(4).float()
        
        # 调用 RANSAC
        T_best, mask_best = enhanced_ransac(
            pts_3d, pts_2d, weights, T_reg, intrinsics,
            num_iterations=10, threshold=2.0
        )
        
        print(f"✅ RANSAC 执行成功: T shape={T_best.shape if T_best is not None else None}")
        print(f"✅ 内点掩码: {mask_best.sum() if mask_best is not None else 0} / {num_points}")
        
        return True
        
    except Exception as e:
        print(f"❌ RANSAC 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_se3_interpolation():
    """测试 SE(3) 插值函数"""
    print("\n🧪 测试 SE(3) 插值...")
    
    try:
        from reloc3r.loss import se3_interpolation
        
        # 创建两个位姿矩阵
        T1 = torch.eye(4).float()
        T2 = torch.eye(4).float()
        T2[:3, 3] = torch.tensor([1.0, 2.0, 3.0])  # 添加平移
        
        # 插值参数
        alpha = torch.tensor(0.5).float()
        
        # 执行插值
        T_interp = se3_interpolation(alpha, T1, T2)
        
        print(f"✅ SE(3) 插值成功: shape={T_interp.shape}")
        print(f"✅ 插值位置: {T_interp[:3, 3]}")
        
        # 验证是否为有效的位姿矩阵
        R = T_interp[:3, :3]
        det = torch.det(R)
        ortho_error = (R @ R.T - torch.eye(3)).abs().max()
        
        print(f"✅ 旋转矩阵行列式: {det:.4f} (应该接近1.0)")
        print(f"✅ 正交性误差: {ortho_error:.6f} (应该接近0.0)")
        
        return True
        
    except Exception as e:
        print(f"❌ SE(3) 插值测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🔧 reloc3r_FAR 项目修复验证")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_fusion_transformer,
        test_ransac_function,
        test_se3_interpolation
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    # 总结
    print("\n" + "=" * 50)
    print("📊 测试结果总结:")
    
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"🎉 所有测试通过！({passed}/{total})")
        print("✅ 关键修复验证成功，项目可以使用")
        return True
    else:
        print(f"⚠️  部分测试失败 ({passed}/{total})")
        print("❌ 仍需进一步修复")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)