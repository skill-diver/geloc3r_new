#!/usr/bin/env python3
"""
检查FAR模块是否被正确训练的脚本
"""

import torch
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from reloc3r.reloc3r_relpose import Reloc3rRelpose

def check_far_module_training():
    """检查FAR模块的训练状态"""
    
    print("=" * 60)
    print("FAR模块训练状态检查")
    print("=" * 60)
    
    # 创建模型
    model = Reloc3rRelpose()
    
    # 检查FusionTransformer是否存在
    if hasattr(model, 'fusion_transformer'):
        print("✅ FusionTransformer模块已创建")
        
        # 检查参数数量
        fusion_params = sum(p.numel() for p in model.fusion_transformer.parameters())
        print(f"   - FusionTransformer参数数量: {fusion_params:,}")
        
        # 检查参数是否需要梯度
        trainable_params = sum(p.numel() for p in model.fusion_transformer.parameters() if p.requires_grad)
        print(f"   - 可训练参数数量: {trainable_params:,}")
        
        if trainable_params > 0:
            print("✅ FusionTransformer参数设置为可训练")
        else:
            print("❌ FusionTransformer参数不可训练!")
            
    else:
        print("❌ FusionTransformer模块未创建!")
        return False
    
    # 模拟一个前向传播
    print("\n" + "-" * 40)
    print("模拟前向传播测试")
    print("-" * 40)
    
    # 创建假数据
    batch_size = 2
    height, width = 384, 512
    
    view1 = {
        'img': torch.randn(batch_size, 3, height, width),
        'camera_intrinsics': torch.eye(3).unsqueeze(0).repeat(batch_size, 1, 1),
        'camera_pose': torch.eye(4).unsqueeze(0).repeat(batch_size, 1, 1),
        'depthmap': torch.rand(batch_size, height, width) * 5.0 + 0.1
    }
    
    view2 = {
        'img': torch.randn(batch_size, 3, height, width),
        'camera_intrinsics': torch.eye(3).unsqueeze(0).repeat(batch_size, 1, 1),
        'camera_pose': torch.eye(4).unsqueeze(0).repeat(batch_size, 1, 1),
        'depthmap': torch.rand(batch_size, height, width) * 5.0 + 0.1
    }
    
    # 设置为训练模式
    model.train()
    
    try:
        # 前向传播
        with torch.no_grad():  # 只是测试结构，不需要梯度
            output1, output2 = model(view1, view2)
        
        print("✅ 前向传播成功")
        
        # 检查输出是否包含FAR相关信息
        far_keys = ['fusion_alpha', 'correspondence_weights', 'pose_reg']
        
        for key in far_keys:
            if key in output1:
                print(f"✅ 输出包含 {key}: {output1[key].shape}")
            else:
                print(f"❌ 输出缺少 {key}")
        
        # 检查FusionTransformer是否被调用
        if 'fusion_alpha' in output1:
            alpha = output1['fusion_alpha']
            print(f"   - Alpha值范围: [{alpha.min():.4f}, {alpha.max():.4f}]")
            print(f"   - Alpha平均值: {alpha.mean():.4f}")
            
            if torch.allclose(alpha, torch.zeros_like(alpha)):
                print("⚠️  警告: Alpha值全为0，可能表示模块未被正确调用")
            else:
                print("✅ Alpha值看起来正常")
                
    except Exception as e:
        print(f"❌ 前向传播失败: {str(e)}")
        return False
    
    print("\n" + "-" * 40)
    print("梯度测试")
    print("-" * 40)
    
    # 测试梯度流
    model.train()
    
    # 清零梯度
    model.zero_grad()
    
    try:
        # 前向传播
        output1, output2 = model(view1, view2)
        
        # 创建简单的损失
        if 'fusion_alpha' in output1:
            loss = output1['fusion_alpha'].sum()
            loss.backward()
            
            # 检查FusionTransformer的梯度
            has_grad = False
            for name, param in model.fusion_transformer.named_parameters():
                if param.grad is not None and param.grad.abs().sum() > 0:
                    print(f"✅ {name}: 梯度范数 = {param.grad.norm():.6f}")
                    has_grad = True
                else:
                    print(f"❌ {name}: 无梯度")
            
            if has_grad:
                print("✅ FusionTransformer有梯度，可以被训练")
            else:
                print("❌ FusionTransformer无梯度，不会被训练!")
                
        else:
            print("❌ 无法测试梯度：缺少fusion_alpha")
            
    except Exception as e:
        print(f"❌ 梯度测试失败: {str(e)}")
        return False
    
    print("\n" + "=" * 60)
    print("检查完成")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = check_far_module_training()
    if success:
        print("🎉 FAR模块看起来配置正确!")
    else:
        print("💥 FAR模块存在问题，需要修复!")
        sys.exit(1)