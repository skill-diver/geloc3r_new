#!/usr/bin/env python3
"""
快速测试FAR模块是否工作的脚本
"""

import torch
import torch.nn as nn
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_far_module():
    """快速测试FAR模块"""
    
    print("🔧 测试FAR模块...")
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        from reloc3r.loss import loss_of_one_batch, RelativeCameraPoseRegression, L21Loss
        
        print("✅ 成功导入模块")
        
        # 创建模型（使用默认配置，但小图像尺寸）
        model = Reloc3rRelpose(
            img_size=224,  # 使用小尺寸测试
        )
        
        print(f"✅ 模型创建成功")
        print(f"   - 总参数数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"   - FusionTransformer参数: {sum(p.numel() for p in model.fusion_transformer.parameters()):,}")
        
        # 设置为训练模式
        model.train()
        
        # 创建小批量假数据
        batch_size = 1  # 使用批量大小1
        height, width = 224, 224
        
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
        
        batch = [view1, view2]
        device = torch.device('cpu')  # 使用CPU测试
        
        # 创建损失函数
        criterion = RelativeCameraPoseRegression(L21Loss())
        
        print("\n🧪 运行前向传播和损失计算...")
        
        # 运行loss计算（这会触发model的forward）
        result = loss_of_one_batch(
            batch=batch,
            model=model, 
            criterion=criterion,
            device=device,
            use_amp=False,
            ret='loss'
        )
        
        if isinstance(result, tuple) and len(result) == 2:
            total_loss, loss_details = result
            
            print("✅ 损失计算成功!")
            print(f"   - 总损失: {total_loss.item():.6f}")
            
            # 检查FAR相关的损失
            far_keys = ['far_loss', 'far_alpha_reg_loss', 'far_smoothness_loss', 'far_consistency_loss']
            
            far_found = False
            for key in far_keys:
                if key in loss_details:
                    print(f"   - {key}: {loss_details[key]:.6f}")
                    far_found = True
            
            if far_found:
                print("✅ FAR损失计算正常!")
                
                # 检查FAR指标
                if 'far_alpha_mean' in loss_details:
                    print(f"   - FAR Alpha平均值: {loss_details['far_alpha_mean']:.4f}")
                if 'far_weights_entropy' in loss_details:
                    print(f"   - FAR权重熵: {loss_details['far_weights_entropy']:.4f}")
            else:
                print("⚠️  未找到FAR损失，可能FAR模块未被调用")
            
            # 测试梯度
            print("\n🔄 测试梯度流...")
            
            # 反向传播
            total_loss.backward()
            
            # 检查FusionTransformer的梯度
            fusion_grad_found = False
            for name, param in model.fusion_transformer.named_parameters():
                if param.grad is not None and param.grad.abs().sum() > 1e-8:
                    print(f"   - {name}: 梯度范数 = {param.grad.norm():.8f}")
                    fusion_grad_found = True
                    break  # 只显示第一个有梯度的参数
            
            if fusion_grad_found:
                print("✅ FusionTransformer有梯度 - 会被训练!")
            else:
                print("❌ FusionTransformer无梯度 - 不会被训练!")
                return False
                
        else:
            print("❌ 损失计算返回格式错误")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n🎉 FAR模块测试通过!")
    return True

if __name__ == "__main__":
    success = test_far_module()
    if success:
        print("\n✅ FAR模块修复成功，可以开始训练!")
        print("💡 建议运行: bash scripts/train_small.sh")
    else:
        print("\n❌ FAR模块仍有问题，需要进一步调试")
        sys.exit(1)