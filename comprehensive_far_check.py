#!/usr/bin/env python3
"""
FAR模块全面检查脚本 - 验证训练状态和完整性
"""

import torch
import torch.nn as nn
import sys
import os
import json
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def check_model_architecture():
    """检查模型架构的完整性"""
    print("=" * 60)
    print("1. 模型架构完整性检查")
    print("=" * 60)
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        
        # 创建模型
        model = Reloc3rRelpose(img_size=512)
        
        # 检查FusionTransformer
        if hasattr(model, 'fusion_transformer'):
            print("✅ FusionTransformer模块存在")
            
            # 检查参数数量
            total_params = sum(p.numel() for p in model.parameters())
            fusion_params = sum(p.numel() for p in model.fusion_transformer.parameters())
            trainable_fusion_params = sum(p.numel() for p in model.fusion_transformer.parameters() if p.requires_grad)
            
            print(f"   - 模型总参数: {total_params:,}")
            print(f"   - FusionTransformer参数: {fusion_params:,}")
            print(f"   - 可训练FusionTransformer参数: {trainable_fusion_params:,}")
            print(f"   - FusionTransformer占比: {fusion_params/total_params*100:.2f}%")
            
            if trainable_fusion_params == fusion_params:
                print("✅ FusionTransformer参数完全可训练")
            else:
                print("❌ 部分FusionTransformer参数被冻结")
                return False
        else:
            print("❌ FusionTransformer模块不存在!")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ 模型架构检查失败: {e}")
        return False

def check_forward_pass():
    """检查前向传播的完整性"""
    print("\n" + "=" * 60)
    print("2. 前向传播完整性检查")
    print("=" * 60)
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        
        model = Reloc3rRelpose(img_size=224)  # 使用小尺寸测试
        model.train()
        
        # 创建测试数据
        batch_size = 2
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
        
        # 前向传播
        with torch.no_grad():
            output1, output2 = model(view1, view2)
        
        print("✅ 前向传播成功")
        
        # 检查输出结构
        expected_keys = ['pose', 'desc', 'conf', 'fusion_alpha', 'correspondence_weights', 'pose_reg']
        
        print("\n输出结构检查:")
        for key in expected_keys:
            if key in output1:
                if isinstance(output1[key], torch.Tensor):
                    print(f"   ✅ {key}: {output1[key].shape}")
                else:
                    print(f"   ✅ {key}: {type(output1[key])}")
            else:
                print(f"   ❌ 缺少 {key}")
        
        # 检查FAR相关输出
        if 'fusion_alpha' in output1 and 'correspondence_weights' in output1:
            alpha = output1['fusion_alpha']
            w_i = output1['correspondence_weights']
            
            print(f"\nFAR输出检查:")
            print(f"   - Alpha shape: {alpha.shape}")
            print(f"   - Alpha range: [{alpha.min():.4f}, {alpha.max():.4f}]")
            print(f"   - Alpha mean: {alpha.mean():.4f}")
            print(f"   - Weights shape: {w_i.shape}")
            print(f"   - Weights range: [{w_i.min():.4f}, {w_i.max():.4f}]")
            print(f"   - Weights sum: {w_i.sum(dim=-1).mean():.4f} (should be ~1)")
            
            # 检查权重是否是有效的概率分布
            weights_sum = w_i.sum(dim=-1)
            if torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-3):
                print("   ✅ 对应关系权重是有效的概率分布")
            else:
                print("   ⚠️  对应关系权重分布可能有问题")
                
        return True
        
    except Exception as e:
        print(f"❌ 前向传播检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_loss_computation():
    """检查损失计算的完整性"""
    print("\n" + "=" * 60)
    print("3. 损失计算完整性检查")
    print("=" * 60)
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        from reloc3r.loss import loss_of_one_batch, RelativeCameraPoseRegression, L21Loss
        
        model = Reloc3rRelpose(img_size=224)
        model.train()
        
        # 创建测试数据
        batch_size = 1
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
        criterion = RelativeCameraPoseRegression(L21Loss())
        device = torch.device('cpu')
        
        # 计算损失
        total_loss, loss_details = loss_of_one_batch(
            batch=batch,
            model=model,
            criterion=criterion,
            device=device,
            use_amp=False,
            ret='loss'
        )
        
        print("✅ 损失计算成功")
        print(f"   - 总损失: {total_loss.item():.6f}")
        
        # 检查FAR相关损失
        far_loss_keys = [
            'far_loss', 'far_alpha_reg_loss', 'far_smoothness_loss', 
            'far_consistency_loss', 'far_alpha_mean', 'far_weights_entropy'
        ]
        
        print("\nFAR损失检查:")
        far_found = False
        for key in far_loss_keys:
            if key in loss_details:
                print(f"   ✅ {key}: {loss_details[key]:.6f}")
                far_found = True
            else:
                print(f"   ❌ 缺少 {key}")
        
        if far_found:
            print("✅ FAR损失计算正常")
        else:
            print("❌ FAR损失未计算")
            return False
            
        # 检查其他损失组件
        other_loss_keys = ['pose_loss', 'desc_loss', 'cycle_loss']
        print("\n其他损失检查:")
        for key in other_loss_keys:
            if key in loss_details:
                print(f"   ✅ {key}: {loss_details[key]:.6f}")
            else:
                print(f"   ❌ 缺少 {key}")
                
        return True
        
    except Exception as e:
        print(f"❌ 损失计算检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_gradient_flow():
    """检查梯度流的完整性"""
    print("\n" + "=" * 60)
    print("4. 梯度流完整性检查")
    print("=" * 60)
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        from reloc3r.loss import loss_of_one_batch, RelativeCameraPoseRegression, L21Loss
        
        model = Reloc3rRelpose(img_size=224)
        model.train()
        
        # 创建测试数据
        batch_size = 1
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
        criterion = RelativeCameraPoseRegression(L21Loss())
        device = torch.device('cpu')
        
        # 清零梯度
        model.zero_grad()
        
        # 计算损失并反向传播
        total_loss, loss_details = loss_of_one_batch(
            batch=batch,
            model=model,
            criterion=criterion,
            device=device,
            use_amp=False,
            ret='loss'
        )
        
        total_loss.backward()
        
        print("✅ 反向传播成功")
        
        # 检查FusionTransformer的梯度
        print("\nFusionTransformer梯度检查:")
        fusion_grad_count = 0
        fusion_total_params = 0
        
        for name, param in model.fusion_transformer.named_parameters():
            fusion_total_params += 1
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                if grad_norm > 1e-8:
                    print(f"   ✅ {name}: 梯度范数 = {grad_norm:.8f}")
                    fusion_grad_count += 1
                else:
                    print(f"   ⚠️  {name}: 梯度过小 = {grad_norm:.8f}")
            else:
                print(f"   ❌ {name}: 无梯度")
        
        print(f"\n梯度统计:")
        print(f"   - FusionTransformer参数总数: {fusion_total_params}")
        print(f"   - 有有效梯度的参数: {fusion_grad_count}")
        print(f"   - 梯度覆盖率: {fusion_grad_count/fusion_total_params*100:.1f}%")
        
        if fusion_grad_count > 0:
            print("✅ FusionTransformer有梯度，会被训练")
        else:
            print("❌ FusionTransformer无梯度，不会被训练")
            return False
        
        # 检查其他关键模块的梯度
        print("\n其他模块梯度检查:")
        modules_to_check = [
            ('pose_head', getattr(model, '_downstream_head', None)),
            ('encoder', getattr(model, 'encoder', None)), 
        ]
        
        for module_name, module in modules_to_check:
            if module is None:
                print(f"   ⚠️  {module_name}: 模块不存在或未找到")
                continue
                
            has_grad = False
            for name, param in module.named_parameters():
                if param.grad is not None and param.grad.norm().item() > 1e-8:
                    print(f"   ✅ {module_name}: 有梯度")
                    has_grad = True
                    break
            
            if not has_grad:
                print(f"   ⚠️  {module_name}: 无有效梯度")
        
        return True
        
    except Exception as e:
        print(f"❌ 梯度流检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_training_logs():
    """检查训练日志"""
    print("\n" + "=" * 60)
    print("5. 训练日志检查")
    print("=" * 60)
    
    log_path = "/cis/home/jli435/reloc3r_new/reloc3r_FAR/checkpoints/_scannetpp-only_512_Conf_FAR/log.txt"
    
    if not os.path.exists(log_path):
        print("❌ 训练日志文件不存在")
        return False
    
    try:
        with open(log_path, 'r') as f:
            lines = f.readlines()
        
        print(f"✅ 找到训练日志，共 {len(lines)} 行")
        
        # 检查最近的日志
        recent_logs = []
        for line in lines[-10:]:  # 最后10行
            line = line.strip()
            if line and line.startswith('{'):
                try:
                    log_data = json.loads(line)
                    recent_logs.append(log_data)
                except:
                    continue
        
        if recent_logs:
            latest_log = recent_logs[-1]
            print(f"\n最新训练状态:")
            
            # 检查基本训练信息
            if 'epoch' in latest_log:
                print(f"   - 当前Epoch: {latest_log['epoch']}")
            
            # 检查FAR相关损失
            far_loss_keys = [
                'train_far_loss', 'train_far_alpha_reg_loss', 
                'train_far_smoothness_loss', 'train_far_consistency_loss'
            ]
            
            far_losses_found = []
            for key in far_loss_keys:
                if key in latest_log:
                    far_losses_found.append(f"{key}: {latest_log[key]:.6f}")
            
            if far_losses_found:
                print("   ✅ FAR损失在训练日志中:")
                for loss_info in far_losses_found:
                    print(f"     - {loss_info}")
            else:
                print("   ⚠️  训练日志中未找到FAR损失")
            
            # 检查其他重要损失
            other_keys = ['train_pose_loss', 'train_desc_loss', 'train_total_loss']
            for key in other_keys:
                if key in latest_log:
                    print(f"   - {key}: {latest_log[key]:.6f}")
                    
        else:
            print("⚠️  无法解析训练日志")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练日志检查失败: {e}")
        return False

def main():
    """主函数"""
    print("FAR模块全面检查开始...")
    
    all_checks = [
        ("模型架构", check_model_architecture),
        ("前向传播", check_forward_pass),
        ("损失计算", check_loss_computation),
        ("梯度流", check_gradient_flow),
        ("训练日志", check_training_logs),
    ]
    
    results = {}
    
    for check_name, check_func in all_checks:
        print(f"\n执行 {check_name} 检查...")
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"❌ {check_name} 检查出现异常: {e}")
            results[check_name] = False
    
    # 总结结果
    print("\n" + "=" * 60)
    print("检查结果总结")
    print("=" * 60)
    
    passed_checks = 0
    total_checks = len(all_checks)
    
    for check_name, check_func in all_checks:
        status = "✅ 通过" if results[check_name] else "❌ 失败"
        print(f"{check_name}: {status}")
        if results[check_name]:
            passed_checks += 1
    
    print(f"\n总体结果: {passed_checks}/{total_checks} 检查通过")
    
    if passed_checks == total_checks:
        print("🎉 FAR模块完全正常，可以安全训练!")
        return True
    else:
        print("⚠️  存在问题，需要进一步调试")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)