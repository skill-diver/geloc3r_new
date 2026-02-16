#!/usr/bin/env python3
"""
Test script for FAR-inspired hybrid optimization framework integration.
Tests the new components: FusionTransformer, enhanced RANSAC, scale-aware head, and auxiliary losses.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add the reloc3r path
sys.path.append('/cis/home/jli435/reloc3r_new/reloc3r_FAR')

def test_fusion_transformer():
    """Test the FusionTransformer module"""
    print("=== Testing FusionTransformer ===")
    
    from reloc3r.reloc3r_relpose import FusionTransformer
    
    # Create test data
    B, N, D = 2, 100, 24  # batch_size, num_correspondences, descriptor_dim
    desc1 = torch.randn(B, N, D)
    desc2 = torch.randn(B, N, D)
    
    # Initialize FusionTransformer
    fusion_transformer = FusionTransformer(dim=256, heads=4, depth=2)
    
    # Test forward pass
    try:
        alpha, w_i = fusion_transformer(desc1, desc2)
        
        print(f"✓ FusionTransformer forward pass successful")
        print(f"  - Alpha shape: {alpha.shape}, range: [{alpha.min():.3f}, {alpha.max():.3f}]")
        print(f"  - w_i shape: {w_i.shape}, sum: {w_i.sum(dim=1)}")
        print(f"  - w_i range: [{w_i.min():.3f}, {w_i.max():.3f}]")
        
        return True
    except Exception as e:
        print(f"✗ FusionTransformer test failed: {e}")
        return False

def test_enhanced_ransac():
    """Test the enhanced RANSAC solver"""
    print("\n=== Testing Enhanced RANSAC ===")
    
    from reloc3r.loss import enhanced_ransac
    
    # Create test data
    N = 50
    pts_3d = torch.randn(N, 3) * 2  # 3D points
    pts_2d = torch.randn(N, 2) * 100  # 2D projections
    weights = torch.rand(N)  # Random weights
    weights = weights / weights.sum()  # Normalize
    
    T_reg = torch.eye(4)  # Identity as prior
    T_reg[:3, 3] = torch.tensor([0.1, 0.2, 1.0])  # Add some translation
    
    intrinsics = torch.tensor([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=torch.float32)
    
    try:
        T_solver, inliers = enhanced_ransac(
            pts_3d, pts_2d, weights, T_reg, intrinsics,
            num_iterations=10, threshold=5.0
        )
        
        print(f"✓ Enhanced RANSAC successful")
        print(f"  - T_solver shape: {T_solver.shape}")
        print(f"  - Inliers: {inliers.sum().item()}/{len(inliers)}")
        print(f"  - Pose difference from prior: {torch.norm(T_solver - T_reg, 'fro'):.3f}")
        
        return True
    except Exception as e:
        print(f"✗ Enhanced RANSAC test failed: {e}")
        return False

def test_se3_interpolation():
    """Test SE(3) interpolation"""
    print("\n=== Testing SE(3) Interpolation ===")
    
    from reloc3r.loss import se3_interpolation
    
    # Create two test poses
    T1 = torch.eye(4)
    T1[:3, 3] = torch.tensor([1.0, 0.0, 0.0])
    
    T2 = torch.eye(4)
    T2[:3, 3] = torch.tensor([0.0, 1.0, 0.0])
    
    alpha = torch.tensor(0.5)  # 50-50 interpolation
    
    try:
        T_interp = se3_interpolation(alpha, T1, T2)
        
        print(f"✓ SE(3) interpolation successful")
        print(f"  - T1 translation: {T1[:3, 3]}")
        print(f"  - T2 translation: {T2[:3, 3]}")
        print(f"  - Interpolated translation: {T_interp[:3, 3]}")
        
        return True
    except Exception as e:
        print(f"✗ SE(3) interpolation test failed: {e}")
        return False

def test_model_integration():
    """Test the full model integration"""
    print("\n=== Testing Model Integration ===")
    
    try:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        
        # Create a small model for testing
        model = Reloc3rRelpose(
            img_size=224,
            patch_size=16,
            enc_embed_dim=512,
            enc_depth=6,
            enc_num_heads=8,
            dec_embed_dim=256,
            dec_depth=4,
            dec_num_heads=8
        )
        
        print(f"✓ Model initialization successful")
        print(f"  - FusionTransformer parameters: {sum(p.numel() for p in model.fusion_transformer.parameters()):,}")
        
        # Test with dummy data
        B, C, H, W = 1, 3, 224, 224
        view1 = {
            'img': torch.randn(B, C, H, W),
            'camera_intrinsics': torch.eye(3).unsqueeze(0),
            'camera_pose': torch.eye(4).unsqueeze(0)
        }
        view2 = {
            'img': torch.randn(B, C, H, W),
            'camera_intrinsics': torch.eye(3).unsqueeze(0),
            'camera_pose': torch.eye(4).unsqueeze(0)
        }
        
        model.eval()
        with torch.no_grad():
            output1, output2 = model(view1, view2)
        
        print(f"✓ Model forward pass successful")
        print(f"  - Output1 keys: {list(output1.keys())}")
        print(f"  - Output2 keys: {list(output2.keys())}")
        
        if 'alpha' in output1:
            print(f"  - Alpha: {output1['alpha'].item():.3f}")
        if 'scale' in output1:
            print(f"  - Scale: {output1['scale'].item():.3f}")
        
        return True
    except Exception as e:
        print(f"✗ Model integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_loss_integration():
    """Test the loss function integration"""
    print("\n=== Testing Loss Integration ===")
    
    try:
        from reloc3r.loss import loss_of_one_batch
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        
        # Create a minimal model and criterion
        model = Reloc3rRelpose(
            img_size=224,
            patch_size=16,
            enc_embed_dim=256,
            enc_depth=2,
            enc_num_heads=4,
            dec_embed_dim=128,
            dec_depth=2,
            dec_num_heads=4
        )
        
        # Mock criterion
        class MockCriterion:
            def __call__(self, view1, view2, output1, output2):
                return torch.tensor(1.0), {'mock_loss': 1.0}
        
        criterion = MockCriterion()
        
        # Create test batch
        B, C, H, W = 1, 3, 224, 224
        view1 = {
            'img': torch.randn(B, C, H, W),
            'camera_intrinsics': torch.eye(3).unsqueeze(0) * 200,  # reasonable intrinsics
            'camera_pose': torch.eye(4).unsqueeze(0),
            'depthmap': torch.ones(B, H//16, W//16) * 2.0  # reasonable depth
        }
        view2 = {
            'img': torch.randn(B, C, H, W),
            'camera_intrinsics': torch.eye(3).unsqueeze(0) * 200,
            'camera_pose': torch.eye(4).unsqueeze(0),
            'depthmap': torch.ones(B, H//16, W//16) * 2.0
        }
        
        batch = [view1, view2]
        device = torch.device('cpu')
        
        model.train()  # Set to training mode
        result = loss_of_one_batch(batch, model, criterion, device, ret='loss')
        
        total_loss, loss_details = result
        
        print(f"✓ Loss computation successful")
        print(f"  - Total loss: {total_loss.item():.4f}")
        print(f"  - Loss details keys: {list(loss_details.keys())}")
        
        # Check for new loss components
        new_losses = ['pose_consistency_loss', 'scale_loss']
        for loss_name in new_losses:
            if loss_name in loss_details:
                print(f"  - {loss_name}: {loss_details[loss_name]:.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Loss integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("FAR-inspired Hybrid Optimization Framework Integration Test")
    print("=" * 60)
    
    tests = [
        test_fusion_transformer,
        test_enhanced_ransac,
        test_se3_interpolation,
        test_model_integration,
        test_loss_integration
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("Test Summary:")
    test_names = [
        "FusionTransformer", "Enhanced RANSAC", "SE(3) Interpolation",
        "Model Integration", "Loss Integration"
    ]
    
    for name, result in zip(test_names, results):
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    total_passed = sum(results)
    print(f"\nTotal: {total_passed}/{len(results)} tests passed")
    
    if total_passed == len(results):
        print("🎉 All tests passed! FAR integration is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")

if __name__ == "__main__":
    main()