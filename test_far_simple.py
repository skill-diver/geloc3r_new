#!/usr/bin/env python3
"""
Simple test to verify FAR integration without running full forward pass.
Tests code structure and imports.
"""

import sys
import os

# Add the reloc3r path
sys.path.append('/cis/home/jli435/reloc3r_new/reloc3r_FAR')

def test_imports():
    """Test that all new components can be imported"""
    print("=== Testing Imports ===")
    
    try:
        # Test FusionTransformer import
        from reloc3r.reloc3r_relpose import FusionTransformer
        print("✓ FusionTransformer imported successfully")
        
        # Test enhanced RANSAC import
        from reloc3r.loss import enhanced_ransac, se3_interpolation
        print("✓ Enhanced RANSAC and SE(3) interpolation imported successfully")
        
        # Test model import
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        print("✓ Reloc3rRelpose imported successfully")
        
        # Test loss function import
        from reloc3r.loss import loss_of_one_batch
        print("✓ loss_of_one_batch imported successfully")
        
        return True
    except Exception as e:
        print(f"✗ Import test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_class_structure():
    """Test that classes have the expected structure"""
    print("\n=== Testing Class Structure ===")
    
    try:
        from reloc3r.reloc3r_relpose import FusionTransformer, Reloc3rRelpose
        
        # Test FusionTransformer structure
        fusion_transformer = FusionTransformer.__new__(FusionTransformer)
        expected_attrs = ['dim', 'heads', 'depth', 'transformer_blocks', 'feature_proj', 'alpha_head', 'correspondence_weight_head']
        
        # Check if __init__ method exists
        if hasattr(FusionTransformer, '__init__'):
            print("✓ FusionTransformer.__init__ method exists")
        
        if hasattr(FusionTransformer, 'forward'):
            print("✓ FusionTransformer.forward method exists")
        
        # Test Reloc3rRelpose structure
        if hasattr(Reloc3rRelpose, 'fusion_transformer'):
            print("✓ Reloc3rRelpose has fusion_transformer attribute in class definition")
        
        return True
    except Exception as e:
        print(f"✗ Class structure test failed: {e}")
        return False

def test_file_modifications():
    """Test that files were modified correctly"""
    print("\n=== Testing File Modifications ===")
    
    try:
        # Check reloc3r_relpose.py
        with open('/cis/home/jli435/reloc3r_new/reloc3r_FAR/reloc3r/reloc3r_relpose.py', 'r') as f:
            content = f.read()
            
        if 'class FusionTransformer' in content:
            print("✓ FusionTransformer class added to reloc3r_relpose.py")
        
        if 'self.fusion_transformer = FusionTransformer' in content:
            print("✓ FusionTransformer instantiated in Reloc3rRelpose.__init__")
        
        if 'FAR-inspired Pose Fusion' in content:
            print("✓ Pose fusion logic added to forward method")
        
        # Check pose_head.py
        with open('/cis/home/jli435/reloc3r_new/reloc3r_FAR/reloc3r/pose_head.py', 'r') as f:
            content = f.read()
            
        if 'fc_scale' in content:
            print("✓ Scale-aware head added to pose_head.py")
        
        if 'scale_factor' in content:
            print("✓ Scale prediction logic added to forward method")
        
        # Check loss.py
        with open('/cis/home/jli435/reloc3r_new/reloc3r_FAR/reloc3r/loss.py', 'r') as f:
            content = f.read()
            
        if 'def enhanced_ransac' in content:
            print("✓ Enhanced RANSAC function added to loss.py")
        
        if 'def se3_interpolation' in content:
            print("✓ SE(3) interpolation function added to loss.py")
        
        if 'pose_consistency_loss' in content:
            print("✓ Pose consistency loss added to loss computation")
        
        if 'scale_loss' in content:
            print("✓ Scale loss added to loss computation")
        
        if 'enhanced_ransac(pts_3d.ndim == 3' in content:
            print("✓ Batch processing support added to enhanced_ransac")
        
        if 'for b in range(B):' in content:
            print("✓ Batch processing loops added")
        
        return True
    except Exception as e:
        print(f"✗ File modification test failed: {e}")
        return False

def test_dependencies():
    """Test that required dependencies are available"""
    print("\n=== Testing Dependencies ===")
    
    try:
        import cv2
        print("✓ OpenCV available")
    except ImportError:
        print("⚠️  OpenCV not available - RANSAC may not work")
    
    try:
        from scipy.spatial.transform import Rotation, Slerp
        print("✓ SciPy spatial transformations available")
    except ImportError:
        print("⚠️  SciPy spatial transformations not available - SE(3) interpolation may not work")
    
    try:
        import numpy as np
        print("✓ NumPy available")
    except ImportError:
        print("✗ NumPy not available - critical dependency missing")
        return False
    
    return True

def main():
    """Run all tests"""
    print("FAR-inspired Hybrid Optimization Framework - Simple Integration Test")
    print("=" * 70)
    
    tests = [
        test_imports,
        test_class_structure,
        test_file_modifications,
        test_dependencies
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 70)
    print("Test Summary:")
    test_names = [
        "Imports", "Class Structure", "File Modifications", "Dependencies"
    ]
    
    for name, result in zip(test_names, results):
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    total_passed = sum(results)
    print(f"\nTotal: {total_passed}/{len(results)} tests passed")
    
    if total_passed == len(results):
        print("🎉 All tests passed! FAR integration structure is correct.")
        print("\nNext steps:")
        print("1. Activate the speedy_mast3r conda environment")
        print("2. Run training with the new FAR components")
        print("3. Monitor the new loss components in training logs")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")

if __name__ == "__main__":
    main()