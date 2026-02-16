#!/usr/bin/env python3
"""
Check and install required dependencies for FAR-inspired reloc3r.
"""

import sys
import subprocess
import importlib

def check_and_install_dependency(package_name, import_name=None, install_name=None):
    """Check if a package is installed, and install it if not."""
    if import_name is None:
        import_name = package_name
    if install_name is None:
        install_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✓ {package_name} is available")
        return True
    except ImportError:
        print(f"✗ {package_name} not found, installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", install_name])
            print(f"✓ {package_name} installed successfully")
            return True
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package_name}")
            return False

def main():
    """Check all required dependencies."""
    print("Checking FAR-inspired reloc3r dependencies...")
    print("=" * 50)
    
    dependencies = [
        ("OpenCV", "cv2", "opencv-python"),
        ("SciPy", "scipy", "scipy"),
        ("NumPy", "numpy", "numpy"),
    ]
    
    all_ok = True
    for package_name, import_name, install_name in dependencies:
        if not check_and_install_dependency(package_name, import_name, install_name):
            all_ok = False
    
    # Special check for scipy spatial transformations
    print("\nChecking specific scipy modules...")
    try:
        from scipy.spatial.transform import Rotation, Slerp
        print("✓ scipy.spatial.transform available")
    except ImportError:
        print("✗ scipy.spatial.transform not available")
        all_ok = False
    
    print("\n" + "=" * 50)
    if all_ok:
        print("🎉 All dependencies are satisfied!")
        print("You can now run your FAR-inspired reloc3r training.")
    else:
        print("⚠️  Some dependencies are missing. Please install them manually.")
        print("Try: pip install opencv-python scipy numpy")

if __name__ == "__main__":
    main()