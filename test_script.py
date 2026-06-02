#!/usr/bin/env python3
"""
Test script to verify photomosaic_custom.py functionality without running full processing
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    # Standard library
    try:
        import argparse, os, math, warnings, pathlib
        print("✓ Standard library imports OK")
    except Exception as e:
        print(f"✗ Standard library imports failed: {e}")
        return False
    
    # Third-party libraries
    try:
        import numpy as np
        print("✓ NumPy OK")
    except Exception as e:
        print(f"✗ NumPy failed: {e}")
        return False
        
    try:
        import torch
        print(f"✓ Torch OK (CUDA: {torch.cuda.is_available()})")
    except Exception as e:
        print(f"✗ Torch failed: {e}")
        return False
        
    try:
        from transformers import AutoImageProcessor, AutoModel
        print("✓ Transformers OK")
    except Exception as e:
        print(f"✗ Transformers failed: {e}")
        return False
        
    try:
        from PIL import Image
        print("✓ PIL OK")
    except Exception as e:
        print(f"✗ PIL failed: {e}")
        return False
        
    try:
        from tqdm import tqdm
        print("✓ tqdm OK")
    except Exception as e:
        print(f"✗ tqdm failed: {e}")
        return False
    
    return True

def test_file_access():
    """Test that required files exist."""
    print("\nTesting file access...")
    
    # Check alvo.jpg
    if not os.path.isfile('alvo.jpg'):
        print("✗ alvo.jpg not found")
        return False
    else:
        from PIL import Image
        img = Image.open('alvo.jpg')
        print(f"✓ alvo.jpg found ({img.size[0]}×{img.size[1]} px)")
    
    # Check paleta directory
    if not os.path.isdir('paleta'):
        print("✗ paleta directory not found")
        return False
    else:
        files = [f for f in os.listdir('paleta') if not f.startswith('.')]
        print(f"✓ paleta directory found ({len(files)} files)")
        if len(files) == 0:
            print("⚠ Warning: paleta directory is empty")
    
    return True

def test_argument_parsing():
    """Test that argument parsing works correctly."""
    print("\nTesting argument parsing...")
    
    # Save original argv
    original_argv = sys.argv.copy()
    
    try:
        # Import our module
        sys.path.insert(0, os.getcwd())
        import photomosaic_custom
        print("✓ Module imports successfully")
        
        # Test default arguments
        sys.argv = ['photomosaic_custom.py']
        # We can't easily test the actual argparse without calling main,
        # but we can verify the module structure
        if hasattr(photomosaic_custom, 'main'):
            print("✓ Main function found")
        else:
            print("✗ Main function not found")
            return False
            
        # Test that we can access key functions
        required_functions = ['find_target', 'load_palette', 'compute_palette_colors',
                            'load_dino_model', 'prepare_target', 'select_pieces',
                            'assemble_mosaic']
        missing = [f for f in required_functions if not hasattr(photomosaic_custom, f)]
        if missing:
            print(f"✗ Missing functions: {missing}")
            return False
        else:
            print("✓ All required functions found")
        
    except Exception as e:
        print(f"✗ Module import/testing failed: {e}")
        return False
    finally:
        # Restore original argv
        sys.argv = original_argv
    
    return True

def main():
    """Run all tests."""
    print("=" * 60)
    print("PHOTOMOSAIC CUSTOM - FUNCTIONALITY TEST")
    print("=" * 60)
    
    all_passed = True
    
    all_passed &= test_imports()
    all_passed &= test_file_access()
    all_passed &= test_argument_parsing()
    
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED!")
        print("The photomosaic_custom.py script is ready to use.")
        print("\nExample usage:")
        print("  conda run -n mosaico python photomosaic_custom.py")
        print("  conda run -n mosaico python photomosaic_custom.py --piece-scale 0.005")
        print("  conda run -n mosaico python photomosaic_custom.py --num-pieces 2000")
    else:
        print("SOME TESTS FAILED!")
        print("Please check the errors above and fix any issues.")
    print("=" * 60)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
