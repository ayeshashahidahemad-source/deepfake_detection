#!/usr/bin/env python3
"""
Run all tests for the deepfake detection system.
"""

import sys
import subprocess
from pathlib import Path

def run_test(test_file):
    """Run a single test file."""
    print(f"\n{'='*60}")
    print(f"Running: {test_file}")
    print('='*60)
    
    result = subprocess.run(
        [sys.executable, str(test_file)],
        cwd=Path(__file__).parent,
        capture_output=False
    )
    
    return result.returncode == 0


def main():
    """Run all tests."""
    print("Deepfake Detection System - Test Suite")
    print("="*60)
    
    test_dir = Path(__file__).parent / 'tests'
    test_files = [
        test_dir / 'test_model.py',
        test_dir / 'test_preprocessing.py'
    ]
    
    results = []
    for test_file in test_files:
        if test_file.exists():
            success = run_test(test_file)
            results.append((test_file.name, success))
        else:
            print(f"⚠ Test file not found: {test_file}")
            results.append((test_file.name, False))
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {test_name}")
    
    all_passed = all(success for _, success in results)
    
    print("="*60)
    if all_passed:
        print("✓ All tests passed!")
        return 0
    else:
        print("✗ Some tests failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())
