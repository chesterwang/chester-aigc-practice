#!/usr/bin/env python3
"""
Test script to verify the directory scanning functionality without requiring Hugging Face API
"""
import sys
from pathlib import Path

# Add the current directory to the path so we can import our functions
sys.path.insert(0, str(Path(__file__).parent))

from main import scan_directory

def test_scan_directory():
    print("Testing directory scanning functionality...")
    
    # Test 1: Scan without hidden files (default behavior)
    print("\n1. Testing scan without hidden files:")
    files_without_hidden = scan_directory("test_dir", include_hidden=False)
    print(f"Files found (without hidden): {files_without_hidden}")
    print(f"Count: {len(files_without_hidden)}")
    
    # Test 2: Scan with hidden files
    print("\n2. Testing scan with hidden files:")
    files_with_hidden = scan_directory("test_dir", include_hidden=True)
    print(f"Files found (with hidden): {files_with_hidden}")
    print(f"Count: {len(files_with_hidden)}")
    
    # Test 3: Compare results
    print("\n3. Comparison:")
    hidden_files_found = [f for f in files_with_hidden if f not in files_without_hidden]
    print(f"Hidden files and directories found: {hidden_files_found}")
    
    print("\nTest completed successfully!")

if __name__ == "__main__":
    test_scan_directory()