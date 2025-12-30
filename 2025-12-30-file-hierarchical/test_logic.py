#!/usr/bin/env python3
"""
Simple test to verify the hidden file scanning logic
"""
from pathlib import Path

def scan_directory_logic(directory_path, include_hidden=False):
    """
    Test the logic for scanning directories with/without hidden files
    """
    file_names = []
    directory = Path(directory_path)
    
    for file_path in directory.rglob('*'):
        if file_path.is_file():
            # Check if the file or any parent directory is hidden
            is_hidden = any(part.startswith('.') for part in file_path.parts[len(directory.parts):])
            if not include_hidden and is_hidden:
                continue
            
            # Get relative path from the root directory
            relative_path = file_path.relative_to(directory)
            file_names.append(str(relative_path))
    
    return file_names

def test_scan_directory():
    print("Testing directory scanning functionality...")
    
    # Test 1: Scan without hidden files (default behavior)
    print("\n1. Testing scan without hidden files:")
    files_without_hidden = scan_directory_logic("test_dir", include_hidden=False)
    print(f"Files found (without hidden): {files_without_hidden}")
    print(f"Count: {len(files_without_hidden)}")
    
    # Test 2: Scan with hidden files
    print("\n2. Testing scan with hidden files:")
    files_with_hidden = scan_directory_logic("test_dir", include_hidden=True)
    print(f"Files found (with hidden): {files_with_hidden}")
    print(f"Count: {len(files_with_hidden)}")
    
    # Test 3: Compare results
    print("\n3. Comparison:")
    hidden_files_found = [f for f in files_with_hidden if f not in files_without_hidden]
    print(f"Hidden files and directories found: {hidden_files_found}")
    
    print("\nTest completed successfully!")

if __name__ == "__main__":
    test_scan_directory()