"""
Create Kaggle Upload Zip Package (Parallel Version)
Uses Unix path format to avoid Kaggle upload errors
"""
import zipfile
import os
import sys
import io
from pathlib import Path

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def create_kaggle_zip():
    """创建Kaggle上传压缩包"""
    upload_dir = Path("kaggle_upload_parallel")
    zip_path = Path("robotics_kaggle_parallel.zip")
    
    if not upload_dir.exists():
        print(f"[ERROR] Directory not found: {upload_dir}")
        print("  Please run prepare_kaggle_upload_parallel.ps1 first")
        return False
    
    # Remove old zip file
    if zip_path.exists():
        zip_path.unlink()
        print(f"Removed old zip file: {zip_path}")
    
    print(f"Creating zip file: {zip_path}")
    print(f"From directory: {upload_dir}")
    
    # Files and directories to exclude
    exclude_patterns = [
        '__pycache__',
        '*.pyc',
        '*.pyo',
        '*.pyd',
        '.git',
        '.gitignore',
        '.DS_Store',
        '*.swp',
        '*.swo',
        '*~',
        '.ipynb_checkpoints',
    ]
    
    def should_exclude(file_path: Path) -> bool:
        """Check if file should be excluded"""
        # Check filename
        for pattern in exclude_patterns:
            if pattern.startswith('*'):
                if file_path.name.endswith(pattern[1:]):
                    return True
            elif pattern in file_path.name:
                return True
        
        # Check if path contains excluded directories
        parts = file_path.parts
        for part in parts:
            if part in ['__pycache__', '.git', '.ipynb_checkpoints']:
                return True
        
        return False
    
    # Create zip file
    files_added = 0
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Walk through all files
        for root, dirs, files in os.walk(upload_dir):
            # Filter out excluded directories
            dirs[:] = [d for d in dirs if not should_exclude(Path(root) / d)]
            
            for file in files:
                file_path = Path(root) / file
                
                # Check if should exclude
                if should_exclude(file_path):
                    continue
                
                # Calculate relative path (relative to upload_dir)
                relative_path = file_path.relative_to(upload_dir)
                
                # Convert to Unix path format (use / instead of \)
                arcname = relative_path.as_posix()
                
                # Add to zip file
                zipf.write(file_path, arcname)
                files_added += 1
                
                if files_added % 100 == 0:
                    print(f"  Added {files_added} files...")
    
    print(f"\n[SUCCESS] Zip file created!")
    print(f"  File: {zip_path}")
    print(f"  Size: {zip_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Files: {files_added}")
    
    # Verify zip file structure
    print(f"\nVerifying zip file structure...")
    with zipfile.ZipFile(zip_path, 'r') as zipf:
        file_list = zipf.namelist()
        
        # Check required files
        required_files = [
            'src_pc/__init__.py',
            'src_pc/environments/__init__.py',
            'src_pc/training/parallel_trainer.py',
            'scripts/train_kaggle_parallel.py',
        ]
        
        missing_files = []
        for req_file in required_files:
            # Check if exists (path might be slightly different)
            found = any(req_file in f for f in file_list)
            if not found:
                missing_files.append(req_file)
        
        if missing_files:
            print(f"[WARNING] These files may be missing:")
            for f in missing_files:
                print(f"  - {f}")
        else:
            print(f"[OK] All required files present")
        
        # Check for Windows path separators
        windows_paths = [f for f in file_list if '\\' in f]
        if windows_paths:
            print(f"[WARNING] Found {len(windows_paths)} Windows path separators")
            print(f"  First 5 examples:")
            for f in windows_paths[:5]:
                print(f"    - {f}")
        else:
            print(f"[OK] All paths use Unix format (/)")
    
    return True

if __name__ == "__main__":
    success = create_kaggle_zip()
    exit(0 if success else 1)

