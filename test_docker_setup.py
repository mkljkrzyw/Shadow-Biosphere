#!/usr/bin/env python3
"""
Test script for HACK-4-SAGE Docker setup
This script validates that all required files exist and have correct structure.
"""

import os
import sys

REQUIRED_FILES = [
    'requirements.txt',
    'Dockerfile',
    'docker-compose.yml',
    '.dockerignore',
    'environment.yml',
    'main.py',
]

REQUIRED_DIRS = [
    'scripts/',
    'data/',
    'models/',
]

def check_file_exists(filepath):
    """Check if a file exists and is readable."""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        return True, f"✓ {filepath} ({size} bytes)"
    else:
        return False, f"✗ {filepath} (missing)"

def check_directory_exists(dirpath):
    """Check if a directory exists."""
    if os.path.exists(dirpath) and os.path.isdir(dirpath):
        return True, f"✓ {dirpath}"
    else:
        return False, f"✗ {dirpath} (missing)"

def check_dockerfile_content():
    """Check Dockerfile for important instructions."""
    try:
        with open('Dockerfile', 'r') as f:
            content = f.read()
        
        checks = []
        checks.append(('FROM pytorch/pytorch' in content, "FROM pytorch/pytorch"))
        checks.append(('WORKDIR /app' in content, "WORKDIR /app"))
        checks.append(('COPY requirements.txt' in content, "COPY requirements.txt"))
        checks.append(('EXPOSE 8501' in content, "EXPOSE 8501"))
        checks.append(('CMD ["python", "main.py", "--ui"]' in content, 'CMD ["python", "main.py", "--ui"]'))
        
        return checks
    except Exception as e:
        return [(False, f"Error reading Dockerfile: {e}")]

def check_requirements_content():
    """Check requirements.txt for key packages."""
    try:
        with open('requirements.txt', 'r') as f:
            content = f.read()
        
        key_packages = ['torch==', 'torch-geometric==', 'streamlit==', 'plotly==', 'networkx==']
        checks = []
        for pkg in key_packages:
            checks.append((pkg in content, pkg))
        
        return checks
    except Exception as e:
        return [(False, f"Error reading requirements.txt: {e}")]

def main():
    print("=" * 60)
    print("HACK-4-SAGE Docker Setup Validation")
    print("=" * 60)
    
    all_ok = True
    
    print("\n1. Checking required files:")
    for file in REQUIRED_FILES:
        exists, msg = check_file_exists(file)
        print(f"   {msg}")
        if not exists:
            all_ok = False
    
    print("\n2. Checking required directories:")
    for dir in REQUIRED_DIRS:
        exists, msg = check_directory_exists(dir)
        print(f"   {msg}")
        if not exists:
            all_ok = False
    
    print("\n3. Checking Dockerfile content:")
    docker_checks = check_dockerfile_content()
    for check_passed, check_msg in docker_checks:
        status = "✓" if check_passed else "✗"
        print(f"   {status} {check_msg}")
        if not check_passed:
            all_ok = False
    
    print("\n4. Checking requirements.txt content:")
    req_checks = check_requirements_content()
    for check_passed, check_msg in req_checks:
        status = "✓" if check_passed else "✗"
        print(f"   {status} Contains {check_msg}")
        if not check_passed:
            all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("✅ All checks passed! Docker setup is ready.")
        print("\nTo build and run the application:")
        print("   1. docker-compose build")
        print("   2. docker-compose up")
        print("\nThe dashboard will be available at: http://localhost:8501")
    else:
        print("❌ Some checks failed. Please review the issues above.")
    
    print("=" * 60)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())