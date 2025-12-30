r"""Build the C++ point ops extension (runs on machine with build tools).

Usage (PowerShell):
    venv\Scripts\python.exe scripts\build_point_ops.py

Requirements:
  - A C++ build toolchain (MSVC on Windows)
  - Python package `ninja` (pip install ninja)
"""
from src.models.perception import point_ops


def main():
    print("Building C++ point ops extension...")
    mod = point_ops._build_and_load()
    if mod is not None:
        print("Build succeeded: module loaded.")
    else:
        print("Build failed. See previous errors for details.")


if __name__ == '__main__':
    main()
