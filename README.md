# NBIF-precision-imaging
Collaboration files for the development of precision imaging automation for NBIF.  This repo
contains:

1. Copies of the Rhodium DMS gRPC proto files
2. Python scripts and helper functions for working with image data stored in the rhodium DMS

## Folder structure

- library - supporting and reference files for us in development
- library/protos - copies of the proto files for the Rhodium DMS gRPC server
- python - all python development files
- python/protos_py - auto-generated python wrappers for the gRPC proto files.  Generate this with `build_protos_2_py.bat`.

## Setting up gRPC-Python
1. Use `python -m pip install -r requirements.txt` to ensure you have the required modules installed.
2. Generate gRPC python wrapper code by running `build_protos_2_py.bat`
