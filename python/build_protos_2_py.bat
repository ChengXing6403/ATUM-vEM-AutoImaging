@echo off

set "workDir=%cd%"
set "scriptDir=%~dp0"

cd %scriptDir%

echo Clearing old generated gRPC py wrapper files...
del /Q /S protos_py\*.py >NUL
del /Q /S protos_py\*.pyi >NUL

echo.

echo generating gRPC py wrapper files...
python -m grpc_tools.protoc --version
echo output folder: protos_py/

@REM https://grpc.io/docs/languages/python/basics/#generating-grpc-interfaces-with-custom-package-path

python -m grpc_tools.protoc -I ../library/protos --python_out=./protos_py  --pyi_out=./protos_py --grpc_python_out=./protos_py ../library/protos/*.proto

cd %workDir%

echo done.