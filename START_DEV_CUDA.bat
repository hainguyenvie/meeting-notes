@echo off
REM Meetily Dev Mode with CUDA GPU
REM REQUIRES: CUDA Toolkit installed

echo Starting Meetily Dev Mode with CUDA GPU...
cd frontend

REM Set CUDA environment
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "CudaToolkitDir=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "PATH=%CUDA_PATH%\bin;%PATH%"

set WHISPER_USE_GPU=1
set RUST_LOG=info
pnpm run tauri:dev
