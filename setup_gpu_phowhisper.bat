@echo off
REM Setup GPU PyTorch for PhoWhisper Environment

echo ============================================================
echo Installing GPU-enabled PyTorch in 'phowhisper' environment
echo ============================================================
echo.

REM Activate phowhisper environment
call conda activate phowhisper

echo [1/3] Uninstalling CPU-only PyTorch...
pip uninstall torch torchvision torchaudio -y

echo.
echo [2/3] Installing CUDA 11.8 PyTorch (this will take ~5-10 minutes)...
echo Download size: ~2-3GB
echo.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo.
echo [3/3] Verifying GPU support...
python -c "import torch; print(''); print('='*60); print('GPU Setup Complete!'); print('='*60); print(''); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}'); print(''); print('='*60)"

echo.
echo Done! You can now run test_phowhisper.py with GPU acceleration.
echo.
pause
