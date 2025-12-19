@echo off
REM Install PhoWhisper dependencies in 'stt' conda environment

echo ============================================================
echo Installing PhoWhisper Dependencies in 'stt' Environment
echo ============================================================
echo.

REM Activate stt environment
echo [1/5] Activating 'stt' conda environment...
call conda activate stt

echo.
echo [2/5] Uninstalling CPU-only PyTorch (if exists)...
pip uninstall torch torchvision torchaudio -y

echo.
echo [3/5] Installing PyTorch with CUDA 11.8 support...
echo This will download ~2-3GB, please wait...
echo.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo.
echo [4/5] Installing transformers and audio processing libraries...
pip install transformers soundfile librosa

echo.
echo [5/5] Verifying installation...
python verify_phowhisper.py

echo.
echo ============================================================
echo Done! You can now use PhoWhisper in the 'stt' environment.
echo ============================================================
echo.
echo To test:
echo   conda activate stt
echo   python test_phowhisper.py --model medium
echo.
pause
