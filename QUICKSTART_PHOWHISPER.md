# 🚀 Quick Start: Test PhoWhisper với GPU

## Bước 1: Setup GPU (đang chạy...)

Script `setup_gpu_phowhisper.bat` đang:
- ✅ Activate môi trường `phowhisper`
- 🔄 Uninstall PyTorch CPU-only  
- 🔄 Download & install PyTorch + CUDA 11.8 (~2-3GB)
- ⏳ **Chờ ~5-10 phút**...

## Bước 2: Test PhoWhisper

Sau khi install xong:

```powershell
# Activate environment
conda activate phowhisper

# Test với recording từ mic (10 giây)
python test_phowhisper.py

# Hoặc test với file audio
python test_phowhisper.py path/to/audio.wav
```

## Expected Output

```
🚀 Loading PhoWhisper model: vinai/PhoWhisper-large
✅ Model loaded in 32.1s
   Device: CUDA  ← Phải thấy CUDA, không phải CPU!
   Model size: ~3072 MB

📝 Transcribing: test.wav
   Audio loaded: 8.50s, 16000Hz

✅ PhoWhisper Result:
   Text: Xin chào các anh chị...
   
   RTF: 0.25x  ← ~4x faster than realtime với GPU!
   ✅ Faster than realtime (4.0x speed)
```

## Troubleshooting

### Vẫn thấy "Device: CPU"

```powershell
# Check lại CUDA
conda activate phowhisper
python check_cuda.py
```

Nếu vẫn `CUDA: False`, chạy lại:
```powershell
.\setup_gpu_phowhisper.bat
```

### "ImportError: No module named 'transformers'"

```powershell
conda activate phowhisper
pip install transformers soundfile librosa sounddevice
```

## Files

- [`test_phowhisper.py`](file:///d:/viettel/meeting-minutes/meeting-minutes/test_phowhisper.py) - Test script
- [`setup_gpu_phowhisper.bat`](file:///d:/viettel/meeting-minutes/meeting-minutes/setup_gpu_phowhisper.bat) - GPU setup
- [`check_cuda.py`](file:///d:/viettel/meeting-minutes/meeting-minutes/check_cuda.py) - Verify CUDA
- [`GPU_SETUP.md`](file:///d:/viettel/meeting-minutes/meeting-minutes/GPU_SETUP.md) - Full guide
