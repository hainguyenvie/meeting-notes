# Install PhoWhisper Dependencies in STT Environment

Quick script to install all required dependencies for PhoWhisper in your `stt` conda environment.

## 📦 Dependencies to Install

1. **PyTorch with CUDA 11.8** (~2-3GB)
   - torch
   - torchvision
   - torchaudio

2. **Transformers** (~500MB first time)
   - transformers (HuggingFace)

3. **Audio Processing**
   - soundfile
   - librosa

## 🚀 Quick Install

```powershell
# Run the batch script
.\install_phowhisper_deps_stt.bat
```

**Time**: ~5-10 minutes (depending on internet speed)

## 📝 Manual Install (if script fails)

```powershell
# Step 1: Activate environment
conda activate stt

# Step 2: Uninstall CPU-only PyTorch (if exists)
pip uninstall torch torchvision torchaudio -y

# Step 3: Install CUDA PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Step 4: Install other dependencies
pip install transformers soundfile librosa

# Step 5: Verify
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## ✅ Verification

After installation, you should see:

```
============================================================
Installation Complete!
============================================================

PyTorch version: 2.x.x+cu118
CUDA available: True
Transformers version: 4.x.x

GPU: NVIDIA GeForce RTX 3060 Laptop GPU
CUDA version: 11.8

============================================================
```

If `CUDA available: False`, then PyTorch will use CPU (slower but still works).

## 🎯 Testing

After installation:

```powershell
conda activate stt

# Test with medium model (recommended for RTX 3060)
python test_phowhisper.py --model medium

# Or test with small model (faster)
python test_phowhisper.py --model small
```

## 📊 Package Sizes

| Package | Size | Notes |
|---------|------|-------|
| torch+cu118 | ~2.5GB | GPU acceleration |
| torchvision | ~200MB | Image processing (dependency) |
| torchaudio | ~100MB | Audio utilities |
| transformers | ~500MB | HuggingFace models |
| soundfile | ~10MB | Audio I/O |
| librosa | ~50MB | Audio analysis (optional but useful) |
| **Total** | **~3.4GB** | One-time download |

## 🔧 Troubleshooting

### Issue: "conda: command not found"

**Solution**: Run from Anaconda PowerShell Prompt, not regular PowerShell.

### Issue: "CUDA available: False"

**Possible causes**:
1. Downloaded CPU version instead of CUDA
2. NVIDIA driver not installed/updated
3. CUDA toolkit mismatch

**Solution**:
```powershell
# Reinstall with CUDA explicitly
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Issue: "No module named 'transformers'"

**Solution**:
```powershell
conda activate stt
pip install transformers
```

### Issue: Download too slow

**Solution**: Use conda-forge mirror or retry during off-peak hours.

## 🎬 After Installation

1. **Test PhoWhisper**:
   ```powershell
   python test_phowhisper.py --model medium
   ```

2. **Build App**:
   ```powershell
   cd frontend
   pnpm run tauri:dev
   ```

3. **Switch to PhoWhisper**:
   ```sql
   UPDATE transcript_settings SET provider='phowhisper', model='phowhisper-medium';
   ```

---

**Note**: Install script automatically detects if packages are already installed and skips them.
