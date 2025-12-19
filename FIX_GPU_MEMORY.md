# Fix for "CUDA out of memory" Error

## Problem

```
RuntimeError: CUDA error: out of memory
```

Your RTX 3060 Laptop GPU has **6GB VRAM**, but PhoWhisper-large needs:
- Model: ~3GB
- Runtime (activations, gradients): ~3-4GB  
- **Total: ~6-8GB** ❌

## ✅ Solution 1: Use Smaller Model (Recommended)

PhoWhisper có nhiều sizes, nhỏ hơn = ít VRAM hơn:

```powershell
conda activate phowhisper

# Option A: Medium model (fits in 6GB GPU, still better than Zipformer)
python test_phowhisper.py --model medium

# Option B: Small model (fastest on GPU)
python test_phowhisper.py --model small

# Option C: Base model (very fast)
python test_phowhisper.py --model base
```

### Model Comparison

| Model | VRAM Needed | WER (VIVOS) | Speed (GPU) | Recommendation |
|-------|-------------|-------------|-------------|----------------|
| **medium** | ~4-5GB ✅ | 4.97% | 2-3x realtime | **Best cho RTX 3060** |
| small | ~3-4GB ✅ | 6.33% | 3-4x realtime | Good balance |
| base | ~2-3GB ✅ | 8.46% | 4-5x realtime | Fast but less accurate |
| large | ~6-8GB ❌ | 4.67% | 2-3x realtime | Too big for 6GB GPU |

## ✅ Solution 2: Use CPU Mode

Nếu muốn dùng large model:

```powershell
# Force CPU mode (slower but no memory limit)
python test_phowhisper.py --cpu --model large
```

**Trade-off**: Chậm hơn ~5-8x nhưng vẫn chạy được.

## 📊 Recommendation

**Cho RTX 3060 (6GB)**:

```powershell
# Best choice: Medium model with GPU
python test_phowhisper.py --model medium

# Still better than Zipformer:
# - WER: 4.97% vs ~10-12% (Zipformer)
# - Speed: ~3x realtime (acceptable)
# - Memory: Fits in 6GB ✅
```

## Test Again

```powershell
conda activate phowhisper

# Record and test with medium model
python test_phowhisper.py --model medium

# Or test with existing audio
python test_phowhisper.py test_recording.wav --model medium
```

Expected output:
```
✅ Model loaded in 28.5s
   Device: CUDA
   Model size: ~1536 MB
   
RTF: 0.28x
✅ Faster than realtime (3.6x speed)
```

## All Model Options

```bash
--model tiny    # Fastest, lowest accuracy (WER: 19%)
--model base    # Fast, good accuracy (WER: 8.5%)
--model small   # Balanced (WER: 6.3%)
--model medium  # Recommended for 6GB GPU (WER: 5.0%) ⭐
--model large   # Best accuracy but needs 8GB+ (WER: 4.7%)

--cpu          # Force CPU mode (slow but no GPU memory limit)
```
