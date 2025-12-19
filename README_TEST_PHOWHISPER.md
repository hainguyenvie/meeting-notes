# Test PhoWhisper-large Vietnamese Model

Quick test script để so sánh PhoWhisper-large với Zipformer hiện tại.

## 🚀 Quick Start

### Bước 1: Cài đặt dependencies

```bash
conda activate stt

# Install PhoWhisper dependencies
pip install transformers torch soundfile librosa sounddevice

# Optional: Install for GPU acceleration (nếu có NVIDIA GPU)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Bước 2: Chạy test

**Option A: Test với file audio có sẵn**

```bash
# Test với file audio bất kỳ
python test_phowhisper.py path/to/audio.wav

# Hoặc test với HR meeting transcript (nếu có audio file)
python test_phowhisper.py test_audio.wav
```

**Option B: Record và test (không cần file audio)**

```bash
# Script sẽ tự record 10 giây từ mic
python test_phowhisper.py

# Sau đó nói tiếng Việt vào microphone
```

## 📊 Output Mẫu

```
======================================================================
🔬 MODEL COMPARISON TEST
======================================================================

📊 Testing PhoWhisper-large...
──────────────────────────────────────────────────────────────────────
🚀 Loading PhoWhisper model: vinai/PhoWhisper-large
   (This may take 30-60 seconds on first run...)
✅ Model loaded in 45.2s
   Device: CUDA
   Model size: ~3072 MB

📝 Transcribing: test_audio.wav
   Audio loaded: 8.50s, 16000Hz

✅ PhoWhisper Result:
   Text: Xin chào các anh chị chúng ta bắt đầu cuộc họp hôm nay về vấn đề nhân sự

   ⏱️  Timing Breakdown:
      Audio loading:  125.3ms
      Preprocessing:  89.2ms
      Inference:      2341.8ms
      Decoding:       45.1ms
      ─────────────────────────────
      Total:          2601.4ms

   📈 Performance:
      Audio duration: 8.50s
      RTF (Real-Time Factor): 0.31x
      ✅ Faster than realtime (3.3x speed)

======================================================================

📊 Testing Zipformer (for comparison)...
──────────────────────────────────────────────────────────────────────

✅ Zipformer Result:
   Text: XIN CHÀO CÁC ANH CHỊ CHÚNG TA BẮT ĐẦU CUỘC HỌP HÔM NAY VỀ VẤN ĐỀ NHÂN SỰ

   ⏱️  Total time: 1205.6ms
   📈 RTF: 0.14x

======================================================================
📊 COMPARISON SUMMARY
======================================================================

Metric                    PhoWhisper           Zipformer           
──────────────────────────────────────────────────────────────────────
Transcription             Xin chào các...      XIN CHÀO CÁC...     
Processing Time           2601ms               1206ms
RTF                       0.31x                0.14x
Speed vs Realtime         3.3x                 7.1x

🏆 Zipformer is FASTER

💡 Note: PhoWhisper typically has better accuracy (WER ~4.67%)
         while Zipformer is faster. Compare transcription quality!

======================================================================
```

## 🔍 Điểm Cần Chú Ý

### PhoWhisper-large

**✅ Ưu điểm:**
- **Accuracy cao nhất**: WER ~4.67% (VIVOS benchmark)
- Giữ được tone marks và dấu câu tốt
- Case-sensitive (chữ hoa/thường đúng ngữ pháp)
- Support timestamps (nếu cần)

**⚠️ Nhược điểm:**
- Model lớn (~3GB)
- Chậm hơn Zipformer (~2-3x)
- Cần GPU để realtime (CPU chỉ đạt ~0.3-0.5x realtime)

### Zipformer (hiện tại)

**✅ Ưu điểm:**
- **Rất nhanh**: ~7x realtime trên CPU
- Model nhỏ (~30MB)
- Đủ tốt cho general use

**⚠️ Nhược điểm:**
- WER cao hơn (~8-12% estimated)
- Không có dấu câu
- Thường uppercase toàn bộ

## 💡 Khi Nào Dùng PhoWhisper?

Cân nhắc upgrade nếu:

- ✅ Độ chính xác là ưu tiên số 1
- ✅ Có GPU (RTX 3060 của bạn)
- ✅ Chấp nhận chậm hơn 2-3x
- ✅ Cần dấu câu và case-sensitive

Giữ nguyên Zipformer nếu:

- ✅ Tốc độ quan trọng
- ✅ CPU-only workflow
- ✅ Accuracy hiện tại đủ dùng

## 🐛 Troubleshooting

### Lỗi: "CUDA out of memory"

```bash
# Dùng CPU thay vì GPU (chậm hơn)
export CUDA_VISIBLE_DEVICES=""
python test_phowhisper.py audio.wav
```

### Lỗi: "Model download failed"

```bash
# Download model trước
python -c "from transformers import WhisperForConditionalGeneration; WhisperForConditionalGeneration.from_pretrained('vinai/PhoWhisper-large')"
```

### Lỗi: "ImportError: No module named 'transformers'"

```bash
pip install transformers torch soundfile librosa
```

## 📝 Test Cases Đề Xuất

1. **Numbers**: "một hai ba bốn năm sáu bảy tám chín mười"
2. **Meeting**: Use test_transcript_hr_meeting.txt nếu có audio
3. **Noisy**: Test với background noise
4. **Long audio**: Test với audio >1 phút

## ⚡ GPU Acceleration

Nếu muốn dùng GPU (RTX 3060):

```bash
# Check CUDA available
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Should print: CUDA: True

# Run test (sẽ tự động dùng GPU)
python test_phowhisper.py audio.wav
```

## 🎯 Next Steps

Sau khi test:

1. **Compare accuracy**: So sánh kết quả với ground truth
2. **Check speed**: RTF có đủ nhanh cho use case không?
3. **Decide**: 
   - Nếu accuracy cải thiện đáng kể → Tell me to integrate
   - Nếu không đáng → Stick with optimized Zipformer

---

**Made for Vietnamese transcription testing** 🇻🇳
