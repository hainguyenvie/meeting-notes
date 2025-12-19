# 🎯 Switch Between Zipformer & PhoWhisper

Quick guide to switch transcription models.

## ✅ Đã Sửa: "Invalid provider" Error

Fixed! PhoWhisper is now recognized as valid provider.

## 🔄 How to Switch Models

### Option 1: Chạy Switch Script (RECOMMENDED)

**Switch to PhoWhisper:**
```powershell
python switch_to_phowhisper.py
```

**Switch to Zipformer:**
```powershell
python switch_to_zipformer.py
```

### Option 2: Manual SQL

Open database: `C:\Users\OS\AppData\Roaming\com.meetily.ai\meeting_minutes.sqlite`

**Switch to PhoWhisper:**
```sql
UPDATE transcript_settings 
SET provider = 'phowhisper', 
    model = 'phowhisper-medium'
WHERE id = 1;
```

**Switch to Zipformer:**
```sql
UPDATE transcript_settings 
SET provider = 'zipformer', 
    model = 'sherpa-onnx-zipformer-vi-2025-04-20'
WHERE id = 1;
```

### After Switching

1. **Restart app** (Ctrl+C and rerun `pnpm run tauri:dev`)
2. **Wait for model load** (~6s for Zipformer, ~30-60s for PhoWhisper)
3. **Start recording** and test!

---

## 🆚 Model Comparison

| Feature | Zipformer | PhoWhisper-medium |
|---------|-----------|-------------------|
| **Speed** | ⚡ ~7x realtime | ~3x realtime |
| **Accuracy** | Good (~10% WER) | **Better (~5% WER)** ⭐ |
| **Load Time** | ~6s | ~30-60s |
| **Case** | ALL CAPS | **Proper Case** ✓ |
| **Memory** | ~1GB RAM | ~3GB RAM |
| **Best For** | Fast transcription | High accuracy needed |

---

## 🔧 Troubleshooting

### "Invalid provider: phowhisper"
**Fixed!** Rebuild app:
```powershell
cd frontend
pnpm run tauri:dev
```

### Model won't load
**Check environment:**
```powershell
conda activate stt
python verify_phowhisper.py
```

### After rebuild, verify database setting:
```sql
SELECT provider, model FROM transcript_settings WHERE id = 1;
```

Should show: `phowhisper | phowhisper-medium`

---

## 💡 Tips

- **Default**: Zipformer (fast & reliable)
- **Important meetings**: Switch to PhoWhisper for better accuracy
- **Switch anytime**: No need to uninstall anything
- **Model cache**: Each model loads once per app session
