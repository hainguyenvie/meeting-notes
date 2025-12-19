#!/usr/bin/env python3
"""
Extract and install sherpa-onnx-zipformer-vi-2025-04-20 model
"""

import tarfile
import shutil
from pathlib import Path
import os

# Paths
temp_archive = Path(os.environ['TEMP']) / "sherpa-onnx-zipformer-vi-2025-04-20.tar.bz2"
extract_dir = Path(os.environ['TEMP']) / "sherpa_extract"
target_dir = Path("C:/Users/OS/AppData/Roaming/com.meetily.ai/models/zipformer")

print(f"📦 Extracting {temp_archive.name}...")

# Extract
extract_dir.mkdir(exist_ok=True)
with tarfile.open(temp_archive, 'r:bz2') as tar:
    tar.extractall(extract_dir)

# Find extracted folder
extracted = list(extract_dir.glob("sherpa-onnx-*"))[0]

# Copy model files
print(f"📂 Installing model files to {target_dir}...")
target_dir.mkdir(parents=True, exist_ok=True)

model_files = [
    "encoder-epoch-12-avg-8.onnx",
    "decoder-epoch-12-avg-8.onnx",
    "joiner-epoch-12-avg-8.onnx",
    "tokens.txt",
    "bpe.model",
]

for file in model_files:
    src = extracted / file
    dst = target_dir / file
    if src.exists():
        shutil.copy2(src, dst)
        print(f"  ✅ {file} ({src.stat().st_size / 1024 / 1024:.1f} MB)")
    else:
        print(f"  ⚠️  {file} not found")

# Cleanup
print("🧹 Cleaning up...")
shutil.rmtree(extract_dir)
os.remove(temp_archive)

print(f"\n✅ Model installed successfully!")
print(f"📁 Location: {target_dir}")
