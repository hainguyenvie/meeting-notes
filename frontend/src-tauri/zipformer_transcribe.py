#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zipformer Vietnamese Speech-to-Text Transcription Script

Usage: python zipformer_transcribe.py <audio_wav_path> <model_dir>

Outputs JSON: {"text": "transcription result"}
"""

import sys
import io
import json
import sherpa_onnx
import numpy as np
import soundfile as sf
import time  # For timing instrumentation

# Force UTF-8 encoding for stdout (Windows fix)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def load_audio_wav(wav_path):
    """Load audio from WAV file and return samples as numpy array."""
    start_time = time.time()
    # soundfile automatically handles all WAV formats including WAVE_FORMAT_EXTENSIBLE
    samples, sample_rate = sf.read(wav_path, dtype='float32')
    
    # Convert stereo to mono if needed
    if len(samples.shape) > 1 and samples.shape[1] > 1:
        samples = samples.mean(axis=1)
    
    # Ensure contiguous array
    samples = np.ascontiguousarray(samples)
    
    elapsed = (time.time() - start_time) * 1000
    print(f"⏱️ Audio loading: {elapsed:.1f}ms", file=sys.stderr, flush=True)
    
    return samples, sample_rate


def transcribe(audio_wav_path, model_dir):
    """
    Transcribe audio file using Zipformer model.
    
    Args:
        audio_wav_path: Path to 16kHz mono WAV file
        model_dir: Directory containing ONNX model files
    
    Returns:
        dict: {"text": "transcription"}
    """
    total_start = time.time()
    
    # Load audio
    samples, sample_rate = load_audio_wav(audio_wav_path)
    
    if sample_rate != 16000:
        raise ValueError(f"Expected 16kHz audio, got {sample_rate}Hz")
    
    # Initialize recognizer
    init_start = time.time()
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{model_dir}/encoder-epoch-20-avg-10.int8.onnx",
        decoder=f"{model_dir}/decoder-epoch-20-avg-10.int8.onnx",
        joiner=f"{model_dir}/joiner-epoch-20-avg-10.int8.onnx",
        tokens=f"{model_dir}/config.json",  # Use config.json for tokens
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )
    init_elapsed = (time.time() - init_start) * 1000
    print(f"⏱️ Model init: {init_elapsed:.1f}ms", file=sys.stderr, flush=True)
    
    # Create stream and transcribe
    inference_start = time.time()
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    inference_elapsed = (time.time() - inference_start) * 1000
    print(f"⏱️ Inference: {inference_elapsed:.1f}ms", file=sys.stderr, flush=True)
    
    # Get result
    text = stream.result.text.strip()
    
    total_elapsed = (time.time() - total_start) * 1000
    audio_duration = len(samples) / 16000 * 1000
    rtf = total_elapsed / audio_duration if audio_duration > 0 else 0
    print(f"⏱️ TOTAL: {total_elapsed:.1f}ms for {audio_duration:.1f}ms audio (RTF: {rtf:.2f}x)", file=sys.stderr, flush=True)
    
    return {"text": text}


def main():
    if len(sys.argv) != 3:
        print(json.dumps({"error": "Usage: python zipformer_transcribe.py <audio_wav> <model_dir>"}))
        sys.exit(1)
    
    audio_wav_path = sys.argv[1]
    model_dir = sys.argv[2]
    
    try:
        result = transcribe(audio_wav_path, model_dir)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        error_result = {
            "error": str(e),
            "text": ""
        }
        print(json.dumps(error_result))
        sys.exit(1)


if __name__ == "__main__":
    main()
