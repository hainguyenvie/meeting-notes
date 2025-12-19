#!/usr/bin/env python3
"""
Test script for PhoWhisper-large Vietnamese ASR model
Compare with current Zipformer model for accuracy and speed

Usage:
    python test_phowhisper.py [audio_file.wav]
    
If no audio file provided, will record 10 seconds from microphone.
"""

import sys
import time
import numpy as np
import soundfile as sf
from pathlib import Path

try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import torch
except ImportError:
    print("❌ Missing dependencies. Install with:")
    print("   pip install transformers torch soundfile")
    sys.exit(1)


class PhoWhisperTester:
    """Test PhoWhisper-large model"""
    
    def __init__(self, model_name="vinai/PhoWhisper-large", force_cpu=False):
        """Initialize PhoWhisper model"""
        print(f"🚀 Loading PhoWhisper model: {model_name}")
        print("   (This may take 30-60 seconds on first run...)")
        
        start_time = time.time()
        
        # Load model and processor
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
        
        # Check for GPU
        if force_cpu:
            self.device = "cpu"
            print("   Using CPU (forced)")
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Try to move to GPU, fallback to CPU if out of memory
        if self.device == "cuda":
            try:
                print("   Attempting to load model to GPU...")
                self.model = self.model.to(self.device)
                print(f"   ✅ Successfully loaded to GPU")
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"   ⚠️  GPU out of memory! Falling back to CPU...")
                    print(f"   (Your RTX 3060 has 6GB VRAM, PhoWhisper-large needs ~6-8GB)")
                    print(f"   Tip: Use PhoWhisper-medium or base for GPU inference")
                    torch.cuda.empty_cache()  # Clear GPU memory
                    self.device = "cpu"
                    self.model = self.model.to(self.device)
                else:
                    raise e
        else:
            self.model = self.model.to(self.device)
        
        load_time = time.time() - start_time
        
        print(f"✅ Model loaded in {load_time:.1f}s")
        print(f"   Device: {self.device.upper()}")
        print(f"   Model size: ~{self._get_model_size_mb():.0f} MB")
        if self.device == "cpu":
            print(f"   ⚠️  CPU mode will be slower (~3-5x)")
        print()
    
    def _get_model_size_mb(self):
        """Estimate model size in MB"""
        param_size = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.model.buffers())
        return (param_size + buffer_size) / 1024 / 1024
    
    def transcribe(self, audio_path, language="vi"):
        """
        Transcribe audio file
        
        Args:
            audio_path: Path to WAV file
            language: Language code (default: "vi" for Vietnamese)
            
        Returns:
            Dict with transcription results and metrics
        """
        print(f"📝 Transcribing: {audio_path}")
        
        # Load audio
        load_start = time.time()
        audio, sample_rate = sf.read(audio_path)
        
        # Convert stereo to mono if needed
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        
        audio_duration = len(audio) / sample_rate
        load_time = (time.time() - load_start) * 1000
        
        print(f"   Audio loaded: {audio_duration:.2f}s, {sample_rate}Hz")
        
        # Prepare input
        prep_start = time.time()
        inputs = self.processor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt"
        )
        inputs = inputs.input_features.to(self.device)
        prep_time = (time.time() - prep_start) * 1000
        
        # Generate transcription
        inference_start = time.time()
        
        with torch.no_grad():
            # Force Vietnamese language
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=language, 
                task="transcribe"
            )
            
            predicted_ids = self.model.generate(
                inputs,
                forced_decoder_ids=forced_decoder_ids,
                max_length=448,  # Standard for Whisper
            )
        
        inference_time = (time.time() - inference_start) * 1000
        
        # Decode transcription
        decode_start = time.time()
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        decode_time = (time.time() - decode_start) * 1000
        
        # Calculate metrics
        total_time = load_time + prep_time + inference_time + decode_time
        rtf = total_time / (audio_duration * 1000)  # Real-Time Factor
        
        return {
            "text": transcription,
            "audio_duration_s": audio_duration,
            "load_time_ms": load_time,
            "prep_time_ms": prep_time,
            "inference_time_ms": inference_time,
            "decode_time_ms": decode_time,
            "total_time_ms": total_time,
            "rtf": rtf,
        }


def compare_models(audio_path, model_name="vinai/PhoWhisper-large", force_cpu=False):
    """Compare PhoWhisper with Zipformer (if available)"""
    print("=" * 70)
    print("🔬 MODEL COMPARISON TEST")
    print("=" * 70)
    print()
    
    # Test PhoWhisper
    print("📊 Testing PhoWhisper...")
    print("-" * 70)
    
    tester = PhoWhisperTester(model_name=model_name, force_cpu=force_cpu)
    pho_result = tester.transcribe(audio_path)
    
    print()
    print("✅ PhoWhisper Result:")
    print(f"   Text: {pho_result['text']}")
    print()
    print(f"   ⏱️  Timing Breakdown:")
    print(f"      Audio loading:  {pho_result['load_time_ms']:.1f}ms")
    print(f"      Preprocessing:  {pho_result['prep_time_ms']:.1f}ms")
    print(f"      Inference:      {pho_result['inference_time_ms']:.1f}ms")
    print(f"      Decoding:       {pho_result['decode_time_ms']:.1f}ms")
    print(f"      ─────────────────────────────")
    print(f"      Total:          {pho_result['total_time_ms']:.1f}ms")
    print()
    print(f"   📈 Performance:")
    print(f"      Audio duration: {pho_result['audio_duration_s']:.2f}s")
    print(f"      RTF (Real-Time Factor): {pho_result['rtf']:.2f}x")
    if pho_result['rtf'] < 1.0:
        print(f"      ✅ Faster than realtime ({1/pho_result['rtf']:.1f}x speed)")
    else:
        print(f"      ⚠️  Slower than realtime ({pho_result['rtf']:.2f}x)")
    
    print()
    print("=" * 70)
    
    # Compare with Zipformer if available
    try:
        import sherpa_onnx
        
        print()
        print("📊 Testing Zipformer (for comparison)...")
        print("-" * 70)
        
        # Try to find Zipformer model
        import os
        model_path = Path(os.path.expandvars(
            r"C:\Users\OS\AppData\Roaming\com.meetily.ai\models\zipformer"
        ))
        
        if not model_path.exists():
            # Try local path
            model_path = Path("zipformer-30m-rnnt-6000h")
        
        if model_path.exists():
            zip_start = time.time()
            
            recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_path / "encoder-epoch-12-avg-8.onnx"),
                decoder=str(model_path / "decoder-epoch-12-avg-8.onnx"),
                joiner=str(model_path / "joiner-epoch-12-avg-8.onnx"),
                tokens=str(model_path / "tokens.txt"),
                num_threads=8,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="modified_beam_search",
                max_active_paths=12,  # Your optimized config
            )
            
            # Load audio
            audio, sr = sf.read(audio_path)
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            
            # Transcribe
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, audio)
            recognizer.decode_stream(stream)
            
            zip_time = (time.time() - zip_start) * 1000
            zip_rtf = zip_time / (len(audio) / 16000 * 1000)
            
            print()
            print("✅ Zipformer Result:")
            print(f"   Text: {stream.result.text}")
            print()
            print(f"   ⏱️  Total time: {zip_time:.1f}ms")
            print(f"   📈 RTF: {zip_rtf:.2f}x")
            
            print()
            print("=" * 70)
            print("📊 COMPARISON SUMMARY")
            print("=" * 70)
            print()
            print(f"{'Metric':<25} {'PhoWhisper':<20} {'Zipformer':<20}")
            print("-" * 70)
            print(f"{'Transcription':<25} {pho_result['text'][:15]+'...':<20} {stream.result.text[:15]+'...':<20}")
            print(f"{'Processing Time':<25} {pho_result['total_time_ms']:.0f}ms{'':<15} {zip_time:.0f}ms")
            print(f"{'RTF':<25} {pho_result['rtf']:.2f}x{'':<16} {zip_rtf:.2f}x")
            print(f"{'Speed vs Realtime':<25} {1/pho_result['rtf']:.1f}x{'':<16} {1/zip_rtf:.1f}x")
            
            print()
            if pho_result['total_time_ms'] < zip_time:
                print("🏆 PhoWhisper is FASTER")
            else:
                print("🏆 Zipformer is FASTER")
            
            print()
            print("💡 Note: PhoWhisper typically has better accuracy (WER ~4.67%)")
            print("         while Zipformer is faster. Compare transcription quality!")
            
        else:
            print("⚠️  Zipformer model not found, skipping comparison")
            
    except ImportError:
        print()
        print("ℹ️  sherpa-onnx not installed, skipping Zipformer comparison")
        print("   Install with: pip install sherpa-onnx")
    
    print()
    print("=" * 70)


def record_audio(duration=10, output_file="test_recording.wav"):
    """Record audio from microphone"""
    try:
        import sounddevice as sd
    except ImportError:
        print("❌ sounddevice not installed. Install with:")
        print("   pip install sounddevice")
        sys.exit(1)
    
    print(f"🎤 Recording {duration} seconds from microphone...")
    print("   Speak Vietnamese clearly into your microphone!")
    print()
    
    sample_rate = 16000
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32'
    )
    
    # Show countdown
    for i in range(duration, 0, -1):
        print(f"\r   Recording... {i}s remaining", end='', flush=True)
        sd.sleep(1000)
    
    sd.wait()
    print("\r   ✅ Recording complete!          ")
    print()
    
    # Save to file
    sf.write(output_file, audio, sample_rate)
    print(f"💾 Saved recording to: {output_file}")
    print()
    
    return output_file


def main():
    """Main test function"""
    print()
    print("=" * 70)
    print("🇻🇳 PhoWhisper Vietnamese ASR Test")
    print("=" * 70)
    print()
    
    # Parse arguments
    import argparse
    parser = argparse.ArgumentParser(description='Test PhoWhisper Vietnamese ASR')
    parser.add_argument('audio_file', nargs='?', help='Audio file to transcribe (optional, will record if not provided)')
    parser.add_argument('--model', default='large', choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Model size (default: large). Use medium/small for GPU with 6GB VRAM')
    parser.add_argument('--cpu', action='store_true', help='Force CPU mode (slower but no memory issues)')
    args = parser.parse_args()
    
    # Map model size to HuggingFace model name
    model_map = {
        'tiny': 'vinai/PhoWhisper-tiny',
        'base': 'vinai/PhoWhisper-base', 
        'small': 'vinai/PhoWhisper-small',
        'medium': 'vinai/PhoWhisper-medium',
        'large': 'vinai/PhoWhisper-large',
    }
    model_name = model_map[args.model]
    
    print(f"📊 Model: {model_name}")
    if args.cpu:
        print(f"🖥️  Mode: CPU (forced)")
    print()
    
    # Check for audio file argument
    if args.audio_file:
        audio_file = args.audio_file
        if not Path(audio_file).exists():
            print(f"❌ Audio file not found: {audio_file}")
            sys.exit(1)
    else:
        # Record from microphone
        print("ℹ️  No audio file provided. Recording from microphone...")
        print()
        audio_file = record_audio(duration=10)
    
    # Run comparison
    compare_models(audio_file, model_name=model_name, force_cpu=args.cpu)
    
    print()
    print("✅ Test complete!")
    print()


if __name__ == "__main__":
    main()
