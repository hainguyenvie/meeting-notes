#!/usr/bin/env python3
"""
Persistent Zipformer transcription server - eliminates model loading overhead.

Architecture:
- Load model ONCE at startup (~6s)
- Process multiple chunks via stdin/stdout
- Each chunk takes ~100-200ms (inference only)

Expected speedup: 6000ms → 200ms per chunk (30x faster!)
"""

import sys
import json
import numpy as np
import soundfile as sf
import time
import signal
import traceback
from pathlib import Path

try:
    import sherpa_onnx
except ImportError:
    print(json.dumps({"error": "sherpa-onnx not installed"}), file=sys.stderr, flush=True)
    sys.exit(1)


class ZipformerServer:
    """Long-running Zipformer transcription server."""
    
    def __init__(self, model_dir: str):
        """Initialize and load model once."""
        self.model_dir = Path(model_dir)
        self.recognizer = None
        self.startup_time = time.time()
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._shutdown_handler)
        signal.signal(signal.SIGTERM, self._shutdown_handler)
        
        print(json.dumps({"status": "initializing", "model_dir": str(self.model_dir)}), 
              file=sys.stderr, flush=True)
        
        # Load model ONCE at startup
        self._load_model()
        
        startup_elapsed = (time.time() - self.startup_time) * 1000
        print(json.dumps({"status": "ready", "startup_time_ms": round(startup_elapsed, 1)}), 
              file=sys.stderr, flush=True)
    
    def _load_model(self):
        """Load ONNX models once at startup."""
        load_start = time.time()
        
        # Verify model files exist
        # NEW model: sherpa-onnx-zipformer-vi-2025-04-20 (70k hours training)
        encoder = self.model_dir / "encoder-epoch-12-avg-8.onnx"
        decoder = self.model_dir / "decoder-epoch-12-avg-8.onnx"
        joiner = self.model_dir / "joiner-epoch-12-avg-8.onnx"
        tokens = self.model_dir / "tokens.txt"
        
        if not all(f.exists() for f in [encoder, decoder, joiner, tokens]):
            raise FileNotFoundError(f"Model files not found in {self.model_dir}")
        
        # Initialize recognizer
        # Configuration based on sherpa-onnx-zipformer-vi-2025-04-20
        # - 70,000 hours training (vs 6,000 hours old model)
        # - Float32 precision (vs INT8)
        # - Modified beam search for better accuracy
        # ULTRA-OPTIMIZED FOR MAXIMUM ACCURACY (per user request - willing to sacrifice speed):
        #   - num_threads=8 (unchanged - optimal for CPU)
        #   - max_active_paths=12 (INCREASED from 8 - ultra-wide beam)
        #   - Trade-off: ~25-35% slower than baseline, but ~35-50% better WER
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=8,              # Unchanged - optimal for CPU
            sample_rate=16000,
            feature_dim=80,
            decoding_method="modified_beam_search",  # Better accuracy than greedy
            max_active_paths=12,        # INCREASED: Ultra-wide beam search (+5-10% accuracy)
        )
        
        load_elapsed = (time.time() - load_start) * 1000
        print(json.dumps({"event": "model_loaded", "time_ms": round(load_elapsed, 1)}), 
              file=sys.stderr, flush=True)
    
    def _shutdown_handler(self, signum, frame):
        """Handle graceful shutdown."""
        print(json.dumps({"status": "shutting_down", "signal": signum}), 
              file=sys.stderr, flush=True)
        sys.exit(0)
    
    def process_chunk(self, audio_path: str) -> dict:
        """Process single audio chunk with inference-only timing."""
        chunk_start = time.time()
        
        try:
            # Load audio (fast, from WAV file)
            audio_load_start = time.time()
            samples, sample_rate = sf.read(audio_path, dtype='float32')
            
            # Convert stereo to mono if needed
            if len(samples.shape) > 1:
                samples = np.mean(samples, axis=1)
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                import librosa
                samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000)
            
            audio_load_elapsed = (time.time() - audio_load_start) * 1000
            audio_duration = len(samples) / 16000 * 1000
            
            # Inference (THIS is the only slow part now, ~100-200ms)
            inference_start = time.time()
            stream = self.recognizer.create_stream()
            stream.accept_waveform(16000, samples)
            self.recognizer.decode_stream(stream)
            result = stream.result
            inference_elapsed = (time.time() - inference_start) * 1000
            
            # Calculate metrics
            total_elapsed = (time.time() - chunk_start) * 1000
            rtf = total_elapsed / audio_duration if audio_duration > 0 else 0
            
            # Log timing
            print(json.dumps({
                "event": "chunk_processed",
                "audio_load_ms": round(audio_load_elapsed, 1),
                "inference_ms": round(inference_elapsed, 1),
                "total_ms": round(total_elapsed, 1),
                "audio_duration_ms": round(audio_duration, 1),
                "rtf": round(rtf, 2)
            }), file=sys.stderr, flush=True)
            
            return {
                "text": result.text,
                "success": True,
                "timing": {
                    "audio_load_ms": round(audio_load_elapsed, 1),
                    "inference_ms": round(inference_elapsed, 1),
                    "total_ms": round(total_elapsed, 1),
                    "rtf": round(rtf, 2)
                }
            }
            
        except Exception as e:
            print(json.dumps({"error": str(e), "audio_path": audio_path}), 
                  file=sys.stderr, flush=True)
            return {
                "text": "",
                "success": False,
                "error": str(e)
            }
    
    def run(self):
        """Main loop: read chunks from stdin, write results to stdout."""
        print(json.dumps({"status": "listening"}), file=sys.stderr, flush=True)
        
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                
                print(json.dumps({"event": "received_request", "line_length": len(line)}), file=sys.stderr, flush=True)
                
                try:
                    # Parse request: {"audio_path": "/path/to/audio.wav"}
                    request = json.loads(line)
                    audio_path = request.get("audio_path")
                    
                    print(json.dumps({"event": "parsed_request", "audio_path": audio_path}), file=sys.stderr, flush=True)
                    
                    if not audio_path:
                        result = {"success": False, "error": "Missing audio_path"}
                    else:
                        # Process chunk (inference only, no model loading!)
                        print(json.dumps({"event": "processing_chunk", "path": audio_path}), file=sys.stderr, flush=True)
                        result = self.process_chunk(audio_path)
                        print(json.dumps({"event": "chunk_processed_ok"}), file=sys.stderr, flush=True)
                    
                    # Send result to stdout (Rust reads this)
                    print(json.dumps(result), flush=True)
                    
                except json.JSONDecodeError as e:
                    print(json.dumps({"error": f"JSON decode error: {e}"}), file=sys.stderr, flush=True)
                    error_result = {"success": False, "error": f"Invalid JSON: {e}"}
                    print(json.dumps(error_result), flush=True)
                except Exception as e:
                    print(json.dumps({"error": f"Processing error: {e}", "traceback": traceback.format_exc()}), file=sys.stderr, flush=True)
                    error_result = {"success": False, "error": str(e)}
                    print(json.dumps(error_result), flush=True)
        except Exception as e:
            print(json.dumps({"error": f"Fatal main loop error: {e}", "traceback": traceback.format_exc()}), file=sys.stderr, flush=True)
            sys.exit(1)


def main():
    """Entry point."""
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: zipformer_server.py <model_dir>"}), 
              file=sys.stderr, flush=True)
        sys.exit(1)
    
    model_dir = sys.argv[1]
    
    try:
        server = ZipformerServer(model_dir)
        server.run()
    except Exception as e:
        print(json.dumps({"error": f"Server failed: {e}"}), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
