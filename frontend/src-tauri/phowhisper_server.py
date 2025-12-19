#!/usr/bin/env python3
"""
PhoWhisper Server for Vietnamese ASR
=====================================

Persistent subprocess server for PhoWhisper model transcription.
Loads model once at startup, processes audio chunks via stdin/stdout JSON protocol.

Usage:
    python phowhisper_server.py <model_name>
    
Model names:
    - phowhisper-tiny
    - phowhisper-base
    - phowhisper-small
    - phowhisper-medium (recommended for 6GB GPU)
    - phowhisper-large (needs 8GB+ GPU)
"""

import sys
import json
import time
import torch
import logging
from pathlib import Path

# Setup logging to stderr (stdout is for JSON protocol)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    stream=sys.stderr
)

try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import soundfile as sf
    import numpy as np
except ImportError as e:
    logging.error(f"Missing dependency: {e}")
    logging.error("Install with: pip install transformers torch soundfile")
    sys.exit(1)


class PhoWhisperServer:
    """PhoWhisper transcription server with persistent model loading"""
    
    def __init__(self, model_name="vinai/PhoWhisper-medium"):
        """
        Initialize server with specified model
        
        Args:
            model_name: HuggingFace model name (e.g., "vinai/PhoWhisper-medium")
        """
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.device = None
        
        # Initialize model at startup
        self._load_model()
    
    def _load_model(self):
        """Load PhoWhisper model (called once at startup)"""
        start_time = time.time()
        
        logging.info(json.dumps({
            "status": "initializing",
            "model_name": self.model_name
        }))
        
        try:
            # Load processor and model
            self.processor = WhisperProcessor.from_pretrained(self.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(self.model_name)
            
            # Determine device (GPU if available, else CPU)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Try to move to GPU, fallback to CPU if OOM
            if self.device == "cuda":
                try:
                    self.model = self.model.to(self.device)
                    logging.info(json.dumps({"status": "gpu_loaded"}))
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logging.warning(json.dumps({
                            "warning": "GPU out of memory, falling back to CPU"
                        }))
                        torch.cuda.empty_cache()
                        self.device = "cpu"
                        self.model = self.model.to(self.device)
                    else:
                        raise e
            else:
                self.model = self.model.to(self.device)
            
            load_time = (time.time() - start_time) * 1000
            
            logging.info(json.dumps({
                "event": "model_loaded",
                "time_ms": round(load_time, 1),
                "device": self.device
            }))
            
        except Exception as e:
            logging.error(json.dumps({
                "error": "model_load_failed",
                "message": str(e)
            }))
            sys.exit(1)
    
    def transcribe(self, audio_path):
        """
        Transcribe audio file
        
        Args:
            audio_path: Path to WAV file
            
        Returns:
            Dict with transcription result
        """
        try:
            # Load audio
            audio_start = time.time()
            audio, sample_rate = sf.read(audio_path)
            
            # Convert stereo to mono if needed
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                try:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
                except ImportError:
                    logging.warning(json.dumps({
                        "warning": "librosa not installed, cannot resample. Install with: pip install librosa"
                    }))
                    return {
                        "error": "resampling_required",
                        "message": "Audio must be 16kHz. Install librosa for automatic resampling."
                    }
            
            audio_duration = len(audio) / 16000
            audio_load_time = (time.time() - audio_start) * 1000
            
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
                    language="vi",
                    task="transcribe"
                )
                
                predicted_ids = self.model.generate(
                    inputs,
                    forced_decoder_ids=forced_decoder_ids,
                    max_length=448,
                )
            
            inference_time = (time.time() - inference_start) * 1000
            
            # Decode transcription
            decode_start = time.time()
            transcription = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            decode_time = (time.time() - decode_start) * 1000
            
            total_time = audio_load_time + prep_time + inference_time + decode_time
            rtf = total_time / (audio_duration * 1000)
            
            # Clear GPU cache to prevent memory buildup
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            return {
                "text": transcription,
                "audio_duration_ms": round(audio_duration * 1000, 1),
                "audio_load_ms": round(audio_load_time, 1),
                "prep_ms": round(prep_time, 1),
                "inference_ms": round(inference_time, 1),
                "decode_ms": round(decode_time, 1),
                "total_ms": round(total_time, 1),
                "rtf": round(rtf, 2),
                "device": self.device
            }
            
        except FileNotFoundError:
            return {
                "error": "file_not_found",
                "message": f"Audio file not found: {audio_path}"
            }
        except Exception as e:
            logging.error(json.dumps({
                "error": "transcription_failed",
                "message": str(e)
            }))
            return {
                "error": "transcription_failed",
                "message": str(e)
            }
    
    def run(self):
        """Main server loop - reads JSON requests from stdin, writes responses to stdout"""
        logging.info(json.dumps({
            "status": "ready",
            "model": self.model_name,
            "device": self.device
        }))
        
        # Signal readiness
        print(json.dumps({"status": "ready", "device": self.device}), flush=True)
        
        # Main processing loop
        logging.info(json.dumps({"status": "listening"}))
        
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            
            try:
                request = json.loads(line)
                audio_path = request.get("audio_path")
                
                if not audio_path:
                    response = {
                        "error": "missing_audio_path",
                        "message": "Request must contain 'audio_path' field"
                    }
                else:
                    logging.info(json.dumps({
                        "event": "processing_request",
                        "audio_path": audio_path
                    }))
                    
                    response = self.transcribe(audio_path)
                    
                    if "error" not in response:
                        logging.info(json.dumps({
                            "event": "transcription_complete",
                            "text_length": len(response["text"]),
                            "total_ms": response["total_ms"],
                            "rtf": response["rtf"]
                        }))
                
                # Send response
                print(json.dumps(response), flush=True)
                
            except json.JSONDecodeError as e:
                logging.error(json.dumps({
                    "error": "invalid_json",
                    "message": str(e)
                }))
                print(json.dumps({
                    "error": "invalid_json",
                    "message": str(e)
                }), flush=True)
            except Exception as e:
                logging.error(json.dumps({
                    "error": "server_error",
                    "message": str(e)
                }))
                print(json.dumps({
                    "error": "server_error",
                    "message": str(e)
                }), flush=True)


def main():
    """Entry point"""
    # Get model name from command line or use default
    if len(sys.argv) > 1:
        model_arg = sys.argv[1]
        
        # Map short names to full HuggingFace names
        model_map = {
            "tiny": "vinai/PhoWhisper-tiny",
            "base": "vinai/PhoWhisper-base",
            "small": "vinai/PhoWhisper-small",
            "medium": "vinai/PhoWhisper-medium",
            "large": "vinai/PhoWhisper-large",
            "phowhisper-tiny": "vinai/PhoWhisper-tiny",
            "phowhisper-base": "vinai/PhoWhisper-base",
            "phowhisper-small": "vinai/PhoWhisper-small",
            "phowhisper-medium": "vinai/PhoWhisper-medium",
            "phowhisper-large": "vinai/PhoWhisper-large",
        }
        
        model_name = model_map.get(model_arg.lower(), model_arg)
    else:
        model_name = "vinai/PhoWhisper-medium"  # Default
    
    # Create and run server
    server = PhoWhisperServer(model_name)
    server.run()


if __name__ == "__main__":
    main()
