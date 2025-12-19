// audio/transcription/zipformer_provider.rs
//
// Zipformer Vietnamese ASR provider using sherpa-onnx via persistent Python subprocess

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use log::{debug, info, warn};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, RwLock};

/// Zipformer transcription provider using sherpa-onnx
/// 
/// Performance: ~200ms per chunk (after initial 6s model load)
/// Model: Zipformer-30M-RNNT-6000h (6000h Vietnamese training data)
/// Backend: Persistent Python process (eliminates repeated model loading)
pub struct ZipformerProvider {
    model_dir: PathBuf,
    python_script: PathBuf,
    sample_rate: u32, // 16000 Hz
    model_loaded: Arc<RwLock<bool>>,
    
    // Persistent subprocess
    process: Arc<Mutex<Option<PersistentProcess>>>,
}

/// Persistent Python process for Zipformer inference
struct PersistentProcess {
    child: Child,
    stdin: ChildStdin,
    stdout_reader: BufReader<ChildStdout>,
}

impl ZipformerProvider {
    /// Create new Zipformer provider
    /// 
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX model files (encoder, decoder, joiner, tokens.txt)
    /// * `python_script` - Path to zipformer_server.py
    pub async fn new(model_dir: PathBuf, python_script: PathBuf) -> Result<Self, String> {
        info!("🚀 Initializing Zipformer provider with model dir: {:?}", model_dir);
        
        // Verify model directory exists
        if !model_dir.exists() {
            return Err(format!(
                "Zipformer model directory not found: {:?}. Please download the model first.",
                model_dir
            ));
        }
        
        // Verify required model files exist (Float32 for maximum accuracy)
        // IMPORTANT: Must match Python server (zipformer_server.py) model files
        let required_files = vec![
            "encoder-epoch-12-avg-8.onnx",
            "decoder-epoch-12-avg-8.onnx",
            "joiner-epoch-12-avg-8.onnx",
            "tokens.txt",
        ];
        
        for file in &required_files {
            let file_path = model_dir.join(file);
            if !file_path.exists() {
                return Err(format!(
                    "Required model file not found: {:?}. Please download complete model.",
                    file
                ));
            }
        }
        
        // Verify Python server script exists  
        if !python_script.exists() {
            return Err(format!(
                "Python server script not found: {:?}",
                python_script
            ));
        }
        
        info!("✅ Zipformer model files verified");
        
        // Create provider instance
        let provider = Self {
            model_dir,
            python_script,
            sample_rate: 16000,
            model_loaded: Arc::new(RwLock::new(false)),
            process: Arc::new(Mutex::new(None)),
        };
        
        // Start persistent Python subprocess (this loads the model!)
        info!("🚀 Starting persistent Zipformer server subprocess...");
        let process = provider.start_process().await.map_err(|e| {
            format!("Failed to start Zipformer server: {}", e)
        })?;
        
        // Store process and mark model as loaded
        *provider.process.lock().await = Some(process);
        *provider.model_loaded.write().await = true;
        
        info!("✅ Zipformer server started successfully - model loaded!");
        
        Ok(provider)
    }
    
    /// Start persistent Python subprocess (model loads once, ~6s)
    async fn start_process(&self) -> Result<PersistentProcess, TranscriptionError> {
        info!("🚀 Starting persistent Zipformer server process...");
        
        // Use Python from stt conda environment (has sherpa-onnx installed)
        let python_path = r"C:\Users\OS\anaconda3\envs\stt\python.exe";
        
        info!("📝 Python path: {}", python_path);
        info!("📝 Script: {:?}", self.python_script);
        info!("📝 Model dir: {:?}", self.model_dir);
        
        // Use -u flag for unbuffered output (critical for stderr capture!)
        let mut child = Command::new(python_path)
            .arg("-u")  // Unbuffered output
            .arg(&self.python_script)
            .arg(&self.model_dir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to start Zipformer server: {}. Python at {}",
                    e, python_path
                ))
            })?;
        
        let stdin = child.stdin.take().ok_or_else(|| {
            TranscriptionError::EngineFailed("Failed to get stdin handle".to_string())
        })?;
        
        let stdout = child.stdout.take().ok_or_else(|| {
            TranscriptionError::EngineFailed("Failed to get stdout handle".to_string())
        })?;
        
        let stderr = child.stderr.take().ok_or_else(|| {
           TranscriptionError::EngineFailed("Failed to get stderr handle".to_string())
        })?;
        
        let stdout_reader = BufReader::new(stdout);
        
        let mut stderr_reader = BufReader::new(stderr);
        
        // Wait for "ready" status from server (~6s for model loading)
        info!("⏳ Waiting for server to load model (this takes ~6s)...");
        
        let mut ready = false;
        while !ready {
            let mut line = String::new();
            match stderr_reader.read_line(&mut line).await {
                Ok(0) => {
                    return Err(TranscriptionError::EngineFailed(
                        "Python server process ended before sending ready signal".to_string(),
                    ));
                }
                Ok(_) => {
                    info!("📊 Zipformer server: {}", line.trim());
                    
                    // Parse stderr line to check for ready signal
                    if let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) {
                        if msg.get("status").and_then(|s| s.as_str()) == Some("ready") {
                            ready = true;
                            info!("✅ Server reported ready - model loaded successfully");
                        } else if msg.get("error").is_some() {
                            return Err(TranscriptionError::EngineFailed(format!("Python server error: {}", line)));
                        }
                    }
                }
                Err(e) => {
                    return Err(TranscriptionError::EngineFailed(format!("Failed to read stderr: {}", e)));
                }
            }
        }
        
        // AFTER ready signal, spawn task to continue reading stderr
        tokio::spawn(async move {
            loop {
                let mut line = String::new();
                match stderr_reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if !line.trim().is_empty() {
                            info!("📊 Zipformer server: {}", line.trim());
                        }
                    }
                }
            }
        });
        
        Ok(PersistentProcess {
            child,
            stdin,
            stdout_reader,
        })
    }
    
    /// Transcribe audio via persistent subprocess (~200ms per chunk)
    async fn transcribe_subprocess(
        &self,
        audio_samples: Vec<f32>,
    ) -> Result<String, TranscriptionError> {
        // Get or create persistent process
        let mut process_guard = self.process.lock().await;
        
        if process_guard.is_none() {
            let new_process = self.start_process().await?;
            *process_guard = Some(new_process);
            
            // Mark model as loaded
            let mut loaded = self.model_loaded.write().await;
            *loaded = true;
            info!("✅ Zipformer server ready - model loaded once, future chunks ~200ms");
        }
        
        let process = process_guard.as_mut().unwrap();
        
        // Create temporary WAV file for audio data
        let temp_dir = std::env::temp_dir();
        let temp_wav = temp_dir.join(format!("zipformer_audio_{}.wav", uuid::Uuid::new_v4()));
        
        debug!("Writing {} samples to temp WAV: {:?}", audio_samples.len(), temp_wav);
        
        // Write audio to WAV file (16kHz mono)
        if let Err(e) = self.write_wav_file(&temp_wav, &audio_samples) {
            return Err(TranscriptionError::EngineFailed(format!(
                "Failed to write temp WAV file: {}",
                e
            )));
        }
        
        // Send request to server: {"audio_path": "/path/to/audio.wav"}
        let request = serde_json::json!({
            "audio_path": temp_wav.display().to_string()
        });
        
        let request_json = serde_json::to_string(&request).map_err(|e| {
            TranscriptionError::EngineFailed(format!("Failed to serialize request: {}", e))
        })?;
        
        // Write to stdin
        process.stdin
            .write_all(request_json.as_bytes())
            .await
            .map_err(|e| {
                TranscriptionError::EngineFailed(format!("Failed to write to server stdin: {}", e))
            })?;
        
        process.stdin.write_all(b"\n").await.map_err(|e| {
            TranscriptionError::EngineFailed(format!("Failed to write newline: {}", e))
        })?;
        
        process.stdin.flush().await.map_err(|e| {
            TranscriptionError::EngineFailed(format!("Failed to flush stdin: {}", e))
        })?;
        
        // Read response from stdout
        let mut response_line = String::new();
        process.stdout_reader.read_line(&mut response_line).await.map_err(|e| {
            TranscriptionError::EngineFailed(format!("Failed to read from server stdout: {}", e))
        })?;
        
        // Clean up temp file
        let _ = std::fs::remove_file(&temp_wav);
        
        debug!("Server response: {}", response_line.trim());
        
        // Parse JSON response
        if response_line.trim().is_empty() {
            return Err(TranscriptionError::EngineFailed(
                "Server returned empty response".to_string()
            ));
        }
        
        let result: serde_json::Value = serde_json::from_str(&response_line).map_err(|e| {
            warn!("Failed to parse server response. Raw: '{}'", response_line);
            TranscriptionError::EngineFailed(format!(
                "Failed to parse server response as JSON: {}",
                e
            ))
        })?;
        
        // Check for errors
        if let Some(error) = result.get("error") {
            return Err(TranscriptionError::EngineFailed(format!(
                "Server error: {}",
                error.as_str().unwrap_or("unknown")
            )));
        }
        
        // Extract text
        let text = result.get("text")
            .and_then(|t| t.as_str())
            .ok_or_else(|| {
                TranscriptionError::EngineFailed("Missing 'text' field in server response".to_string())
            })?
            .to_string();
        
        // Log timing if available
        if let Some(timing) = result.get("timing") {
            if let Some(total_ms) = timing.get("total_ms") {
                debug!("⏱️ Transcription took {}ms (inference only, no model loading!)", 
                       total_ms.as_f64().unwrap_or(0.0));
            }
        }
        
        Ok(text)
    }
    
    /// Write audio samples to WAV file (16kHz mono f32)
    fn write_wav_file(&self, path: &PathBuf, samples: &[f32]) -> Result<(), String> {
        use hound::{WavWriter, WavSpec};
        
        let spec = WavSpec {
            channels: 1,
            sample_rate: self.sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        
        let mut writer = WavWriter::create(path, spec)
            .map_err(|e| format!("Failed to create WAV writer: {}", e))?;
        
        for &sample in samples {
            writer
                .write_sample(sample)
                .map_err(|e| format!("Failed to write WAV sample: {}", e))?;
        }
        
        writer
            .finalize()
            .map_err(|e| format!("Failed to finalize WAV file: {}", e))?;
        
        Ok(())
    }
    
    /// Unload model (kill persistent process)
    pub async fn unload(&self) {
        let mut process_guard = self.process.lock().await;
        if let Some(mut process) = process_guard.take() {
            info!("🧹 Shutting down Zipformer server process...");
            let _ = process.child.kill().await;
            
            let mut loaded = self.model_loaded.write().await;
            *loaded = false;
        }
    }
}

#[async_trait]
impl TranscriptionProvider for ZipformerProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        _language: Option<String>,
    ) -> Result<TranscriptResult, TranscriptionError> {
        // Validate audio length
        if audio.len() < 8000 {
            // < 0.5s at 16kHz
            debug!("Audio too short ({} samples), skipping", audio.len());
            return Ok(TranscriptResult {
                text: String::new(),
                confidence: None,
                is_partial: false,
            });
        }

        info!(
            "Zipformer transcription complete for chunk: '{}'",
            audio.len()
        );

        // Transcribe via persistent subprocess
        let text = self.transcribe_subprocess(audio).await?;

        info!("Zipformer result: '{}'", text);

        Ok(TranscriptResult {
            text,
            confidence: None, // Zipformer doesn't provide confidence scores
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        *self.model_loaded.read().await
    }

    async fn get_current_model(&self) -> Option<String> {
        if *self.model_loaded.read().await {
            Some("zipformer-30m-int8".to_string())
        } else {
            None
        }
    }

    fn provider_name(&self) -> &'static str {
        "Zipformer"
    }
}

// Implement Drop to cleanup subprocess
impl Drop for ZipformerProvider {
    fn drop(&mut self) {
        // Best effort cleanup - spawn blocking task
        let process = self.process.clone();
        tokio::spawn(async move {
            let mut p = process.lock().await;
            if let Some(mut proc) = p.take() {
                let _ = proc.child.kill().await;
            }
        });
    }
}
