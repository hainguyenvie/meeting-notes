// src/audio/transcription/phowhisper_provider.rs
//
// PhoWhisper Vietnamese ASR provider using Python subprocess
// Similar architecture to zipformer_provider.rs

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use log::{debug, info, warn};
use serde::{Deserialize, Serialize};
use std::io::BufRead;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

/// PhoWhisper provider configuration
pub struct PhoWhisperProvider {
    /// Python subprocess handle
    process: Arc<Mutex<Child>>,
    
    /// Stdin for sending requests
    stdin: Arc<Mutex<ChildStdin>>,
    
    /// Stdout reader for receiving responses
    stdout: Arc<Mutex<TokioBufReader<ChildStdout>>>,
    
    /// Model name (e.g., "phowhisper-medium")
    model_name: String,
    
    /// Temporary directory for audio files
    temp_dir: TempDir,
    
    /// Track if model is loaded
    model_loaded: Arc<Mutex<bool>>,
}

/// Request to Python server
#[derive(Serialize)]
struct TranscriptionRequest {
    audio_path: String,
}

/// Response from Python server
#[derive(Deserialize, Debug)]
struct TranscriptionResponse {
    #[serde(default)]
    text: String,
    
    #[serde(default)]
    error: Option<String>,
    
    #[serde(default)]
    message: Option<String>,
    
    #[serde(default)]
    total_ms: Option<f64>,
    
    #[serde(default)]
    rtf: Option<f64>,
    
    #[serde(default)]
    device: Option<String>,
}

/// Server status message
#[derive(Deserialize, Debug)]
struct ServerStatus {
    status: String,
    
    #[serde(default)]
    device: Option<String>,
    
    #[serde(default)]
    model: Option<String>,
}

impl PhoWhisperProvider {
    /// Create a new PhoWhisper provider
    ///
    /// # Arguments
    /// * `python_script` - Path to phowhisper_server.py
    /// * `model_name` - Model name (e.g., "phowhisper-medium")
    ///
    /// # Returns
    /// Result with initialized provider
    pub async fn new(
        python_script: PathBuf,
        model_name: String,
    ) -> Result<Self, TranscriptionError> {
        info!("🚀 Initializing PhoWhisper provider with model: {}", model_name);
        
        // Validate Python script exists
        if !python_script.exists() {
            return Err(TranscriptionError::EngineFailed(format!(
                "Python script not found: {:?}",
                python_script
            )));
        }
        
        // Create temp directory for audio files
        let temp_dir = TempDir::new().map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to create temp directory: {}",
                e
            ))
        })?;
        
        info!("📁 Created temporary directory: {:?}", temp_dir.path());
        
        // Find Python executable
        // Try phowhisper environment first, then system python
        let python_exe = Self::find_python_executable()?;
        
        info!("🐍 Using Python: {:?}", python_exe);
        info!("📝 Script: {:?}", python_script);
        info!("🎯 Model: {}", model_name);
        
        // Start Python subprocess
        info!("🚀 Starting PhoWhisper Python subprocess...");
        
        let mut child = Command::new(&python_exe)
            .arg(python_script)
            .arg(&model_name)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to spawn Python process: {}",
                    e
                ))
            })?;
        
        let stdin = child.stdin.take().ok_or_else(|| {
            TranscriptionError::EngineFailed(
                "Failed to get stdin handle".to_string()
            )
        })?;
        
        let stdout = child.stdout.take().ok_or_else(|| {
            TranscriptionError::EngineFailed(
                "Failed to get stdout handle".to_string()
            )
        })?;
        
        let mut stdout_reader = TokioBufReader::new(stdout);
        
        // Wait for "ready" message from server
        info!("⏳ Waiting for server to load model (this takes ~30-60s)...");
        
        let mut line = String::new();
        let bytes_read = stdout_reader.read_line(&mut line).await.map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to read from Python subprocess: {}",
                e
            ))
        })?;
        
        if bytes_read == 0 {
            return Err(TranscriptionError::EngineFailed(
                "Python process exited unexpectedly".to_string()
            ));
        }
        
        // Parse ready message
        let status: ServerStatus = serde_json::from_str(&line).map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to parse server status: {} (line: {})",
                e, line
            ))
        })?;
        
        if status.status != "ready" {
            return Err(TranscriptionError::EngineFailed(format!(
                "Unexpected server status: {}",
                status.status
            )));
        }
        
        info!(
            "✅ PhoWhisper server ready! Device: {}, Model: {}",
            status.device.as_deref().unwrap_or("unknown"),
            status.model.as_deref().unwrap_or(&model_name)
        );
        
        Ok(Self {
            process: Arc::new(Mutex::new(child)),
            stdin: Arc::new(Mutex::new(stdin)),
            stdout: Arc::new(Mutex::new(stdout_reader)),
            model_name,
            temp_dir,
            model_loaded: Arc::new(Mutex::new(true)),
        })
    }
    
    /// Find Python executable (prefer phowhisper environment)
    fn find_python_executable() -> Result<PathBuf, TranscriptionError> {
        // Try phowhisper conda environment first
        let conda_paths = vec![
            PathBuf::from(r"C:\Users\OS\anaconda3\envs\phowhisper\python.exe"),
            PathBuf::from(r"C:\ProgramData\Anaconda3\envs\phowhisper\python.exe"),
            PathBuf::from(r"C:\Users\OS\anaconda3\envs\stt\python.exe"),
        ];
        
        for path in conda_paths {
            if path.exists() {
                info!("✅ Found phowhisper Python environment: {:?}", path);
                return Ok(path);
            }
        }
        
        // Fallback to system Python
        warn!("⚠️  phowhisper conda environment not found, using system Python");
        warn!("   This may fail if transformers/torch are not installed");
        
        Ok(PathBuf::from("python"))
    }
    
    /// Transcribe audio using Python subprocess
    async fn transcribe_internal(
        &self,
        audio: Vec<f32>,
    ) -> Result<TranscriptResult, TranscriptionError> {
        // Create temporary WAV file
        let temp_file = tempfile::Builder::new()
            .suffix(".wav")
            .tempfile_in(self.temp_dir.path())
            .map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to create temp file: {}",
                    e
                ))
            })?;
        
        let temp_path = temp_file.path().to_path_buf();
        
        // Write audio to WAV file
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        
        let mut writer = hound::WavWriter::create(&temp_path, spec).map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to create WAV writer: {}",
                e
            ))
        })?;
        
        for &sample in &audio {
            let amplitude = (sample * i16::MAX as f32) as i16;
            writer.write_sample(amplitude).map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to write WAV sample: {}",
                    e
                ))
            })?;
        }
        
        writer.finalize().map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to finalize WAV file: {}",
                e
            ))
        })?;
        
        debug!("💾 Saved audio to temp file: {:?}", temp_path);
        
        // Send request to Python server
        let request = TranscriptionRequest {
            audio_path: temp_path.to_string_lossy().to_string(),
        };
        
        let request_json = serde_json::to_string(&request).map_err(|e| {
            TranscriptionError::EngineFailed(format!(
                "Failed to serialize request: {}",
                e
            ))
        })?;
        
        // Write to stdin (async)
        {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(request_json.as_bytes()).await.map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to write to Python subprocess: {}",
                    e
                ))
            })?;
            stdin.write_all(b"\n").await.map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to write newline: {}",
                    e
                ))
            })?;
            stdin.flush().await.map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to flush stdin: {}",
                    e
                ))
            })?;
        }
        
        debug!("📤 Sent request to Python server");
        
        // Read response from stdout (async)
        let mut response_line = String::new();
        {
            let mut stdout = self.stdout.lock().await;
            stdout.read_line(&mut response_line).await.map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to read from Python subprocess: {}",
                    e
                ))
            })?;
        }
        
        debug!("📥 Received response: {}", response_line);
        
        // Parse response
        let response: TranscriptionResponse =
            serde_json::from_str(&response_line).map_err(|e| {
                TranscriptionError::EngineFailed(format!(
                    "Failed to parse response: {} (line: {})",
                    e, response_line
                ))
            })?;
        
        // Check for errors
        if let Some(error) = response.error {
            let message = response.message.unwrap_or_else(|| "Unknown error".to_string());
            return Err(TranscriptionError::EngineFailed(format!(
                "{}: {}",
                error, message
            )));
        }
        
        // Log metrics
        if let (Some(total_ms), Some(rtf)) = (response.total_ms, response.rtf) {
            debug!(
                "✅ Transcription complete: {}ms (RTF: {:.2}x) on {}",
                total_ms,
                rtf,
                response.device.as_deref().unwrap_or("unknown")
            );
        }
        
        Ok(TranscriptResult {
            text: response.text,
            confidence: None, // PhoWhisper doesn't provide confidence scores
            is_partial: false,
        })
    }
}

#[async_trait]
impl TranscriptionProvider for PhoWhisperProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        _language: Option<String>,
    ) -> Result<TranscriptResult, TranscriptionError> {
        self.transcribe_internal(audio).await
    }
    
    async fn is_model_loaded(&self) -> bool {
        *self.model_loaded.lock().await
    }
    
    async fn get_current_model(&self) -> Option<String> {
        Some(self.model_name.clone())
    }
    
    fn provider_name(&self) -> &'static str {
        "PhoWhisper"
    }
}

impl Drop for PhoWhisperProvider {
    fn drop(&mut self) {
        info!("🛑 Shutting down PhoWhisper provider");
    }
}
