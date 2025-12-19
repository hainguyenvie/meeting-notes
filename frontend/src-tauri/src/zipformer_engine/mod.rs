// zipformer_engine/mod.rs
//
// Zipformer model management: download, discovery, path resolution

pub mod commands;

use std::path::PathBuf;
use tauri::{AppHandle, Manager, Runtime};

/// Zipformer model types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    /// INT8 quantized model (30MB, faster inference)
    INT8,
    /// Float32 model (100MB, better accuracy)
    Float32,
}

impl ModelType {
    pub fn file_prefix(&self) -> &'static str {
        match self {
            ModelType::INT8 => "int8",
            ModelType::Float32 => "float32",
        }
    }
    
    pub fn display_name(&self) -> &'static str {
        match self {
            ModelType::INT8 => "Zipformer 30M INT8",
            ModelType::Float32 => "Zipformer 30M Float32",
        }
    }
}

/// Get Zipformer model directory path
/// 
/// Returns: %APPDATA%/com.meetily.ai/models/zipformer/
pub fn get_zipformer_model_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    let app_data_dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Failed to get app data dir: {}", e))?;
    
    let model_dir = app_data_dir.join("models").join("zipformer");
    
    // Create directory if it doesn't exist
    if !model_dir.exists() {
        std::fs::create_dir_all(&model_dir)
            .map_err(|e| format!("Failed to create model directory: {}", e))?;
    }
    
    Ok(model_dir)
}

/// Get Python script path (bundled with app)
pub fn get_python_script_path<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    use log::info;
    
    // Try to find zipformer_server.py in several locations
    
    // 1a. Development: ./src-tauri/zipformer_server.py (when running from repository root)
    if let Ok(cwd) = std::env::current_dir() {
        info!("🔍 Checking current directory: {:?}", cwd);
        
        let script = cwd.join("src-tauri").join("zipformer_server.py");
        info!("  Trying: {:?}", script);
        if script.exists() {
            info!("✅ Found zipformer_server.py at: {:?}", script);
            return Ok(script);
        }
        
        // 1b. Development: ./zipformer_server.py (when running from src-tauri directory)
        let script = cwd.join("zipformer_server.py");
        info!("  Trying: {:?}", script);
        if script.exists() {
            info!("✅ Found zipformer_server.py at: {:?}", script);
            return Ok(script);
        }
        
        // 1c. Development: ../src-tauri/zipformer_server.py (when running from frontend directory)
        let script = cwd.parent()
            .map(|p| p.join("src-tauri").join("zipformer_server.py"));
        if let Some(ref path) = script {
            info!("  Trying: {:?}", path);
            if path.exists() {
                info!("✅ Found zipformer_server.py at: {:?}", path);
                return Ok(path.clone());
            }
        }
    }
    
    // 2. Production: bundled resource directory
    match app.path().resource_dir() {
        Ok(resource_dir) => {
            info!("🔍 Checking resource directory: {:?}", resource_dir);
            let prod_path = resource_dir.join("zipformer_server.py");
            info!("  Trying: {:?}", prod_path);
            if prod_path.exists() {
                info!("✅ Found zipformer_server.py at: {:?}", prod_path);
                return Ok(prod_path);
            }
        }
        Err(e) => {
            info!("⚠️ Failed to get resource dir: {}", e);
        }
    }
    
    // 3. Fallback: app data directory
    match app.path().app_data_dir() {
        Ok(app_data) => {
            info!("🔍 Checking app data directory: {:?}", app_data);
            let fallback_path = app_data.join("zipformer_server.py");
            info!("  Trying: {:?}", fallback_path);
            if fallback_path.exists() {
                info!("✅ Found zipformer_server.py at: {:?}", fallback_path);
                return Ok(fallback_path);
            }
        }
        Err(e) => {
            info!("⚠️ Failed to get app data dir: {}", e);
        }
    }
    
    Err("zipformer_server.py not found. Please ensure it's bundled with the app.".to_string())
}

/// Check if Zipformer model files are downloaded
pub fn is_model_downloaded(model_dir: &PathBuf) -> bool {
    // NEW model: sherpa-onnx-zipformer-vi-2025-04-20
    let required_files = vec![
        "encoder-epoch-12-avg-8.onnx",
        "decoder-epoch-12-avg-8.onnx",
        "joiner-epoch-12-avg-8.onnx",
        "tokens.txt",
    ];
    
    required_files.iter().all(|file| {
        model_dir.join(file).exists()
    })
}
