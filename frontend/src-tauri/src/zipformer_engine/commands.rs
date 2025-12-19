// zipformer_engine/commands.rs
//
// Tauri commands for Zipformer model management

use super::{get_zipformer_model_dir, is_model_downloaded, ModelType};
use log::{info, warn};
use serde::{Deserialize, Serialize};
use std::process::Command;
use tauri::{AppHandle, Runtime};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZipformerModelInfo {
    pub name: String,
    pub model_type: String,
    pub is_downloaded: bool,
    pub size_mb: u32,
    pub description: String,
}

/// Get Zipformer model information
#[tauri::command]
pub async fn zipformer_get_model_info<R: Runtime>(
    app: AppHandle<R>,
) -> Result<Vec<ZipformerModelInfo>, String> {
    let model_dir = get_zipformer_model_dir(&app)?;
    let is_downloaded = is_model_downloaded(&model_dir);
    
    Ok(vec![
        ZipformerModelInfo {
            name: "sherpa-onnx-zipformer-vi-2025-04-20".to_string(),
            model_type: "Float32".to_string(),
            is_downloaded,  // Check new model files
            size_mb: 258,
            description: "Best accuracy (70k hours training), 258MB - RECOMMENDED".to_string(),
        },
        ZipformerModelInfo {
            name: "zipformer-30m-int8".to_string(),
            model_type: "INT8".to_string(),
            is_downloaded: false,  // Legacy model
            size_mb: 30,
            description: "Legacy model (6k hours), 30MB".to_string(),
        },
    ])
}

/// Download Zipformer model from HuggingFace
#[tauri::command]
pub async fn zipformer_download_model<R: Runtime>(
    app: AppHandle<R>,
    model_type: String,
) -> Result<String, String> {
    info!("Downloading Zipformer model: {}", model_type);
    
    // Only INT8 supported for now
    if model_type != "INT8" {
        return Err("Only INT8 model is supported currently".to_string());
    }
    
    let model_dir = get_zipformer_model_dir(&app)?;
    
    // Check if already downloaded
    if is_model_downloaded(&model_dir) {
        return Ok("Model already downloaded".to_string());
    }
    
    info!("Model directory: {:?}", model_dir);
    
    // Use Python to download from HuggingFace
    // This is simpler than implementing HF API in Rust
    let download_script = format!(
        r#"
import sys
try:
    from huggingface_hub import hf_hub_download
    
    repo_id = "hynt/Zipformer-30M-RNNT-6000h"
    local_dir = r"{}"
    
    files = [
        "encoder-epoch-20-avg-10.int8.onnx",
        "decoder-epoch-20-avg-10.int8.onnx",
        "joiner-epoch-20-avg-10.int8.onnx",
        "bpe.model",
    ]
    
    for filename in files:
        print(f"Downloading {{filename}}...")
        hf_hub_download(repo_id, filename, local_dir=local_dir)
    
    print("Download complete!")
except ImportError:
    print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
    sys.exit(1)
except Exception as e:
    print(f"ERROR: {{e}}")
    sys.exit(1)
"#,
        model_dir.display()
    );
    
    // Execute Python download script
    info!("Executing download script...");
    let output = Command::new("python")
        .arg("-c")
        .arg(&download_script)
        .output()
        .map_err(|e| {
            format!(
                "Failed to execute Python download script: {}. Is Python3 installed?",
                e
            )
        })?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        warn!("Download failed: {}", stderr);
        return Err(format!("Download failed: {}", stderr));
    }
    
    let stdout = String::from_utf8_lossy(&output.stdout);
    info!("Download output: {}", stdout);
    
    // Verify download succeeded
    if is_model_downloaded(&model_dir) {
        Ok(format!("Model downloaded successfully to {:?}", model_dir))
    } else {
        Err("Download completed but model files not found".to_string())
    }
}

/// Check if Python dependencies are installed
#[tauri::command]
pub async fn zipformer_check_dependencies() -> Result<DependencyStatus, String> {
    let mut status = DependencyStatus {
        python_installed: false,
        sherpa_onnx_installed: false,
        huggingface_hub_installed: false,
    };
    
    // Check Python3
    if let Ok(output) = Command::new("python").arg("--version").output() {
        status.python_installed = output.status.success();
    }
    
    // Check sherpa-onnx
    let check_sherpa = r#"
import sys
try:
    import sherpa_onnx
    print("OK")
except ImportError:
    sys.exit(1)
"#;
    
    if let Ok(output) = Command::new("python").arg("-c").arg(check_sherpa).output() {
        status.sherpa_onnx_installed = output.status.success();
    }
    
    // Check huggingface_hub
    let check_hf = r#"
import sys
try:
    import huggingface_hub
    print("OK")
except ImportError:
    sys.exit(1)
"#;
    
    if let Ok(output) = Command::new("python").arg("-c").arg(check_hf).output() {
        status.huggingface_hub_installed = output.status.success();
    }
    
    Ok(status)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencyStatus {
    pub python_installed: bool,
    pub sherpa_onnx_installed: bool,
    pub huggingface_hub_installed: bool,
}
