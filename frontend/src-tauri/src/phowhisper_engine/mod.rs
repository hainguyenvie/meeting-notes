// src/phowhisper_engine/mod.rs
//
// Helper functions for PhoWhisper Vietnamese ASR

use log::{info, warn};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tauri::{AppHandle, Manager, Runtime};
use tokio::process::Command;

/// Dependency check result
#[derive(Debug, Serialize, Deserialize)]
pub struct PhoWhisperDependencies {
    pub python_installed: bool,
    pub transformers_installed: bool,
    pub torch_installed: bool,
    pub cuda_available: bool,
}

/// Check PhoWhisper dependencies
pub async fn check_dependencies() -> Result<PhoWhisperDependencies, String> {
    info!("🔍 Checking PhoWhisper dependencies...");
    
    // Check if Python is available
    let python_check = Command::new("python")
        .args(&["--version"])
        .output()
        .await;
    
    let python_installed = python_check.is_ok();
    
    if !python_installed {
        return Ok(PhoWhisperDependencies {
            python_installed: false,
            transformers_installed: false,
            torch_installed: false,
            cuda_available: false,
        });
    }
    
    // Check if transformers and torch are installed
    let deps_check = Command::new("python")
        .args(&[
            "-c",
            "import transformers; import torch; print(f'{torch.cuda.is_available()}')"
        ])
        .output()
        .await;
    
    let (transformers_installed, torch_installed, cuda_available) = match deps_check {
        Ok(output) => {
            let success = output.status.success();
            let cuda = if success {
                let stdout = String::from_utf8_lossy(&output.stdout);
                stdout.trim() == "True"
            } else {
                false
            };
            (success, success, cuda)
        }
        Err(_) => (false, false, false),
    };
    
    info!("✅ Dependency check complete:");
    info!("   Python: {}", if python_installed { "✅" } else { "❌" });
    info!("   Transformers: {}", if transformers_installed { "✅" } else { "❌" });
    info!("   PyTorch: {}", if torch_installed { "✅" } else { "❌" });
    info!("   CUDA: {}", if cuda_available { "✅" } else { "❌ (will use CPU)" });
    
    Ok(PhoWhisperDependencies {
        python_installed,
        transformers_installed,
        torch_installed,
        cuda_available,
    })
}

/// Get path to phowhisper_server.py script
pub fn get_python_script_path<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    // Try multiple locations
    let locations = vec![
        // In Tauri resources (production)
        app.path()
            .resource_dir()
            .map_err(|e| format!("Failed to get resource dir: {}", e))?
            .join("phowhisper_server.py"),
        // In src-tauri directory (development)
        std::env::current_dir()
            .map_err(|e| format!("Failed to get current dir: {}", e))?
            .join("src-tauri")
            .join("phowhisper_server.py"),
        // In current directory (development)
        std::env::current_dir()
            .map_err(|e| format!("Failed to get current dir: {}", e))?
            .join("phowhisper_server.py"),
        // One level up (alternative dev setup)
        std::env::current_dir()
            .map_err(|e| format!("Failed to get current dir: {}", e))?
            .join("..")
            .join("phowhisper_server.py"),
    ];
    
    for path in &locations {
        if path.exists() {
            info!("✅ Found phowhisper_server.py at: {:?}", path);
            return Ok(path.clone());
        }
    }
    
    warn!("❌ phowhisper_server.py not found in any of these locations:");
    for path in &locations {
        warn!("   - {:?}", path);
    }
    
    Err(format!(
        "phowhisper_server.py not found. Searched in {} locations. \
         Please ensure the file exists in src-tauri/ or resources directory.",
        locations.len()
    ))
}

/// Tauri commands for PhoWhisper (can be exposed if needed)
#[tauri::command]
pub async fn phowhisper_check_dependencies() -> Result<PhoWhisperDependencies, String> {
    check_dependencies().await
}
