// audio/transcription/engine.rs
//
// TranscriptionEngine enum and model initialization/validation logic.

use super::provider::TranscriptionProvider;
use log::{info, warn};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager, Runtime};

// ============================================================================
// GLOBAL PROVIDER CACHE
// ============================================================================

// Global cache for Zipformer provider to prevent duplicate subprocess creation
// This ensures validation and worker reuse the same pre-loaded instance
pub static ZIPFORMER_PROVIDER: Mutex<Option<Arc<crate::audio::transcription::ZipformerProvider>>> = Mutex::new(None);

// Global cache for PhoWhisper provider
pub static PHOWHISPER_PROVIDER: Mutex<Option<Arc<crate::audio::transcription::PhoWhisperProvider>>> = Mutex::new(None);

// ============================================================================
// TRANSCRIPTION ENGINE ENUM
// ============================================================================

// Transcription engine abstraction to support multiple providers
pub enum TranscriptionEngine {
    Whisper(Arc<crate::whisper_engine::WhisperEngine>),  // Direct access (backward compat)
    Parakeet(Arc<crate::parakeet_engine::ParakeetEngine>), // Direct access (backward compat)
    Zipformer(Arc<crate::audio::transcription::ZipformerProvider>), // NEW: Zipformer Vietnamese ASR
    PhoWhisper(Arc<crate::audio::transcription::PhoWhisperProvider>), // NEW: PhoWhisper Vietnamese ASR
    Provider(Arc<dyn TranscriptionProvider>),  // Trait-based (preferred for new code)
}

impl TranscriptionEngine {
    /// Check if the engine has a model loaded
    pub async fn is_model_loaded(&self) -> bool {
        match self {
            Self::Whisper(engine) => engine.is_model_loaded().await,
            Self::Parakeet(engine) => engine.is_model_loaded().await,
            Self::Zipformer(provider) => provider.is_model_loaded().await,
            Self::PhoWhisper(provider) => provider.is_model_loaded().await,
            Self::Provider(provider) => provider.is_model_loaded().await,
        }
    }

    /// Get the current model name
    pub async fn get_current_model(&self) -> Option<String> {
        match self {
            Self::Whisper(engine) => engine.get_current_model().await,
            Self::Parakeet(engine) => engine.get_current_model().await,
            Self::Zipformer(provider) => provider.get_current_model().await,
            Self::PhoWhisper(provider) => provider.get_current_model().await,
            Self::Provider(provider) => provider.get_current_model().await,
        }
    }

    /// Get the provider name for logging
    pub fn provider_name(&self) -> &str {
        match self {
            Self::Whisper(_) => "Whisper (direct)",
            Self::Parakeet(_) => "Parakeet (direct)",
            Self::Zipformer(_) => "Zipformer",
            Self::PhoWhisper(_) => "PhoWhisper",
            Self::Provider(provider) => provider.provider_name(),
        }
    }
}

// ============================================================================
// MODEL VALIDATION AND INITIALIZATION
// ============================================================================

/// Validate that transcription models (Whisper or Parakeet) are ready before starting recording
pub async fn validate_transcription_model_ready<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    // Check transcript configuration to determine which engine to validate
    let config = match crate::api::api::api_get_transcript_config(
        app.clone(),
        app.clone().state(),
        None,
    )
    .await
    {
        Ok(Some(config)) => {
            info!(
                "📝 Found transcript config - provider: {}, model: {}",
                config.provider, config.model
            );
            config
        }
        Ok(None) => {
            info!("📝 No transcript config found, defaulting to localWhisper");
            crate::api::api::TranscriptConfig {
                provider: "localWhisper".to_string(),
                model: "large-v3".to_string(),
                api_key: None,
            }
        }
        Err(e) => {
            warn!("⚠️ Failed to get transcript config: {}, defaulting to localWhisper", e);
            crate::api::api::TranscriptConfig {
                provider: "localWhisper".to_string(),
                model: "large-v3".to_string(),
                api_key: None,
            }
        }
    };

    // Validate based on provider
    match config.provider.as_str() {
        "localWhisper" => {
            info!("🔍 Validating Whisper model...");
            // Ensure whisper engine is initialized first
            if let Err(init_error) = crate::whisper_engine::commands::whisper_init().await {
                warn!("❌ Failed to initialize Whisper engine: {}", init_error);
                return Err(format!(
                    "Failed to initialize speech recognition: {}",
                    init_error
                ));
            }

            // Call the whisper validation command with config support
            match crate::whisper_engine::commands::whisper_validate_model_ready_with_config(app).await {
                Ok(model_name) => {
                    info!("✅ Whisper model validation successful: {} is ready", model_name);
                    Ok(())
                }
                Err(e) => {
                    warn!("❌ Whisper model validation failed: {}", e);
                    Err(e)
                }
            }
        }
        "parakeet" => {
            info!("🔍 Validating Parakeet model...");
            // Ensure parakeet engine is initialized first
            if let Err(init_error) = crate::parakeet_engine::commands::parakeet_init().await {
                warn!("❌ Failed to initialize Parakeet engine: {}", init_error);
                return Err(format!(
                    "Failed to initialize Parakeet speech recognition: {}",
                    init_error
                ));
            }

            // Use the validation command that includes auto-discovery and loading
            // This matches the Whisper behavior for consistency
            match crate::parakeet_engine::commands::parakeet_validate_model_ready_with_config(app).await {
                Ok(model_name) => {
                    info!("✅ Parakeet model validation successful: {} is ready", model_name);
                    Ok(())
                }
                Err(e) => {
                    warn!("❌ Parakeet model validation failed: {}", e);
                    Err(e)
                }
            }
        }
        "zipformer" => {
            info!("🔍 Validating Zipformer model...");
            
            // Check Python dependencies first
            let deps = crate::zipformer_engine::commands::zipformer_check_dependencies().await?;
            
            if !deps.python_installed {
                return Err("Python 3.10+ is required for Zipformer. Please install Python.".to_string());
            }
            
            if !deps.sherpa_onnx_installed {
                return Err("sherpa-onnx is not installed. Run: pip install sherpa-onnx".to_string());
            }
            
            // Check if model is downloaded
            let model_dir = crate::zipformer_engine::get_zipformer_model_dir(app)?;
            let is_downloaded = crate::zipformer_engine::is_model_downloaded(&model_dir);
            
            if !is_downloaded {
                return Err("Zipformer model not downloaded. Please download the model from Settings → Transcript Settings.".to_string());
            }
            
            info!("✅ Zipformer dependencies and model files validated");
            
            // 🔥 PRE-LOAD MODEL: Start Python subprocess and load model NOW
            // This takes ~6-8 seconds but ensures first transcript is fast!
            info!("🚀 Pre-loading Zipformer model (this will take 6-8 seconds, please wait)...");
            
            match get_or_init_transcription_engine(app).await {
                Ok(engine) => {
                    // Verify it's actually a Zipformer engine
                    match engine {
                        TranscriptionEngine::Zipformer(_) => {
                            info!("✅ Zipformer model pre-loaded successfully! First transcript will be fast.");
                            Ok(())
                        }
                        _ => {
                            warn!("⚠️ Expected Zipformer engine but got different type during pre-load");
                            // Still allow recording - engine will init properly later
                            Ok(())
                        }
                    }
                }
                Err(e) => {
                    warn!("⚠️ Failed to pre-load Zipformer model: {}", e);
                    warn!("   Falling back to lazy loading (first transcript may be slower)");
                    // Don't block recording - model will load on first transcription
                    Ok(())
                }
            }
        }
        "phowhisper" => {
            info!("🔍 Validating PhoWhisper model...");
            
            // Check Python dependencies first
            let deps = crate::phowhisper_engine::check_dependencies().await?;
            
            if !deps.python_installed {
                return Err("Python 3.10+ is required for PhoWhisper. Please install Python.".to_string());
            }
            
            if !deps.transformers_installed || !deps.torch_installed {
                return Err("transformers and torch are not installed. Run in phowhisper env: pip install transformers torch soundfile".to_string());
            }
            
            if deps.cuda_available {
                info!("✅ CUDA is available - PhoWhisper will use GPU acceleration");
            } else {
                warn!("⚠️ CUDA not available - PhoWhisper will use CPU (slower)");
            }
            
            info!("✅ PhoWhisper dependencies validated");
            
            // 🔥 PRE-LOAD MODEL: Start Python subprocess and load model NOW
            // This takes ~30-60 seconds but ensures first transcript is fast!
            info!("🚀 Pre-loading PhoWhisper model (this will take 30-60 seconds, please wait)...");
            
            match get_or_init_transcription_engine(app).await {
                Ok(engine) => {
                    // Verify it's actually a PhoWhisper engine
                    match engine {
                        TranscriptionEngine::PhoWhisper(_) => {
                            info!("✅ PhoWhisper model pre-loaded successfully! First transcript will be fast.");
                            Ok(())
                        }
                        _ => {
                            warn!("⚠️ Expected PhoWhisper engine but got different type during pre-load");
                            // Still allow recording - engine will init properly later
                            Ok(())
                        }
                    }
                }
                Err(e) => {
                    warn!("⚠️ Failed to pre-load PhoWhisper model: {}", e);
                    warn!("   Falling back to lazy loading (first transcript may be slower)");
                    // Don't block recording - model will load on first transcription
                    Ok(())
                }
            }
        }
        other => {
            warn!("❌ Unsupported transcription provider for local recording: {}", other);
            Err(format!(
                "Provider '{}' is not supported for local transcription. Please select 'localWhisper', 'parakeet', 'zipformer', or 'phowhisper'.",
                other
            ))
        }
    }
}

/// Get or initialize the appropriate transcription engine based on provider configuration
pub async fn get_or_init_transcription_engine<R: Runtime>(
    app: &AppHandle<R>,
) -> Result<TranscriptionEngine, String> {
    // Get provider configuration from API
    let config = match crate::api::api::api_get_transcript_config(
        app.clone(),
        app.clone().state(),
        None,
    )
    .await
    {
        Ok(Some(config)) => {
            info!(
                "📝 Transcript config - provider: {}, model: {}",
                config.provider, config.model
            );
            config
        }
        Ok(None) => {
            info!("📝 No transcript config found, defaulting to localWhisper");
            crate::api::api::TranscriptConfig {
                provider: "localWhisper".to_string(),
                model: "large-v3".to_string(),
                api_key: None,
            }
        }
        Err(e) => {
            warn!("⚠️ Failed to get transcript config: {}, defaulting to localWhisper", e);
            crate::api::api::TranscriptConfig {
                provider: "localWhisper".to_string(),
                model: "large-v3".to_string(),
                api_key: None,
            }
        }
    };

    // Initialize the appropriate engine based on provider
    match config.provider.as_str() {
        "zipformer" => {
            info!("🇻🇳 Initializing Zipformer Vietnamese ASR transcription engine");
            
            // Check if provider already exists in global cache
            let cached_provider_arc = {
                let cached_provider = ZIPFORMER_PROVIDER.lock().unwrap();
                cached_provider.as_ref().map(Arc::clone)
            }; // MutexGuard dropped here
            
            if let Some(provider) = cached_provider_arc {
                // Provider exists - check if model is loaded
                if provider.is_model_loaded().await {
                    info!("✅ Reusing cached Zipformer provider (model already loaded!)");
                    return Ok(TranscriptionEngine::Zipformer(provider));
                } else {
                    warn!("⚠️ Cached provider exists but model not loaded - will recreate");
                }
            }
            
            // No cached provider or model not loaded - create new one
            info!("🚀 Creating new Zipformer provider (cache miss)");
            
            // Get model directory and Python script path
            let model_dir = crate::zipformer_engine::get_zipformer_model_dir(&app)?;
            let python_script = crate::zipformer_engine::get_python_script_path(&app)?;
            
            // Create Zipformer provider
            let provider = super::ZipformerProvider::new(model_dir, python_script)
                .await
                .map_err(|e| format!("Failed to initialize Zipformer provider: {}", e))?;
            
            let provider_arc = Arc::new(provider);
            
            // Store in global cache for reuse
            {
                let mut cached_provider = ZIPFORMER_PROVIDER.lock().unwrap();
                *cached_provider = Some(Arc::clone(&provider_arc));
                info!("💾 Stored Zipformer provider in global cache");
            }
            
            info!("✅ Zipformer provider initialized successfully");
            Ok(TranscriptionEngine::Zipformer(provider_arc))
        }
        "phowhisper" => {
            info!("🇻🇳 Initializing PhoWhisper Vietnamese ASR transcription engine");
            
            // Check if provider already exists in global cache
            let cached_provider_arc = {
                let cached_provider = PHOWHISPER_PROVIDER.lock().unwrap();
                cached_provider.as_ref().map(Arc::clone)
            }; // MutexGuard dropped here
            
            if let Some(provider) = cached_provider_arc {
                // Provider exists - check if model is loaded
                if provider.is_model_loaded().await {
                    info!("✅ Reusing cached PhoWhisper provider (model already loaded!)");
                    return Ok(TranscriptionEngine::PhoWhisper(provider));
                } else {
                    warn!("⚠️ Cached provider exists but model not loaded - will recreate");
                }
            }
            
            // No cached provider or model not loaded - create new one
            info!("🚀 Creating new PhoWhisper provider (cache miss)");
            
            // Get Python script path
            let python_script = crate::phowhisper_engine::get_python_script_path(&app)?;
            
            // Get model name from config or use default
            let model_name = config.model.clone();
            let model_name = if model_name.is_empty() {
                "phowhisper-medium".to_string()
            } else {
                model_name
            };
            
            // Create PhoWhisper provider
            let provider = super::PhoWhisperProvider::new(python_script, model_name)
                .await
                .map_err(|e| format!("Failed to initialize PhoWhisper provider: {}", e))?;
            
            let provider_arc = Arc::new(provider);
            
            // Store in global cache for reuse
            {
                let mut cached_provider = PHOWHISPER_PROVIDER.lock().unwrap();
                *cached_provider = Some(Arc::clone(&provider_arc));
                info!("💾 Stored PhoWhisper provider in global cache");
            }
            
            info!("✅ PhoWhisper provider initialized successfully");
            Ok(TranscriptionEngine::PhoWhisper(provider_arc))
        }
        "parakeet" => {
            info!("🦜 Initializing Parakeet transcription engine");

            // Get Parakeet engine
            let engine = {
                let guard = crate::parakeet_engine::commands::PARAKEET_ENGINE
                    .lock()
                    .unwrap();
                guard.as_ref().cloned()
            };

            match engine {
                Some(engine) => {
                    // Check if model is loaded
                    if engine.is_model_loaded().await {
                        let model_name = engine.get_current_model().await
                            .unwrap_or_else(|| "unknown".to_string());
                        info!("✅ Parakeet model '{}' already loaded", model_name);
                        Ok(TranscriptionEngine::Parakeet(engine))
                    } else {
                        Err("Parakeet engine initialized but no model loaded. This should not happen after validation.".to_string())
                    }
                }
                None => {
                    Err("Parakeet engine not initialized. This should not happen after validation.".to_string())
                }
            }
        }
        "localWhisper" | _ => {
            info!("🎤 Initializing Whisper transcription engine");
            let whisper_engine = get_or_init_whisper(app).await?;
            Ok(TranscriptionEngine::Whisper(whisper_engine))
        }
    }
}

/// Get or initialize transcription engine using API configuration
/// Returns Whisper engine if provider is localWhisper, otherwise returns error for non-Whisper providers
pub async fn get_or_init_whisper<R: Runtime>(
    app: &AppHandle<R>,
) -> Result<Arc<crate::whisper_engine::WhisperEngine>, String> {
    // Check if engine already exists and has a model loaded
    let existing_engine = {
        let engine_guard = crate::whisper_engine::commands::WHISPER_ENGINE
            .lock()
            .unwrap();
        engine_guard.as_ref().cloned()
    };

    if let Some(engine) = existing_engine {
        // Check if a model is already loaded
        if engine.is_model_loaded().await {
            let current_model = engine
                .get_current_model()
                .await
                .unwrap_or_else(|| "unknown".to_string());

            // NEW: Check if loaded model matches saved config
            let configured_model = match crate::api::api::api_get_transcript_config(
                app.clone(),
                app.clone().state(),
                None,
            )
            .await
            {
                Ok(Some(config)) => {
                    info!(
                        "📝 Saved transcript config - provider: {}, model: {}",
                        config.provider, config.model
                    );
                    if config.provider == "localWhisper" && !config.model.is_empty() {
                        Some(config.model)
                    } else {
                        None
                    }
                }
                Ok(None) => {
                    info!("📝 No transcript config found in database");
                    None
                }
                Err(e) => {
                    warn!("⚠️ Failed to get transcript config: {}", e);
                    None
                }
            };

            // If loaded model matches config, reuse it
            if let Some(ref expected_model) = configured_model {
                if current_model == *expected_model {
                    info!(
                        "✅ Loaded model '{}' matches saved config, reusing",
                        current_model
                    );
                    return Ok(engine);
                } else {
                    info!(
                        "🔄 Loaded model '{}' doesn't match saved config '{}', reloading correct model...",
                        current_model, expected_model
                    );
                    // Unload the incorrect model
                    engine.unload_model().await;
                    info!("📉 Unloaded incorrect model '{}'", current_model);
                    // Continue to model loading logic below
                }
            } else {
                // No specific config saved, accept currently loaded model
                info!(
                    "✅ No specific model configured, using currently loaded model: '{}'",
                    current_model
                );
                return Ok(engine);
            }
        } else {
            info!("🔄 Whisper engine exists but no model loaded, will load model from config");
        }
    }

    // Initialize new engine if needed
    info!("Initializing Whisper engine");

    // First ensure the engine is initialized
    if let Err(e) = crate::whisper_engine::commands::whisper_init().await {
        return Err(format!("Failed to initialize Whisper engine: {}", e));
    }

    // Get the engine reference
    let engine = {
        let engine_guard = crate::whisper_engine::commands::WHISPER_ENGINE
            .lock()
            .unwrap();
        engine_guard
            .as_ref()
            .cloned()
            .ok_or("Failed to get initialized engine")?
    };

    // Get model configuration from API
    let model_to_load =
        match crate::api::api::api_get_transcript_config(app.clone(), app.clone().state(), None)
            .await
        {
            Ok(Some(config)) => {
                info!(
                    "Got transcript config from API - provider: {}, model: {}",
                    config.provider, config.model
                );
                if config.provider == "localWhisper" {
                    info!("Using model from API config: {}", config.model);
                    config.model
                } else {
                    // Non-Whisper provider (e.g., parakeet) - this function shouldn't be called
                    return Err(format!(
                        "Cannot initialize Whisper engine: Config uses '{}' provider. This is a bug in the transcription task initialization.",
                        config.provider
                    ));
                }
            }
            Ok(None) => {
                info!("No transcript config found in API, falling back to 'small'");
                "small".to_string()
            }
            Err(e) => {
                warn!(
                    "Failed to get transcript config from API: {}, falling back to 'small'",
                    e
                );
                "small".to_string()
            }
        };

    info!("Selected model to load: {}", model_to_load);

    // Discover available models to check if the desired model is downloaded
    let models = engine
        .discover_models()
        .await
        .map_err(|e| format!("Failed to discover models: {}", e))?;

    info!("Discovered {} models", models.len());
    for model in &models {
        info!(
            "Model: {} - Status: {:?} - Path: {}",
            model.name,
            model.status,
            model.path.display()
        );
    }

    // Check if the desired model is available
    let model_info = models.iter().find(|model| model.name == model_to_load);

    if model_info.is_none() {
        info!(
            "Model '{}' not found in discovered models. Available models: {:?}",
            model_to_load,
            models.iter().map(|m| &m.name).collect::<Vec<_>>()
        );
    }

    match model_info {
        Some(model) => {
            match model.status {
                crate::whisper_engine::ModelStatus::Available => {
                    info!("Loading model: {}", model_to_load);
                    engine
                        .load_model(&model_to_load)
                        .await
                        .map_err(|e| format!("Failed to load model '{}': {}", model_to_load, e))?;
                    info!("✅ Model '{}' loaded successfully", model_to_load);
                }
                crate::whisper_engine::ModelStatus::Missing => {
                    return Err(format!(
                        "Model '{}' is not downloaded. Please download it first from the settings.",
                        model_to_load
                    ));
                }
                crate::whisper_engine::ModelStatus::Downloading { progress } => {
                    return Err(format!("Model '{}' is currently downloading ({}%). Please wait for it to complete.", model_to_load, progress));
                }
                crate::whisper_engine::ModelStatus::Error(ref err) => {
                    return Err(format!("Model '{}' has an error: {}. Please check the model or try downloading it again.", model_to_load, err));
                }
                crate::whisper_engine::ModelStatus::Corrupted { .. } => {
                    return Err(format!("Model '{}' is corrupted. Please delete it and download again from the settings.", model_to_load));
                }
            }
        }
        None => {
            // Check if we have any available models and try to load the first one
            let available_models: Vec<_> = models
                .iter()
                .filter(|m| matches!(m.status, crate::whisper_engine::ModelStatus::Available))
                .collect();

            if let Some(fallback_model) = available_models.first() {
                warn!(
                    "Model '{}' not found, falling back to available model: '{}'",
                    model_to_load, fallback_model.name
                );
                engine.load_model(&fallback_model.name).await.map_err(|e| {
                    format!(
                        "Failed to load fallback model '{}': {}",
                        fallback_model.name, e
                    )
                })?;
                info!(
                    "✅ Fallback model '{}' loaded successfully",
                    fallback_model.name
                );
            } else {
                return Err(format!("Model '{}' is not supported and no other models are available. Please download a model from the settings.", model_to_load));
            }
        }
    }

    Ok(engine)
}
