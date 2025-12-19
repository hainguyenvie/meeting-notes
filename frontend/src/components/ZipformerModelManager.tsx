import React, { useState, useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { motion } from 'framer-motion';
import { toast } from 'sonner';
import { Download, Check, AlertCircle, Loader2, X } from 'lucide-react';

interface ZipformerModelManagerProps {
    selectedModel?: string;
    onModelSelect?: (modelName: string) => void;
    className?: string;
    autoSave?: boolean;
}

interface ZipformerModelInfo {
    name: string;
    model_type: string;
    is_downloaded: boolean;
    size_mb: number;
    description: string;
}

interface DependencyStatus {
    python_installed: boolean;
    sherpa_onnx_installed: boolean;
    huggingface_hub_installed: boolean;
}

export function ZipformerModelManager({
    selectedModel,
    onModelSelect,
    className = '',
    autoSave = false
}: ZipformerModelManagerProps) {
    const [models, setModels] = useState<ZipformerModelInfo[]>([]);
    const [dependencies, setDependencies] = useState<DependencyStatus | null>(null);
    const [loading, setLoading] = useState(true);
    const [downloading, setDownloading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        loadModels();
        checkDependencies();
    }, []);

    const loadModels = async () => {
        try {
            setLoading(true);
            const modelList = await invoke<ZipformerModelInfo[]>('zipformer_get_model_info');
            setModels(modelList);

            // Auto-select first available model if none selected
            if (!selectedModel && modelList.length > 0) {
                const downloaded = modelList.find(m => m.is_downloaded);
                if (downloaded && onModelSelect) {
                    onModelSelect(downloaded.name);
                }
            }
        } catch (err) {
            console.error('Failed to load Zipformer models:', err);
            setError(err instanceof Error ? err.message : 'Failed to load models');
        } finally {
            setLoading(false);
        }
    };

    const checkDependencies = async () => {
        try {
            const status = await invoke<DependencyStatus>('zipformer_check_dependencies');
            setDependencies(status);
        } catch (err) {
            console.error('Failed to check dependencies:', err);
        }
    };

    const downloadModel = async (modelType: string) => {
        setDownloading(true);

        try {
            toast.info('🇻🇳 Downloading Zipformer model...', {
                description: 'This may take a few minutes (~30MB)',
                duration: 5000
            });

            await invoke('zipformer_download_model', { modelType });

            // Refresh models list
            await loadModels();

            toast.success('✅ Zipformer model ready!', {
                description: 'Model downloaded and ready to use',
                duration: 4000
            });

            // Auto-select after download
            const downloadedModel = models.find(m => m.model_type === modelType);
            if (downloadedModel && onModelSelect) {
                onModelSelect(downloadedModel.name);
                if (autoSave) {
                    await saveModelSelection(downloadedModel.name);
                }
            }
        } catch (err) {
            console.error('Download failed:', err);
            toast.error('❌ Download failed', {
                description: err instanceof Error ? err.message : 'Unknown error',
                duration: 6000,
                action: {
                    label: 'Retry',
                    onClick: () => downloadModel(modelType)
                }
            });
        } finally {
            setDownloading(false);
        }
    };

    const saveModelSelection = async (modelName: string) => {
        try {
            await invoke('api_save_transcript_config', {
                provider: 'zipformer',
                model: modelName,
                apiKey: null
            });
        } catch (error) {
            console.error('Failed to save model selection:', error);
        }
    };

    const selectModel = async (modelName: string) => {
        if (onModelSelect) {
            onModelSelect(modelName);
        }

        if (autoSave) {
            await saveModelSelection(modelName);
        }

        toast.success(`Switched to ${modelName}`, {
            duration: 3000
        });
    };

    if (loading) {
        return (
            <div className={`space-y-3 ${className}`}>
                <div className="animate-pulse space-y-3">
                    <div className="h-20 bg-gray-100 rounded-lg"></div>
                </div>
            </div>
        );
    }

    if (error) {
        return (
            <div className={`bg-red-50 border border-red-200 rounded-lg p-4 ${className}`}>
                <p className="text-sm text-red-800">Failed to load Zipformer models</p>
                <p className="text-xs text-red-600 mt-1">{error}</p>
            </div>
        );
    }

    return (
        <div className={`space-y-4 ${className}`}>
            {/* Dependency Status */}
            {dependencies && (!dependencies.python_installed || !dependencies.sherpa_onnx_installed) && (
                <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
                    <div className="flex items-start gap-2">
                        <AlertCircle className="w-5 h-5 text-yellow-600 flex-shrink-0 mt-0.5" />
                        <div className="flex-1">
                            <h4 className="font-medium text-yellow-900 text-sm mb-2">Setup Required</h4>
                            <div className="text-xs text-yellow-800 space-y-1">
                                {!dependencies.python_installed && (
                                    <div>❌ Python 3.10+ not found</div>
                                )}
                                {!dependencies.sherpa_onnx_installed && (
                                    <div>❌ sherpa-onnx not installed</div>
                                )}
                                {!dependencies.huggingface_hub_installed && (
                                    <div>⚠️ huggingface_hub not installed (optional for download)</div>
                                )}
                            </div>
                            <div className="mt-2 text-xs text-yellow-700 bg-yellow-100 rounded p-2 font-mono">
                                pip install sherpa-onnx huggingface_hub
                            </div>
                        </div>
                    </div>
                </div>
            )}

            {/* Model Cards */}
            {models.map(model => (
                <ModelCard
                    key={model.name}
                    model={model}
                    isSelected={selectedModel === model.name}
                    onSelect={() => {
                        if (model.is_downloaded) {
                            selectModel(model.name);
                        }
                    }}
                    onDownload={() => downloadModel(model.model_type)}
                    isDownloading={downloading}
                    dependenciesMet={dependencies?.python_installed && dependencies?.sherpa_onnx_installed}
                />
            ))}

            {/* Helper text */}
            {selectedModel && (
                <motion.div
                    initial={{ opacity: 0, y: -5 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="text-xs text-gray-500 text-center pt-2"
                >
                    Using {selectedModel} for Vietnamese transcription
                </motion.div>
            )}
        </div>
    );
}

// Model Card Component
interface ModelCardProps {
    model: ZipformerModelInfo;
    isSelected: boolean;
    onSelect: () => void;
    onDownload: () => void;
    isDownloading: boolean;
    dependenciesMet?: boolean;
}

function ModelCard({
    model,
    isSelected,
    onSelect,
    onDownload,
    isDownloading,
    dependenciesMet
}: ModelCardProps) {
    const [isHovered, setIsHovered] = useState(false);

    const isAvailable = model.is_downloaded;
    const icon = model.model_type === 'INT8' ? '⚡' : '🎯';

    return (
        <motion.div
            initial={{ opacity: 0, y: 5 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
            onMouseEnter={() => setIsHovered(true)}
            onMouseLeave={() => setIsHovered(false)}
            className={`
        relative rounded-lg border-2 transition-all cursor-pointer
        ${isSelected && isAvailable
                    ? 'border-blue-500 bg-blue-50'
                    : isAvailable
                        ? 'border-gray-200 hover:border-gray-300 bg-white'
                        : 'border-gray-200 bg-gray-50'
                }
        ${isAvailable ? '' : 'cursor-default'}
      `}
            onClick={() => {
                if (isAvailable) onSelect();
            }}
        >
            {/* Recommended Badge for INT8 */}
            {model.model_type === 'INT8' && (
                <div className="absolute -top-2 -right-2 bg-blue-600 text-white text-xs px-2 py-0.5 rounded-full font-medium">
                    Recommended
                </div>
            )}

            <div className="p-4">
                <div className="flex items-start justify-between mb-2">
                    <div className="flex-1">
                        {/* Model Name */}
                        <div className="flex items-center gap-2 mb-1">
                            <span className="text-2xl">{icon}</span>
                            <h3 className="font-semibold text-gray-900">{model.name}</h3>
                            {isSelected && isAvailable && (
                                <motion.span
                                    initial={{ scale: 0 }}
                                    animate={{ scale: 1 }}
                                    className="bg-blue-600 text-white px-2 py-0.5 rounded-full text-xs font-medium flex items-center gap-1"
                                >
                                    <Check className="w-3 h-3" />
                                </motion.span>
                            )}
                        </div>

                        {/* Description */}
                        <p className="text-sm text-gray-600 ml-9">{model.description}</p>
                        <p className="text-xs text-gray-500 ml-9 mt-1">Size: {model.size_mb}MB</p>
                    </div>

                    {/* Status/Action */}
                    <div className="ml-4 flex items-center gap-2">
                        {isAvailable && (
                            <div className="flex items-center gap-1.5 text-green-600">
                                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                                <span className="text-xs font-medium">Ready</span>
                            </div>
                        )}

                        {!isAvailable && !isDownloading && (
                            <button
                                onClick={(e) => {
                                    e.stopPropagation();
                                    onDownload();
                                }}
                                disabled={!dependenciesMet}
                                className={`
                  px-3 py-1.5 rounded-md text-sm font-medium transition-colors flex items-center gap-2
                  ${dependenciesMet
                                        ? 'bg-blue-600 text-white hover:bg-blue-700'
                                        : 'bg-gray-300 text-gray-500 cursor-not-allowed'
                                    }
                `}
                                title={dependenciesMet ? 'Download model' : 'Install Python dependencies first'}
                            >
                                <Download className="w-4 h-4" />
                                Download
                            </button>
                        )}

                        {isDownloading && (
                            <div className="flex items-center gap-2 text-blue-600">
                                <Loader2 className="w-4 h-4 animate-spin" />
                                <span className="text-sm font-medium">Downloading...</span>
                            </div>
                        )}
                    </div>
                </div>
            </div>
        </motion.div>
    );
}
