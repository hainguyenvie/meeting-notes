"""Verify PhoWhisper installation"""
import sys

try:
    import torch
    import transformers
    import soundfile
    import librosa
    
    print()
    print("=" * 60)
    print("Installation Verification")
    print("=" * 60)
    print()
    
    # PyTorch info
    print(f"✅ PyTorch version: {torch.__version__}")
    print(f"✅ Transformers version: {transformers.__version__}")
    print()
    
    # CUDA check
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        print()
        print("🎉 GPU acceleration is ready!")
    else:
        print()
        print("⚠️  Warning: CUDA not available (will use CPU)")
        print("   PhoWhisper will be slower without GPU")
    
    print()
    print("=" * 60)
    print("✅ All dependencies installed successfully!")
    print("=" * 60)
    print()
    
except ImportError as e:
    print()
    print("=" * 60)
    print("❌ Installation Failed")
    print("=" * 60)
    print()
    print(f"Missing dependency: {e}")
    print()
    print("Please run the installation script again:")
    print("  .\\install_phowhisper_deps_stt.bat")
    print()
    sys.exit(1)
