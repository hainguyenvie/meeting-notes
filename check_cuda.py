import torch
import sys

print("=" * 60)
print("🔍 CUDA & GPU Check")
print("=" * 60)
print()

# PyTorch version
print(f"PyTorch version: {torch.__version__}")
print()

# CUDA availability
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")

if cuda_available:
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print()
    
    # GPU info
    gpu_count = torch.cuda.device_count()
    print(f"Number of GPUs: {gpu_count}")
    
    for i in range(gpu_count):
        print(f"\nGPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
        print(f"  Compute Capability: {torch.cuda.get_device_capability(i)}")
    
    print()
    print("✅ GPU is ready for use!")
    print("   PhoWhisper will automatically use GPU for faster inference.")
    
else:
    print()
    print("⚠️  CUDA not available - PyTorch is CPU-only")
    print()
    print("To enable GPU acceleration:")
    print("1. Uninstall current PyTorch:")
    print("   pip uninstall torch torchvision torchaudio")
    print()
    print("2. Install CUDA version:")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print()
    print("3. Re-run this check")

print()
print("=" * 60)
