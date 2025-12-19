# Download sherpa-onnx-zipformer-vi-2025-04-20 model
$url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-vi-2025-04-20.tar.bz2"
$outputPath = "$env:TEMP\sherpa-onnx-zipformer-vi-2025-04-20.tar.bz2"

Write-Host "Downloading model from GitHub..." -ForegroundColor Cyan
Write-Host "URL: $url" -ForegroundColor Gray
Write-Host "Output: $outputPath" -ForegroundColor Gray
Write-Host ""

# Download with progress
$ProgressPreference = 'Continue'
Invoke-WebRequest -Uri $url -OutFile $outputPath -UseBasicParsing

if (Test-Path $outputPath) {
    $size = (Get-Item $outputPath).Length / 1MB
    Write-Host "Download complete! Size: $([math]::Round($size, 2)) MB" -ForegroundColor Green
} else {
    Write-Host "Download failed!" -ForegroundColor Red
    exit 1
}
