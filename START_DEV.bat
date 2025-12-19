@echo off
REM Quick launcher for Meetily Dev Mode
REM Just double-click this file!

echo Starting Meetily Dev Mode...
cd frontend
set WHISPER_NO_GPU=1
set RUST_LOG=info
pnpm run tauri:dev
