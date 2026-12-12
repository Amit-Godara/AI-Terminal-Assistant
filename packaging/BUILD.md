# Standalone Python Backend Build Guide

The standalone backend executable bundles `app.py` (FastAPI `--api` server + Phase 14 `--copilot` interactive terminal), NLP models, `data/intents_dataset.csv`, and `data/nltk_data` using PyInstaller so end users do not need Python or `pip` installed.

## Prerequisites

1. Python 3.11+ on the target OS/architecture.
2. Install runtime dependencies and PyInstaller:
   ```bash
   pip install -r requirements.txt
   pip install fastapi uvicorn pyinstaller
   ```

## Platform-Specific Build Commands

> **Important:** Cross-compiling PyInstaller binaries across operating systems is not supported. Build each target natively on its own OS.

### Windows x64 (`win32-x64`)
```powershell
python packaging/build_backend.py
```
Produces:
- `dist-backend/ai-terminal-backend-win32-x64.exe`
- `dist-backend/ai-terminal-backend-win32-x64.exe.manifest.json` (contains `version` and `sha256`)

### Linux x64 (`linux-x64`)
```bash
python3 packaging/build_backend.py
```
Produces:
- `dist-backend/ai-terminal-backend-linux-x64`
- `dist-backend/ai-terminal-backend-linux-x64.manifest.json`

### macOS Apple Silicon (`darwin-arm64`)
Run on Apple Silicon macOS:
```bash
python3 packaging/build_backend.py
```
Produces:
- `dist-backend/ai-terminal-backend-darwin-arm64`
- `dist-backend/ai-terminal-backend-darwin-arm64.manifest.json`

### macOS Intel (`darwin-x64`)
Run on Intel macOS (or x86_64 Python via Rosetta):
```bash
python3 packaging/build_backend.py
```
Produces:
- `dist-backend/ai-terminal-backend-darwin-x64`
- `dist-backend/ai-terminal-backend-darwin-x64.manifest.json`

## Native Compilation Notes

- `torch`, `numpy`, `scikit-learn`, `spacy`, and `thinc` ship platform-specific native wheels; building natively on each OS ensures matching shared libraries.
- `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` remain enabled so runtime inference never blocks on external HuggingFace network calls.
- Development-only packages (`pytest`, `matplotlib`, `seaborn`) are excluded from the runtime bundle.
