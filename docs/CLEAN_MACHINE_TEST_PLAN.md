# Clean-Machine Verification Plan (Windows x64)

This checklist verifies that **AI Terminal Assistant** works independently on a clean Windows machine with **no Git, no source repository, no Python installation, and no manual `pip` or CLI startup**.

## Test Scenarios

| # | Scenario | Expected Behavior | Verification Method |
|---|---|---|---|
| 1 | VS Code installed, **no Python installed** | Extension downloads/uses `ai-terminal-backend-win32-x64.exe` in `globalStorageUri`, starts API, and runs `--copilot` via the standalone binary. | Clean Windows VM / Sandbox |
| 2 | VS Code installed, Python installed **without dependencies** | Extension uses its own verified standalone backend binary, completely isolated from system Python. | Clean Windows VM / Sandbox |
| 3 | Backend not previously installed | `BackendManager` transitions `IDLE -> CHECKING -> DOWNLOADING -> VERIFYING -> INSTALLING -> STARTING -> CONNECTING -> READY`. | Automated unit test + Clean VM |
| 4 | Backend already installed | Skips download, verifies binary presence in `globalStorageUri`, starts immediately. | Automated unit test |
| 5 | Backend download interrupted | Temporary `.download.*.part` file is deleted; existing binary (if any) is preserved; clear error shown. | Automated unit test |
| 6 | Incorrect SHA-256 checksum | Rejects binary before installation/execution, removes temp file, surfaces `ERROR` state. | Automated unit test |
| 7 | Backend startup failure / premature exit | Detects non-zero exit, transitions to `ERROR`, logs redacted stderr to Output Channel. | Automated unit test |
| 8 | Port `8765` already occupied | `findAvailableLoopbackPort(8765)` allocates a free ephemeral `127.0.0.1` port automatically. | Automated unit test |
| 9 | Backend unexpectedly crashes | Exit handler clears active child handle, transitions to `ERROR`, allows `AI Terminal: Restart Local Engine`. | Automated unit test |
| 10 | VS Code restarts / shuts down | `deactivate()` calls `backendManager.stop()` (`SIGTERM` -> `SIGKILL` fallback) without killing unrelated processes. | Automated unit test + Manual VS Code |
| 11 | Backend version update | Installs new version into `backend/<newVersion>/` after SHA-256 verification without overwriting working binary prematurely. | Design + Versioned storage path |
| 12 | Offline startup after installation | Starts installed binary with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; zero external network calls. | Automated env test + Clean VM |
| 13 | Missing / unsupported platform build | Fails cleanly with explicit unsupported-platform message (`Unsupported platform '<os>-<arch>'`). | Automated unit test |
| 14 | Extension uninstallation / reset | `AI Terminal: Uninstall Local Engine` prompts modal confirmation, stops process, clears `SecretStorage` token, removes `backend/` folder. | Automated unit test |

## Important Release Gate

Before publishing to the Visual Studio Marketplace:
1. Build the release binary natively on Windows x64 (`python packaging/build_backend.py`).
2. Upload `dist-backend/ai-terminal-backend-win32-x64.exe` to the pinned GitHub Release URL (`v2.0.0`).
3. Replace `UNPUBLISHED_PLACEHOLDER_WIN32_X64_SHA256` in `vscode-extension/src/services/backendManager.ts` with the exact SHA-256 from `ai-terminal-backend-win32-x64.exe.manifest.json`.
4. Rebuild and re-package the `.vsix`, then execute Scenarios 1, 2, 10, and 12 on a clean Windows Sandbox / VM.
5. Linux and macOS targets must be built and verified on native Linux/macOS hosts before publishing their checksums.
