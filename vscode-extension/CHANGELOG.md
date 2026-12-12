# Changelog

## [2.0.0] - 2026-12-12

### Added
- **Managed Local Engine Lifecycle (`BackendManager`)**: Automatic OS/architecture detection, SHA-256 verified binary installation into `context.globalStorageUri`, dynamic loopback port allocation, and automatic startup/shutdown.
- **Zero-Manual-Setup First-Run Experience**: Automatic session token provisioning in VS Code `SecretStorage` plus lifecycle commands (`Start Local Engine`, `Stop Local Engine`, `Restart Local Engine`, `Check Engine Status`, `View Engine Logs`, `Repair Installation`, `Uninstall Local Engine`).
- **Standalone Terminal Copilot Launch**: Launches the verified packaged backend in `--copilot` mode without requiring a local Python installation or source checkout.
- **Marketplace Metadata & Security Packaging**: Added `.vscodeignore`, `LICENSE`, privacy/security documentation, and stricter static security checks.

### Preserved
- Phase 13.1 command validation and boundary checks.
- Phase 14 mandatory human approval in the interactive terminal (`execution_allowed=False` on all API recommendations).
- Phase 15 loopback-only (`127.0.0.1`) FastAPI service and host/size/token validation.
- Phase 17 error diagnosis and debugging workflow.
