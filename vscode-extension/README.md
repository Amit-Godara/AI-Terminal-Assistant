# AI Terminal Assistant for VS Code

**AI Terminal Assistant** is a local, project-aware terminal copilot and error-diagnosis extension for Visual Studio Code. It understands ordinary English requests, detects your project stack, recommends OS- and shell-specific commands (`PowerShell`, `CMD`, `Bash`, `Zsh`), diagnoses terminal errors, and requires explicit human approval before executing any command.

---

## Key Features

- **100% Local AI Engine**: Runs entirely on your machine (`127.0.0.1` loopback-only API). Your workspace files, requests, and stack traces are **never** sent to a central AI server.
- **Zero-Setup Managed Lifecycle**: Automatically detects your OS/architecture, verifies the standalone engine binary with SHA-256 checksums, stores it in VS Code's `globalStorageUri` (never inside your project workspace), allocates a free loopback port, and authenticates via `vscode.SecretStorage`.
- **Natural-Language Command Discovery**: Converts plain English into project-aware or general terminal commands with extracted entities, confidence scores, evidence sources, and risk levels (`LOW`, `MEDIUM`, `HIGH`).
- **Error Diagnosis & Stack Trace Analysis**: Explains Python, JavaScript/TypeScript, Java, C/C++, Flutter/Dart, and .NET errors using read-only project evidence.
- **Mandatory Human Approval**: All API recommendations keep `execution_allowed = false`. Actual command execution happens only in the integrated **Terminal Copilot** after explicit interactive confirmation.

---

## Security & Privacy Guarantees

1. **No Cloud Telemetry or Remote Code Transmission**: All NLP classification, entity extraction, and debugging run locally.
2. **Loopback-Only Networking**: The local FastAPI service binds strictly to `127.0.0.1` and rejects non-loopback `Host` headers.
3. **Integrity-Verified Binaries**: Downloaded backend binaries are verified against pinned SHA-256 checksums over HTTPS before installation or execution.
4. **No Unrestricted Shell Execution**: The extension only spawns the verified backend binary (`shell: false`, fixed arguments). User-requested terminal commands are never executed by the extension.
5. **Secret Protection**: Session tokens are stored exclusively in VS Code `SecretStorage` and redacted from engine logs.

---

## Commands

### Copilot & Analysis
- `AI Terminal: Ask AI Terminal Assistant` — Enter a natural-language request for command recommendations.
- `AI Terminal: Detect Project` — Identify languages, frameworks, and package managers in the workspace.
- `AI Terminal: Analyze Project` — Inspect project structure, entry points, and dependencies.
- `AI Terminal: Preview Command` — Generate a validated execution preview without executing anything.
- `AI Terminal: Open Terminal Copilot` — Launch the interactive approval terminal for safe execution.
- `AI Terminal: Diagnose Error` / `AI Terminal: Explain Selected Error` — Diagnose pasted or selected terminal errors.

### Local Engine Lifecycle
- `AI Terminal: Start Local Engine`
- `AI Terminal: Stop Local Engine`
- `AI Terminal: Restart Local Engine`
- `AI Terminal: Check Engine Status`
- `AI Terminal: View Engine Logs`
- `AI Terminal: Repair Installation`
- `AI Terminal: Uninstall Local Engine`

---

## Platform Support Status

- **Windows x64 (`win32-x64`)**: Primary supported target (standalone executable build via PyInstaller).
- **Linux x64 (`linux-x64`) & macOS (`darwin-arm64`, `darwin-x64`)**: Build recipes included; require native platform builds and verification before Marketplace release.

---

## Troubleshooting

- **Engine fails to start**: Run `AI Terminal: View Engine Logs` to inspect diagnostic output, or `AI Terminal: Repair Installation` to re-verify the binary.
- **Port conflict**: The engine automatically selects an available loopback port (preferring `8765`, falling back to an ephemeral `127.0.0.1` port).
- **Developer source mode**: If you prefer running from a local Python checkout instead of the standalone binary, set `aiTerminalAssistant.autoStartEngine` to `false`, run `python app.py --api`, and use `AI Terminal: Connect to Local Service`.
