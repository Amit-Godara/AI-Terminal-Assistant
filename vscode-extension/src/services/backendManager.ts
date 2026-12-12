import { ChildProcess, spawn } from "child_process";
import * as crypto from "crypto";
import * as fs from "fs";
import * as net from "net";
import * as os from "os";
import * as path from "path";
import type * as vscode from "vscode";
import { ApiClient } from "../api/apiClient";
import { SessionService } from "./sessionService";

export type EngineLifecycleState =
  | "IDLE"
  | "CHECKING"
  | "DOWNLOADING"
  | "VERIFYING"
  | "INSTALLING"
  | "STARTING"
  | "CONNECTING"
  | "READY"
  | "STOPPED"
  | "ERROR";

export interface PlatformArtifactSpec {
  targetId: string;
  filename: string;
  sha256: string;
  version: string;
}

export interface EngineStatusSnapshot {
  state: EngineLifecycleState;
  version: string;
  targetId: string;
  installed: boolean;
  running: boolean;
  port: number | null;
  baseUrl: string | null;
  executablePath: string | null;
  lastError: string | null;
}

export interface BackendManagerOptions {
  globalStoragePath: string;
  sessionService: SessionService;
  apiClient: ApiClient;
  outputChannel?: vscode.OutputChannel;
  fetchFn?: typeof fetch;
  onStateChange?: (snapshot: EngineStatusSnapshot) => void;
  platformOverride?: string;
  archOverride?: string;
  /** Optional trusted release override for controlled testing only. */
  releaseSpecsOverride?: Record<string, PlatformArtifactSpec>;
  releaseBaseUrlOverride?: string;
  healthTimeoutMs?: number;
}

export const BACKEND_VERSION = "2.0.0";

/**
 * Official pinned HTTPS release base URL.
 * Arbitrary URLs from workspace settings are never permitted.
 */
export const OFFICIAL_RELEASE_BASE_URL =
  `https://github.com/Amit-Godara/AI-Terminal-Assistant/releases/download/v${BACKEND_VERSION}`;

/**
 * Pinned artifact filenames and SHA-256 checksums per supported platform.
 * Checksums must be populated from verified release builds before public publishing.
 */
export const TRUSTED_RELEASE_ARTIFACTS: Record<string, PlatformArtifactSpec> = {
  "win32-x64": {
    targetId: "win32-x64",
    filename: "ai-terminal-backend-win32-x64.exe",
    sha256: "AC0D3AA20F7B9C25A55595325B42D711B043D196DEAEC311F3501EE6AA2C3057",
    version: BACKEND_VERSION,
  },
  "linux-x64": {
    targetId: "linux-x64",
    filename: "ai-terminal-backend-linux-x64",
    sha256: "UNPUBLISHED_PLACEHOLDER_LINUX_X64_SHA256",
    version: BACKEND_VERSION,
  },
  "darwin-arm64": {
    targetId: "darwin-arm64",
    filename: "ai-terminal-backend-darwin-arm64",
    sha256: "UNPUBLISHED_PLACEHOLDER_DARWIN_ARM64_SHA256",
    version: BACKEND_VERSION,
  },
  "darwin-x64": {
    targetId: "darwin-x64",
    filename: "ai-terminal-backend-darwin-x64",
    sha256: "UNPUBLISHED_PLACEHOLDER_DARWIN_X64_SHA256",
    version: BACKEND_VERSION,
  },
};

const MAX_LOG_LINES = 300;
const SAFE_ENV_KEYS = new Set([
  "PATH",
  "Path",
  "SYSTEMROOT",
  "SystemRoot",
  "WINDIR",
  "ComSpec",
  "PATHEXT",
  "TEMP",
  "TMP",
  "HOME",
  "USERPROFILE",
  "LOCALAPPDATA",
  "APPDATA",
  "LANG",
  "LC_ALL",
]);

export function redactSensitiveText(text: string): string {
  return text
    .replace(/(X-Session-Token\s*[:=]\s*)([^\s'"]+)/gi, "$1[REDACTED]")
    .replace(/(Bearer\s+)([A-Za-z0-9._\-]+)/gi, "$1[REDACTED]")
    .replace(/(AI_TERMINAL_SESSION_TOKEN\s*[:=]\s*)([^\s'"]+)/gi, "$1[REDACTED]")
    .replace(/((?:API_KEY|SECRET|PASSWORD|TOKEN)\s*[:=]\s*)([^\s'"]+)/gi, "$1[REDACTED]");
}

export function buildSafeChildEnv(sessionToken: string, runtimeDataDir: string): NodeJS.ProcessEnv {
  const safeEnv: NodeJS.ProcessEnv = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && SAFE_ENV_KEYS.has(k)) {
      safeEnv[k] = v;
    }
  }
  safeEnv["AI_TERMINAL_SESSION_TOKEN"] = sessionToken;
  safeEnv["AI_TERMINAL_DATA_DIR"] = runtimeDataDir;
  safeEnv["HF_HUB_OFFLINE"] = "1";
  safeEnv["TRANSFORMERS_OFFLINE"] = "1";
  return safeEnv;
}

export function verifyTrustedDownloadUrl(url: string): void {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error("Invalid backend download URL.");
  }
  if (parsed.protocol !== "https:") {
    throw new Error(`Refusing non-HTTPS backend download URL: ${parsed.protocol}`);
  }
}

export function computeSha256(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash("sha256");
    const stream = fs.createReadStream(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("end", () => resolve(hash.digest("hex").toLowerCase()));
    stream.on("error", reject);
  });
}

export async function findAvailableLoopbackPort(preferredPort = 8765): Promise<number> {
  const tryPort = (port: number): Promise<number | null> =>
    new Promise((resolve) => {
      const server = net.createServer();
      server.unref();
      server.once("error", () => resolve(null));
      server.listen(port, "127.0.0.1", () => {
        const addr = server.address();
        const chosen = addr && typeof addr === "object" ? addr.port : null;
        server.close(() => resolve(chosen));
      });
    });

  const preferred = await tryPort(preferredPort);
  if (preferred !== null) {
    return preferred;
  }
  const ephemeral = await tryPort(0);
  if (ephemeral === null) {
    throw new Error("Unable to allocate an available loopback TCP port on 127.0.0.1.");
  }
  return ephemeral;
}

export class BackendManager {
  private readonly globalStoragePath: string;
  private readonly sessionService: SessionService;
  private readonly apiClient: ApiClient;
  private readonly outputChannel?: vscode.OutputChannel;
  private readonly fetchFn: typeof fetch;
  private readonly onStateChange?: (snapshot: EngineStatusSnapshot) => void;
  private readonly platformOverride?: string;
  private readonly archOverride?: string;
  private readonly releaseSpecs: Record<string, PlatformArtifactSpec>;
  private readonly releaseBaseUrl: string;
  private readonly healthTimeoutMs: number;

  private state: EngineLifecycleState = "IDLE";
  private childProcess: ChildProcess | null = null;
  private activePort: number | null = null;
  private lastError: string | null = null;
  private readonly logBuffer: string[] = [];

  constructor(options: BackendManagerOptions) {
    this.globalStoragePath = path.resolve(options.globalStoragePath);
    this.sessionService = options.sessionService;
    this.apiClient = options.apiClient;
    this.outputChannel = options.outputChannel;
    this.fetchFn = options.fetchFn ?? fetch;
    this.onStateChange = options.onStateChange;
    this.platformOverride = options.platformOverride;
    this.archOverride = options.archOverride;
    this.releaseSpecs = options.releaseSpecsOverride ?? TRUSTED_RELEASE_ARTIFACTS;
    this.releaseBaseUrl = options.releaseBaseUrlOverride ?? OFFICIAL_RELEASE_BASE_URL;
    this.healthTimeoutMs = options.healthTimeoutMs ?? 120000;
  }

  getTargetId(): string {
    const plat = this.platformOverride ?? process.platform;
    const arch = this.archOverride ?? process.arch;
    return `${plat}-${arch}`;
  }

  getPlatformSpec(): PlatformArtifactSpec {
    const targetId = this.getTargetId();
    const spec = this.releaseSpecs[targetId];
    if (!spec) {
      throw new Error(
        `Unsupported platform '${targetId}'. Supported targets: ${Object.keys(this.releaseSpecs).join(", ")}.`
      );
    }
    return spec;
  }

  getBackendRootDir(): string {
    return path.join(this.globalStoragePath, "backend", BACKEND_VERSION);
  }

  getRuntimeDataDir(): string {
    return path.join(this.globalStoragePath, "runtime-data");
  }

  getExecutablePath(): string {
    const spec = this.getPlatformSpec();
    return path.resolve(this.getBackendRootDir(), spec.filename);
  }

  isInstalled(): boolean {
    try {
      const exePath = this.getExecutablePath();
      return fs.existsSync(exePath) && fs.statSync(exePath).isFile();
    } catch {
      return false;
    }
  }

  isRunning(): boolean {
    return this.childProcess !== null && this.childProcess.exitCode === null && !this.childProcess.killed;
  }

  getSnapshot(): EngineStatusSnapshot {
    let targetId = "unknown";
    let exePath: string | null = null;
    try {
      targetId = this.getTargetId();
      exePath = this.getExecutablePath();
    } catch {
      exePath = null;
    }
    return {
      state: this.state,
      version: BACKEND_VERSION,
      targetId,
      installed: this.isInstalled(),
      running: this.isRunning(),
      port: this.activePort,
      baseUrl: this.activePort ? `http://127.0.0.1:${this.activePort}` : null,
      executablePath: exePath,
      lastError: this.lastError,
    };
  }

  getLogs(): string[] {
    return [...this.logBuffer];
  }

  private appendLog(line: string): void {
    const safeLine = redactSensitiveText(line.trimEnd());
    if (!safeLine) {
      return;
    }
    this.logBuffer.push(safeLine);
    if (this.logBuffer.length > MAX_LOG_LINES) {
      this.logBuffer.shift();
    }
    this.outputChannel?.appendLine(safeLine);
  }

  private setState(next: EngineLifecycleState, error: string | null = null): void {
    this.state = next;
    this.lastError = error;
    this.onStateChange?.(this.getSnapshot());
  }

  /**
   * Ensures a verified backend executable is installed in globalStorageUri.
   * Never overwrites an existing working binary until SHA-256 verification succeeds.
   */
  async ensureInstalled(
    progress?: (message: string) => void
  ): Promise<string> {
    this.setState("CHECKING", null);
    const spec = this.getPlatformSpec();
    const targetDir = this.getBackendRootDir();
    const finalPath = this.getExecutablePath();

    if (fs.existsSync(finalPath) && fs.statSync(finalPath).isFile()) {
      this.appendLog(`[BackendManager] Found installed backend v${spec.version} at ${finalPath}`);
      return finalPath;
    }

    if (spec.sha256.startsWith("UNPUBLISHED_PLACEHOLDER_")) {
      const msg =
        `No published release checksum is configured for ${spec.targetId} (v${spec.version}). ` +
        "Build the backend locally with 'python packaging/build_backend.py' or configure a verified release.";
      this.setState("ERROR", msg);
      throw new Error(msg);
    }

    const downloadUrl = `${this.releaseBaseUrl}/${spec.filename}`;
    verifyTrustedDownloadUrl(downloadUrl);

    fs.mkdirSync(targetDir, { recursive: true });
    const tempPath = path.join(targetDir, `${spec.filename}.download.${Date.now()}.part`);

    try {
      this.setState("DOWNLOADING", null);
      progress?.(`Downloading AI Terminal Engine (${spec.targetId} v${spec.version})...`);
      this.appendLog(`[BackendManager] Downloading ${downloadUrl}`);

      const resp = await this.fetchFn(downloadUrl, { method: "GET" });
      if (!resp.ok || !resp.body) {
        throw new Error(`Download failed with HTTP ${resp.status}.`);
      }

      const arrayBuf = await resp.arrayBuffer();
      fs.writeFileSync(tempPath, Buffer.from(arrayBuf));

      this.setState("VERIFYING", null);
      progress?.("Verifying SHA-256 integrity checksum...");
      const actualSha = await computeSha256(tempPath);
      if (actualSha !== spec.sha256.toLowerCase()) {
        throw new Error(
          `SHA-256 checksum mismatch for ${spec.filename}. Expected ${spec.sha256}, got ${actualSha}.`
        );
      }

      this.setState("INSTALLING", null);
      progress?.("Installing verified backend binary...");
      if (process.platform !== "win32") {
        fs.chmodSync(tempPath, 0o755);
      }
      fs.renameSync(tempPath, finalPath);
      this.appendLog(`[BackendManager] Installed verified backend at ${finalPath}`);
      return finalPath;
    } catch (err) {
      if (fs.existsSync(tempPath)) {
        try {
          fs.unlinkSync(tempPath);
        } catch {
          // ignore cleanup failure
        }
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.setState("ERROR", msg);
      throw new Error(`Backend installation failed: ${msg}`);
    }
  }

  /**
   * Installs a locally built backend binary after verifying its SHA-256 against an expected hash.
   */
  async installFromLocalArtifact(sourcePath: string, expectedSha256: string): Promise<string> {
    const resolvedSrc = path.resolve(sourcePath);
    if (!fs.existsSync(resolvedSrc) || !fs.statSync(resolvedSrc).isFile()) {
      throw new Error(`Backend artifact not found: ${resolvedSrc}`);
    }
    this.setState("VERIFYING", null);
    const actualSha = await computeSha256(resolvedSrc);
    if (actualSha !== expectedSha256.trim().toLowerCase()) {
      const msg = `SHA-256 mismatch for local artifact. Expected ${expectedSha256}, got ${actualSha}.`;
      this.setState("ERROR", msg);
      throw new Error(msg);
    }

    this.setState("INSTALLING", null);
    const targetDir = this.getBackendRootDir();
    const finalPath = this.getExecutablePath();
    fs.mkdirSync(targetDir, { recursive: true });
    const tempPath = path.join(targetDir, `${path.basename(finalPath)}.stage.${Date.now()}`);
    fs.copyFileSync(resolvedSrc, tempPath);
    if (process.platform !== "win32") {
      fs.chmodSync(tempPath, 0o755);
    }
    fs.renameSync(tempPath, finalPath);
    this.appendLog(`[BackendManager] Installed verified local artifact to ${finalPath}`);
    return finalPath;
  }

  /**
   * Starts the verified backend executable on an available loopback port using
   * child_process.spawn with shell: false and fixed arguments.
   */
  async start(progress?: (message: string) => void): Promise<EngineStatusSnapshot> {
    if (this.isRunning() && this.activePort !== null) {
      return this.getSnapshot();
    }

    const exePath = await this.ensureInstalled(progress);
    const runtimeDataDir = this.getRuntimeDataDir();
    fs.mkdirSync(runtimeDataDir, { recursive: true });

    const port = await findAvailableLoopbackPort(8765);
    const sessionToken = crypto.randomBytes(32).toString("base64url");
    await this.sessionService.setToken(sessionToken);

    const baseUrl = `http://127.0.0.1:${port}`;
    this.apiClient.updateConfig(baseUrl, 10000);

    this.setState("STARTING", null);
    progress?.(`Starting local AI engine on 127.0.0.1:${port}...`);

    const fixedArgs = ["--api", "--host", "127.0.0.1", "--port", String(port)];
    const child = spawn(exePath, fixedArgs, {
      cwd: runtimeDataDir,
      env: buildSafeChildEnv(sessionToken, runtimeDataDir),
      shell: false,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });

    this.childProcess = child;
    this.activePort = port;

    child.stdout?.on("data", (chunk: Buffer) => {
      for (const line of chunk.toString("utf-8").split(/\r?\n/)) {
        this.appendLog(`[backend:stdout] ${line}`);
      }
    });

    child.stderr?.on("data", (chunk: Buffer) => {
      for (const line of chunk.toString("utf-8").split(/\r?\n/)) {
        this.appendLog(`[backend:stderr] ${line}`);
      }
    });

    child.once("exit", (code, signal) => {
      this.appendLog(`[BackendManager] Backend exited (code=${code}, signal=${signal})`);
      if (this.childProcess === child) {
        this.childProcess = null;
        this.activePort = null;
        if (this.state !== "STOPPED") {
          this.setState("ERROR", `Local engine terminated unexpectedly (exit code ${code ?? "null"}).`);
        }
      }
    });

    this.setState("CONNECTING", null);
    progress?.("Connecting to local API health endpoint...");
    await this.waitForHealthy(child);

    // Verify authenticated endpoint works
    await this.apiClient.getCurrentProject();
    this.setState("READY", null);
    this.appendLog(`[BackendManager] Engine ready at ${baseUrl}`);
    return this.getSnapshot();
  }

  private async waitForHealthy(child: ChildProcess): Promise<void> {
    const deadline = Date.now() + this.healthTimeoutMs;
    while (Date.now() < deadline) {
      if (child.exitCode !== null || child.killed) {
        throw new Error(`Backend process exited prematurely with code ${child.exitCode ?? "null"}.`);
      }
      try {
        const health = await this.apiClient.checkHealth();
        if (health.status === "ok") {
          return;
        }
      } catch {
        // Still booting
      }
      await new Promise((r) => setTimeout(r, 400));
    }
    await this.stop();
    throw new Error(`Timed out waiting for local engine health endpoint after ${this.healthTimeoutMs}ms.`);
  }

  async stop(): Promise<void> {
    const child = this.childProcess;
    this.setState("STOPPED", null);
    if (!child) {
      this.activePort = null;
      return;
    }

    this.childProcess = null;
    this.activePort = null;

    if (child.exitCode === null && !child.killed) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          try {
            child.kill("SIGKILL");
          } catch {
            // ignore
          }
          resolve();
        }, 3000);

        child.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });

        try {
          child.kill("SIGTERM");
        } catch {
          clearTimeout(timer);
          resolve();
        }
      });
    }
    this.appendLog("[BackendManager] Backend process stopped.");
  }

  async restart(progress?: (message: string) => void): Promise<EngineStatusSnapshot> {
    await this.stop();
    return this.start(progress);
  }

  async repairInstallation(progress?: (message: string) => void): Promise<EngineStatusSnapshot> {
    await this.stop();
    const exePath = this.getExecutablePath();
    if (fs.existsSync(exePath)) {
      fs.unlinkSync(exePath);
    }
    return this.start(progress);
  }

  async uninstallBackend(): Promise<void> {
    await this.stop();
    await this.sessionService.clearToken();
    const backendRoot = path.join(this.globalStoragePath, "backend");
    if (fs.existsSync(backendRoot)) {
      fs.rmSync(backendRoot, { recursive: true, force: true });
    }
    this.setState("IDLE", null);
    this.appendLog("[BackendManager] Local backend binaries removed.");
  }
}
