import * as os from "os";
import * as path from "path";
import * as vscode from "vscode";
import { ApiClient } from "./api/apiClient";
import { registerCommands } from "./commands/registerCommands";
import { ProjectTreeProvider } from "./providers/projectTreeProvider";
import { RecommendationViewProvider } from "./providers/recommendationViewProvider";
import { BackendManager, EngineStatusSnapshot } from "./services/backendManager";
import { PreviewService } from "./services/previewService";
import { ProjectService } from "./services/projectService";
import { RecommendationService } from "./services/recommendationService";
import { SessionService } from "./services/sessionService";

let activeBackendManager: BackendManager | null = null;

function formatStatusMessage(snapshot: EngineStatusSnapshot): string {
  switch (snapshot.state) {
    case "CHECKING":
      return `Checking local engine v${snapshot.version}...`;
    case "DOWNLOADING":
      return `Downloading local engine (${snapshot.targetId})...`;
    case "VERIFYING":
      return "Verifying SHA-256 checksum...";
    case "INSTALLING":
      return "Installing verified local engine...";
    case "STARTING":
      return "Starting local AI engine...";
    case "CONNECTING":
      return "Connecting to local API...";
    case "READY":
      return `Ready • Local Engine v${snapshot.version} (${snapshot.baseUrl})`;
    case "STOPPED":
      return "Local engine stopped";
    case "ERROR":
      return `Engine error: ${snapshot.lastError || "Unknown error"}`;
    default:
      return "Local engine idle";
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const cfg = vscode.workspace.getConfiguration("aiTerminalAssistant");
  const baseUrl = cfg.get<string>("apiBaseUrl", "http://127.0.0.1:8765");
  const timeoutMs = cfg.get<number>("requestTimeoutMs", 10000);
  const autoStartEngine = cfg.get<boolean>("autoStartEngine", true);

  const outputChannel =
    typeof vscode.window.createOutputChannel === "function"
      ? vscode.window.createOutputChannel("AI Terminal Assistant Engine")
      : undefined;
  if (outputChannel) {
    context.subscriptions.push(outputChannel);
  }

  const storagePath =
    context.globalStorageUri?.fsPath ||
    path.join(os.tmpdir(), "ai-terminal-assistant-storage");

  const sessionService = new SessionService(context.secrets);
  const apiClient = new ApiClient(baseUrl, timeoutMs, sessionService);
  const projectService = new ProjectService(apiClient);
  const recommendationService = new RecommendationService(apiClient, projectService);
  const previewService = new PreviewService(apiClient, projectService);

  const treeProvider = new ProjectTreeProvider(projectService);
  const viewProvider = new RecommendationViewProvider(
    projectService,
    recommendationService,
    previewService
  );

  const backendManager = new BackendManager({
    globalStoragePath: storagePath,
    sessionService,
    apiClient,
    outputChannel,
    onStateChange: (snapshot) => {
      const connected = snapshot.state === "READY";
      viewProvider.setConnectionState(connected, formatStatusMessage(snapshot));
      if (snapshot.state === "ERROR" && snapshot.lastError) {
        viewProvider.setError(snapshot.lastError);
      } else if (connected) {
        viewProvider.setError(null);
      }
    },
  });
  activeBackendManager = backendManager;

  context.subscriptions.push(
    vscode.window.registerTreeDataProvider("aiTerminalAssistant.projectTreeView", treeProvider),
    vscode.window.registerWebviewViewProvider(RecommendationViewProvider.viewType, viewProvider),
    {
      dispose: () => {
        void backendManager.stop();
      },
    }
  );

  registerCommands(context, {
    sessionService,
    apiClient,
    projectService,
    recommendationService,
    previewService,
    treeProvider,
    viewProvider,
    backendManager,
    outputChannel,
  });

  // Auto-start only in real VS Code host sessions where globalStorageUri is provided
  if (autoStartEngine && context.globalStorageUri?.fsPath) {
    void vscode.commands.executeCommand("aiTerminalAssistant.startEngine");
  }
}

export async function deactivate(): Promise<void> {
  if (activeBackendManager) {
    await activeBackendManager.stop();
    activeBackendManager = null;
  }
}
