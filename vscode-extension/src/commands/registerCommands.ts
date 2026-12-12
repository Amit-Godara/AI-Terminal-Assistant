import * as vscode from "vscode";
import { ApiClient } from "../api/apiClient";
import { ProjectTreeProvider } from "../providers/projectTreeProvider";
import { RecommendationViewProvider } from "../providers/recommendationViewProvider";
import { BackendManager } from "../services/backendManager";
import { PreviewService } from "../services/previewService";
import { ProjectService } from "../services/projectService";
import { RecommendationService } from "../services/recommendationService";
import { SessionService } from "../services/sessionService";

export interface ExtensionServices {
  sessionService: SessionService;
  apiClient: ApiClient;
  projectService: ProjectService;
  recommendationService: RecommendationService;
  previewService: PreviewService;
  treeProvider: ProjectTreeProvider;
  viewProvider: RecommendationViewProvider;
  backendManager?: BackendManager;
  outputChannel?: vscode.OutputChannel;
}

export function registerCommands(
  context: vscode.ExtensionContext,
  services: ExtensionServices
): void {
  const {
    sessionService,
    apiClient,
    projectService,
    recommendationService,
    previewService,
    treeProvider,
    viewProvider,
    backendManager,
    outputChannel,
  } = services;

  const register = (id: string, handler: (...args: any[]) => Promise<void> | void) => {
    context.subscriptions.push(vscode.commands.registerCommand(id, handler));
  };

  register("aiTerminalAssistant.connect", async () => {
    try {
      const cfg = vscode.workspace.getConfiguration("aiTerminalAssistant");
      const baseUrl = cfg.get<string>("apiBaseUrl", "http://127.0.0.1:8765");
      const timeoutMs = cfg.get<number>("requestTimeoutMs", 10000);
      apiClient.updateConfig(baseUrl, timeoutMs);

      const health = await apiClient.checkHealth();
      if (health.status !== "ok") {
        throw new Error("Local API health check failed.");
      }

      const token = await vscode.window.showInputBox({
        prompt: "Enter the X-Session-Token printed by 'python app.py --api'",
        password: true,
        ignoreFocusOut: true,
        placeHolder: "Paste local session token...",
      });

      if (!token) {
        return;
      }

      await sessionService.setToken(token);
      // Verify token against protected endpoint
      await apiClient.getCurrentProject();

      viewProvider.setConnectionState(true, `Connected to ${apiClient.getBaseUrl()}`);
      viewProvider.setError(null);
      vscode.window.showInformationMessage("Connected to AI Terminal Assistant Local Service.");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setConnectionState(false, "Disconnected");
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(`Connection failed: ${msg}`);
    }
  });

  register("aiTerminalAssistant.disconnect", async () => {
    await sessionService.clearToken();
    projectService.clearState();
    recommendationService.clear();
    previewService.clear();
    treeProvider.refresh();
    viewProvider.setConnectionState(false, "Disconnected (token cleared)");
    viewProvider.setError(null);
    vscode.window.showInformationMessage("Disconnected and cleared local session token.");
  });

  register("aiTerminalAssistant.checkStatus", async () => {
    try {
      const health = await apiClient.checkHealth();
      const hasToken = await sessionService.hasToken();
      const msg = `Service OK (${health.bind_scope}) • HTTP Execution Allowed: ${health.execution_via_http_allowed} • Token Stored: ${hasToken ? "YES" : "NO"}`;
      viewProvider.setConnectionState(hasToken, hasToken ? `Connected to ${apiClient.getBaseUrl()}` : "Service reachable (no token)");
      vscode.window.showInformationMessage(msg);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setConnectionState(false, "Service unavailable");
      vscode.window.showWarningMessage(msg);
    }
  });

  register("aiTerminalAssistant.detectProject", async (uri?: vscode.Uri) => {
    try {
      const targetPath = uri?.fsPath;
      const result = await projectService.detect(targetPath);
      treeProvider.refresh();
      viewProvider.render();
      vscode.window.showInformationMessage(
        `Detected: ${result.detected_languages.join(", ") || "None"} (${result.frameworks.join(", ") || "No frameworks"})`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    }
  });

  register("aiTerminalAssistant.analyzeProject", async () => {
    try {
      const analysis = await projectService.analyze();
      treeProvider.refresh();
      viewProvider.render();
      vscode.window.showInformationMessage(
        `Analyzed project '${analysis.project_name || analysis.project_root}': ${analysis.dependencies.length} dependencies found.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    }
  });

  const handleRecommendationPrompt = async () => {
    const query = await vscode.window.showInputBox({
      prompt: "Ask AI Terminal Assistant about your project",
      placeHolder: "e.g., How do I run this project?",
    });
    if (!query) {
      return;
    }
    try {
      viewProvider.setLoading(true);
      const rec = await recommendationService.getRecommendation(query);
      previewService.clear();
      viewProvider.setError(null);
      viewProvider.render();
      if (rec.recommended_commands.length > 0) {
        vscode.window.showInformationMessage(`Recommended: ${rec.recommended_commands[0].command}`);
      } else {
        vscode.window.showInformationMessage(rec.clarification_question || rec.explanations.join(" "));
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    } finally {
      viewProvider.setLoading(false);
    }
  };

  register("aiTerminalAssistant.ask", handleRecommendationPrompt);
  register("aiTerminalAssistant.getRecommendation", handleRecommendationPrompt);

  register("aiTerminalAssistant.previewCommand", async () => {
    try {
      let query = recommendationService.getLastRecommendation()?.user_request;
      if (!query) {
        query = await vscode.window.showInputBox({
          prompt: "Enter request to preview command",
          placeHolder: "e.g., How do I run tests?",
        });
      }
      if (!query) {
        return;
      }
      viewProvider.setLoading(true);
      const preview = await previewService.createPreview(query, 0);
      viewProvider.setError(null);
      viewProvider.render();
      if (preview.is_blocked) {
        vscode.window.showWarningMessage(`Preview blocked: ${preview.block_reason}`);
      } else {
        vscode.window.showInformationMessage(
          `Preview created (${preview.risk_level}). Open Terminal Copilot to approve and run.`
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    } finally {
      viewProvider.setLoading(false);
    }
  });

  register("aiTerminalAssistant.openTerminalCopilot", async () => {
    const workspacePath = await projectService.resolveWorkspaceFolderPath();
    if (!workspacePath) {
      vscode.window.showErrorMessage("Open a workspace folder before launching Terminal Copilot.");
      return;
    }

    const terminal = vscode.window.createTerminal({
      name: "AI Terminal Copilot",
      cwd: workspacePath,
    });
    terminal.show();

    if (backendManager && backendManager.isInstalled()) {
      const exePath = backendManager.getExecutablePath();
      terminal.sendText(`"${exePath}" --copilot --project "${workspacePath}"`);
    } else {
      const cfg = vscode.workspace.getConfiguration("aiTerminalAssistant");
      const pythonPath = cfg.get<string>("pythonPath", "python");
      terminal.sendText(`${pythonPath} app.py --copilot --project "${workspacePath}"`);
    }
  });

  register("aiTerminalAssistant.refreshProject", async () => {
    try {
      const target = await projectService.resolveWorkspaceFolderPath(true);
      if (!target) {
        return;
      }
      await projectService.analyze(target);
      treeProvider.refresh();
      viewProvider.render();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    }
  });

  const runDiagnosis = async (errorText: string) => {
    try {
      viewProvider.setLoading(true);
      const projectPath = await projectService.resolveWorkspaceFolderPath();
      const report = await apiClient.diagnoseError(errorText, projectPath);
      viewProvider.setDiagnosticReport(report);
      viewProvider.setError(null);
      const topHyp = report.hypotheses[0]?.description || report.classification.error_type;
      vscode.window.showInformationMessage(`Diagnosis (${report.classification.ecosystem}): ${topHyp}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(msg);
    } finally {
      viewProvider.setLoading(false);
    }
  };

  register("aiTerminalAssistant.diagnoseError", async () => {
    const editor = vscode.window.activeTextEditor;
    const selected = editor && !editor.selection.isEmpty ? editor.document.getText(editor.selection) : "";
    const errorText =
      selected ||
      (await vscode.window.showInputBox({
        prompt: "Paste terminal error or stack trace to diagnose",
        placeHolder: "e.g., ModuleNotFoundError: No module named 'fastapi'",
      }));
    if (!errorText) {
      return;
    }
    await runDiagnosis(errorText);
  });

  register("aiTerminalAssistant.explainSelectedError", async () => {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.selection.isEmpty) {
      vscode.window.showWarningMessage("Select error text in the editor first.");
      return;
    }
    const selected = editor.document.getText(editor.selection);
    await runDiagnosis(selected);
  });

  register("aiTerminalAssistant.viewDiagnosticReport", async () => {
    const report = viewProvider.getLastDiagnosticReport();
    if (!report) {
      vscode.window.showInformationMessage("No diagnostic report available yet. Run 'AI Terminal: Diagnose Error' first.");
      return;
    }
    viewProvider.render();
    vscode.window.showInformationMessage(
      `Diagnostic ${report.diagnostic_id}: ${report.classification.ecosystem} / ${report.classification.error_type}`
    );
  });

  // Phase 6: Managed Local Engine Lifecycle Commands
  register("aiTerminalAssistant.startEngine", async () => {
    if (!backendManager) {
      vscode.window.showWarningMessage("Backend manager is not initialized.");
      return;
    }
    try {
      const snapshot = await vscode.window.withProgress(
        {
          location: vscode.ProgressLocation.Notification,
          title: "AI Terminal Assistant",
          cancellable: false,
        },
        async (progress) =>
          backendManager.start((msg) => {
            progress.report({ message: msg });
          })
      );
      treeProvider.refresh();
      viewProvider.render();
      vscode.window.showInformationMessage(
        `AI Terminal Engine v${snapshot.version} ready on ${snapshot.baseUrl}.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      viewProvider.setConnectionState(false, "Engine startup failed");
      viewProvider.setError(msg);
      vscode.window.showErrorMessage(`Local Engine failed: ${msg}`);
    }
  });

  register("aiTerminalAssistant.stopEngine", async () => {
    if (!backendManager) {
      return;
    }
    await backendManager.stop();
    viewProvider.setConnectionState(false, "Local engine stopped");
    vscode.window.showInformationMessage("AI Terminal Engine stopped.");
  });

  register("aiTerminalAssistant.restartEngine", async () => {
    if (!backendManager) {
      return;
    }
    try {
      const snapshot = await backendManager.restart();
      vscode.window.showInformationMessage(
        `AI Terminal Engine restarted on ${snapshot.baseUrl}.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      vscode.window.showErrorMessage(`Restart failed: ${msg}`);
    }
  });

  register("aiTerminalAssistant.checkEngineStatus", async () => {
    if (!backendManager) {
      return;
    }
    const s = backendManager.getSnapshot();
    vscode.window.showInformationMessage(
      `Engine State: ${s.state} • Version: v${s.version} (${s.targetId}) • Installed: ${s.installed ? "YES" : "NO"} • Running: ${s.running ? "YES" : "NO"}${s.baseUrl ? ` • URL: ${s.baseUrl}` : ""}`
    );
  });

  register("aiTerminalAssistant.viewEngineLogs", async () => {
    outputChannel?.show(true);
    if (!outputChannel && backendManager) {
      vscode.window.showInformationMessage(
        backendManager.getLogs().slice(-5).join("\n") || "No engine logs yet."
      );
    }
  });

  register("aiTerminalAssistant.repairEngine", async () => {
    if (!backendManager) {
      return;
    }
    try {
      const snapshot = await backendManager.repairInstallation();
      vscode.window.showInformationMessage(
        `Repaired and started AI Terminal Engine on ${snapshot.baseUrl}.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      vscode.window.showErrorMessage(`Repair failed: ${msg}`);
    }
  });

  register("aiTerminalAssistant.uninstallEngine", async () => {
    if (!backendManager) {
      return;
    }
    const confirm = await vscode.window.showWarningMessage(
      "Stop and remove the locally installed AI Terminal Engine binary?",
      { modal: true },
      "Uninstall"
    );
    if (confirm !== "Uninstall") {
      return;
    }
    await backendManager.uninstallBackend();
    vscode.window.showInformationMessage("Local AI Terminal Engine removed.");
  });
}
