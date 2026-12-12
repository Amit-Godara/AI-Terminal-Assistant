import * as crypto from "crypto";
import * as vscode from "vscode";
import { DebuggingReport, ExecutionPreviewResponse, RecommendationResponse } from "../api/types";
import { PreviewService } from "../services/previewService";
import { ProjectService } from "../services/projectService";
import { RecommendationService } from "../services/recommendationService";

export class RecommendationViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "aiTerminalAssistant.copilotView";

  private view?: vscode.WebviewView;
  private isConnected = false;
  private statusMessage = "Disconnected. Connect to http://127.0.0.1:8765";
  private errorMessage: string | null = null;
  private isLoading = false;
  private lastDiagnosticReport: DebuggingReport | null = null;

  constructor(
    private readonly projectService: ProjectService,
    private readonly recommendationService: RecommendationService,
    private readonly previewService: PreviewService
  ) {}

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
    };

    webviewView.webview.onDidReceiveMessage(async (msg: { type: string; payload?: string }) => {
      switch (msg.type) {
        case "connect":
          await vscode.commands.executeCommand("aiTerminalAssistant.connect");
          break;
        case "refresh":
          await vscode.commands.executeCommand("aiTerminalAssistant.refreshProject");
          break;
        case "ask":
          if (msg.payload) {
            await this.handleAskRequest(msg.payload);
          }
          break;
        case "preview":
          await vscode.commands.executeCommand("aiTerminalAssistant.previewCommand");
          break;
        case "cancelPreview":
          try {
            await this.previewService.cancelCurrentPreview();
            this.render();
          } catch (err) {
            this.setError(err instanceof Error ? err.message : String(err));
          }
          break;
        case "copyCommand":
          if (msg.payload) {
            await vscode.env.clipboard.writeText(msg.payload);
            vscode.window.showInformationMessage(
              "Command copied to clipboard (user-managed command — not executed by the secure execution engine)."
            );
          }
          break;
        case "openCopilot":
          await vscode.commands.executeCommand("aiTerminalAssistant.openTerminalCopilot");
          break;
      }
    });

    this.render();
  }

  private async handleAskRequest(query: string): Promise<void> {
    this.setLoading(true);
    this.errorMessage = null;
    try {
      await this.recommendationService.getRecommendation(query);
      this.previewService.clear();
    } catch (err) {
      this.errorMessage = err instanceof Error ? err.message : String(err);
    } finally {
      this.setLoading(false);
    }
  }

  setConnectionState(connected: boolean, message: string): void {
    this.isConnected = connected;
    this.statusMessage = message;
    this.render();
  }

  setLoading(loading: boolean): void {
    this.isLoading = loading;
    this.render();
  }

  setError(message: string | null): void {
    this.errorMessage = message;
    this.render();
  }

  setDiagnosticReport(report: DebuggingReport | null): void {
    this.lastDiagnosticReport = report;
    this.render();
  }

  getLastDiagnosticReport(): DebuggingReport | null {
    return this.lastDiagnosticReport;
  }

  render(): void {
    if (!this.view) {
      return;
    }
    const nonce = crypto.randomBytes(16).toString("hex");
    const rec = this.recommendationService.getLastRecommendation();
    const preview = this.previewService.getCurrentPreview();
    const detection = this.projectService.getLastDetection();
    const analysis = this.projectService.getLastAnalysis();

    this.view.webview.html = this.buildHtml(nonce, rec, preview, detection?.detected_languages || [], analysis?.project_name || this.projectService.getActiveProjectPath() || "No project");
  }

  private escapeHtml(str: string): string {
    return (str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  private buildHtml(
    nonce: string,
    rec: RecommendationResponse | null,
    preview: ExecutionPreviewResponse | null,
    languages: string[],
    projectLabel: string
  ): string {
    const primary = rec && rec.recommended_commands.length > 0 ? rec.recommended_commands[0] : null;
    const isUnsupportedOrClarify = Boolean(
      rec && (rec.detected_task === "UNKNOWN_PROJECT_TASK" || rec.requires_clarification || !primary)
    );
    const entitiesText =
      rec && rec.extracted_entities && Object.keys(rec.extracted_entities).length > 0
        ? Object.entries(rec.extracted_entities)
            .map(([k, v]) => `${k}=${String(v)}`)
            .join(", ")
        : "(none)";
    const targetPlatform = rec
      ? `${rec.target_os || "Windows"} / ${rec.target_shell || "powershell"}`
      : "Windows / powershell";
    const approvalStatus = rec
      ? rec.execution_allowed
        ? "Execution Allowed"
        : "Preview Only (Execution requires Terminal Copilot human approval)"
      : "";

    const recHtml = rec
      ? isUnsupportedOrClarify
        ? `
      <div class="card">
        <div class="card-header">
          <strong>${this.escapeHtml(rec.requires_clarification ? "Clarification Needed" : "No Reliable Command Found")} (${this.escapeHtml(rec.detected_task)})</strong>
          <span class="badge risk-${this.escapeHtml(rec.risk_level.toLowerCase())}">${this.escapeHtml(rec.risk_level)}</span>
        </div>
        <div class="meta">Request: <em>${this.escapeHtml(rec.user_request)}</em></div>
        <div class="meta">Target OS / Shell: ${this.escapeHtml(targetPlatform)}</div>
        <div class="meta">Confidence: ${Math.round(rec.confidence * 100)}%</div>
        <p>${this.escapeHtml(rec.clarification_question || rec.explanations.join(" ") || "No reliable command suggestion is available for this request.")}</p>
        ${
          rec.warnings.length > 0
            ? `<div class="warn">${rec.warnings.map((w) => `<div>• ${this.escapeHtml(w)}</div>`).join("")}</div>`
            : ""
        }
      </div>`
        : `
      <div class="card">
        <div class="card-header">
          <strong>${this.escapeHtml(rec.detected_task)}</strong>
          <span class="badge risk-${this.escapeHtml(rec.risk_level.toLowerCase())}">${this.escapeHtml(rec.risk_level)}</span>
        </div>
        <div class="meta">Request: <em>${this.escapeHtml(rec.user_request)}</em></div>
        <div class="meta">Confidence: ${Math.round(rec.confidence * 100)}%</div>
        <div class="meta">Target OS / Shell: ${this.escapeHtml(targetPlatform)}</div>
        <div class="meta">Extracted Entities: <code>${this.escapeHtml(entitiesText)}</code></div>
        <div class="meta">Approval Status: ${this.escapeHtml(approvalStatus)}</div>
        <pre class="cmd">${this.escapeHtml(primary!.command)}</pre>
        <div class="meta">Working Dir: <code>${this.escapeHtml(primary!.working_directory)}</code></div>
        <div class="meta">Evidence: ${this.escapeHtml(primary!.evidence_source)} (${this.escapeHtml(primary!.evidence_category)})</div>
        <p>${this.escapeHtml(primary!.explanation)}</p>
        <div class="actions">
          <button data-action="preview">Preview Command</button>
          <button data-action="copy" data-cmd="${this.escapeHtml(primary!.command)}">Copy Command</button>
          <button data-action="openCopilot" class="primary">Open Terminal Copilot</button>
        </div>
        <div class="notice">Copied commands are user-managed and not executed by the secure execution engine.</div>
        ${
          rec.warnings.length > 0
            ? `<div class="warn">${rec.warnings.map((w) => `<div>• ${this.escapeHtml(w)}</div>`).join("")}</div>`
            : ""
        }
      </div>`
      : `<div class="empty">Ask a question about your project (e.g. "How do I run this project?").</div>`;

    const previewHtml = preview
      ? `
      <div class="card preview-card">
        <div class="card-header">
          <strong>Execution Preview</strong>
          <span class="badge">${this.escapeHtml(preview.status)}</span>
        </div>
        <div class="meta">Preview ID: <code>${this.escapeHtml(preview.preview_id)}</code></div>
        <pre class="cmd">${this.escapeHtml(preview.command)}</pre>
        <div class="meta">Args: <code>${this.escapeHtml(preview.arguments.join(" ") || "(none)")}</code></div>
        <div class="meta">Working Dir: <code>${this.escapeHtml(preview.working_directory)}</code></div>
        <div class="meta">Expires: ${this.escapeHtml(preview.expires_at)}</div>
        <div class="meta">HTTP Approval Supported: NO (use Terminal Copilot)</div>
        <div class="actions">
          <button data-action="cancelPreview">Cancel Preview</button>
          <button data-action="openCopilot" class="primary">Approve &amp; Run in Terminal Copilot</button>
        </div>
      </div>`
      : "";

    const diag = this.lastDiagnosticReport;
    const diagHtml = diag
      ? `
      <div class="card">
        <div class="card-header">
          <strong>Diagnosis: ${this.escapeHtml(diag.classification.ecosystem)} / ${this.escapeHtml(diag.classification.error_type)}</strong>
          <span class="badge">${Math.round(diag.classification.confidence * 100)}%</span>
        </div>
        <div class="meta">Category: ${this.escapeHtml(diag.classification.category)} (Analysis Only)</div>
        ${diag.hypotheses.map((h) => `<div class="meta"><strong>#${h.rank} [${Math.round(h.confidence * 100)}%]:</strong> ${this.escapeHtml(h.description)}</div>`).join("")}
        ${diag.evidence.map((e) => `<div class="meta">Evidence (${this.escapeHtml(e.source_file)}): ${this.escapeHtml(e.observed_summary)}</div>`).join("")}
        ${diag.recommendations.map((r) => `
          <div class="meta"><strong>Fix (${this.escapeHtml(r.category)}):</strong> ${this.escapeHtml(r.proposed_solution)}</div>
          ${r.suggested_verification_command ? `<div class="actions"><button data-action="copy" data-cmd="${this.escapeHtml(r.suggested_verification_command)}">Copy Suggested Command</button></div>` : ""}
        `).join("")}
        ${diag.warnings.length > 0 ? `<div class="warn">${diag.warnings.map((w) => `<div>• ${this.escapeHtml(w)}</div>`).join("")}</div>` : ""}
      </div>`
      : "";

    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'nonce-${nonce}'; script-src 'nonce-${nonce}';" />
<style nonce="${nonce}">
  body { font-family: var(--vscode-font-family); color: var(--vscode-foreground); padding: 10px; font-size: 13px; }
  .status { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; padding: 6px 8px; background: var(--vscode-editorWidget-background); border: 1px solid var(--vscode-widget-border); border-radius: 4px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; background: ${this.isConnected ? "#22c55e" : "#ef4444"}; }
  .input-row { display: flex; gap: 6px; margin-bottom: 10px; }
  input { flex: 1; padding: 6px; background: var(--vscode-input-background); color: var(--vscode-input-foreground); border: 1px solid var(--vscode-input-border); border-radius: 3px; }
  button { padding: 5px 10px; cursor: pointer; background: var(--vscode-button-secondaryBackground); color: var(--vscode-button-secondaryForeground); border: none; border-radius: 3px; }
  button.primary { background: var(--vscode-button-background); color: var(--vscode-button-foreground); }
  .card { padding: 10px; margin-bottom: 10px; background: var(--vscode-editorWidget-background); border: 1px solid var(--vscode-widget-border); border-radius: 4px; }
  .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .badge { padding: 2px 6px; border-radius: 3px; font-size: 11px; font-weight: bold; background: var(--vscode-badge-background); color: var(--vscode-badge-foreground); }
  .risk-high { background: #dc2626; color: #fff; }
  .risk-medium { background: #d97706; color: #fff; }
  .risk-low { background: #16a34a; color: #fff; }
  .cmd { padding: 8px; background: var(--vscode-textCodeBlock-background); border-radius: 3px; overflow-x: auto; font-family: var(--vscode-editor-font-family); }
  .meta { font-size: 12px; color: var(--vscode-descriptionForeground); margin-bottom: 4px; }
  .actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .warn { margin-top: 8px; padding: 6px; border-left: 3px solid #d97706; font-size: 12px; }
  .error { margin-bottom: 10px; padding: 8px; border-left: 3px solid #dc2626; background: var(--vscode-inputValidation-errorBackground); font-size: 12px; }
  .notice { margin-top: 6px; font-size: 11px; color: var(--vscode-descriptionForeground); font-style: italic; }
  .empty { color: var(--vscode-descriptionForeground); padding: 12px 4px; }
</style>
</head>
<body>
  <div class="status">
    <div><span class="dot"></span>${this.escapeHtml(this.statusMessage)}</div>
    <button data-action="connect">${this.isConnected ? "Reconnect" : "Connect"}</button>
  </div>
  <div class="meta">Project: <strong>${this.escapeHtml(projectLabel)}</strong> ${languages.length ? `(${this.escapeHtml(languages.join(", "))})` : ""}</div>
  ${this.isLoading ? `<div class="meta">Processing request...</div>` : ""}
  ${this.errorMessage ? `<div class="error">${this.escapeHtml(this.errorMessage)}</div>` : ""}
  <div class="input-row">
    <input id="askInput" type="text" placeholder="Ask about this project..." />
    <button id="askBtn" class="primary">Ask</button>
  </div>
  ${recHtml}
  ${previewHtml}
  ${diagHtml}
  <script nonce="${nonce}">
    const vscode = acquireVsCodeApi();
    const askInput = document.getElementById("askInput");
    const askBtn = document.getElementById("askBtn");
    function sendAsk() {
      const val = askInput.value.trim();
      if (val) { vscode.postMessage({ type: "ask", payload: val }); }
    }
    askBtn.addEventListener("click", sendAsk);
    askInput.addEventListener("keydown", (e) => { if (e.key === "Enter") sendAsk(); });
    document.body.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const action = btn.getAttribute("data-action");
      if (action === "copy") {
        vscode.postMessage({ type: "copyCommand", payload: btn.getAttribute("data-cmd") || "" });
      } else {
        vscode.postMessage({ type: action });
      }
    });
  </script>
</body>
</html>`;
  }
}
