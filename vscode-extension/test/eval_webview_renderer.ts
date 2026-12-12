import * as fs from "node:fs";
import Module = require("node:module");

const vscodeMock = {
  TreeItem: class { constructor(public label: string, public collapsibleState = 0) {} },
  TreeItemCollapsibleState: { None: 0, Collapsed: 1, Expanded: 2 },
  ThemeIcon: class { constructor(public id: string) {} },
  EventEmitter: class { event = () => ({ dispose() {} }); fire() {} },
  commands: { registerCommand: () => ({ dispose() {} }), executeCommand: async () => undefined },
  workspace: { workspaceFolders: [], getConfiguration: () => ({ get: <T>(_k: string, d: T): T => d }) },
  window: {
    registerTreeDataProvider: () => ({ dispose() {} }),
    registerWebviewViewProvider: () => ({ dispose() {} }),
    showInformationMessage: async () => undefined,
    showWarningMessage: async () => undefined,
    showErrorMessage: async () => undefined,
  },
  env: { clipboard: { writeText: async () => {} } },
};

const origRequire = Module.prototype.require;
Module.prototype.require = function (this: unknown, id: string, ...rest: unknown[]) {
  if (id === "vscode") {
    return vscodeMock;
  }
  return origRequire.apply(this, [id, ...rest] as [string]);
};

import { ApiClient } from "../src/api/apiClient";
import { RecommendationResponse } from "../src/api/types";
import { RecommendationViewProvider } from "../src/providers/recommendationViewProvider";
import { PreviewService } from "../src/services/previewService";
import { ProjectService } from "../src/services/projectService";
import { RecommendationService } from "../src/services/recommendationService";
import { SessionService } from "../src/services/sessionService";

function escapeHtml(str: string): string {
  return (str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function main() {
  const inputPath = process.argv[2];
  const items = JSON.parse(fs.readFileSync(inputPath, "utf-8")) as RecommendationResponse[];

  const secrets = {
    get: async () => "eval-token",
    store: async () => {},
    delete: async () => {},
    onDidChange: () => ({ dispose() {} }),
  } as unknown as import("vscode").SecretStorage;

  let currentRec: RecommendationResponse | null = null;
  const mockFetch = (async () => new Response(JSON.stringify(currentRec), { status: 200 })) as typeof fetch;
  const session = new SessionService(secrets);
  const client = new ApiClient("http://127.0.0.1:8765", 5000, session, mockFetch);
  const projSvc = new ProjectService(client);
  (projSvc as unknown as { resolveWorkspaceFolderPath: () => Promise<string> }).resolveWorkspaceFolderPath = async () => "D:\\EvalProj";
  const recSvc = new RecommendationService(client, projSvc);
  const prevSvc = new PreviewService(client, projSvc);
  const provider = new RecommendationViewProvider(projSvc, recSvc, prevSvc);

  const fakeView = {
    webview: { options: {}, html: "", onDidReceiveMessage: () => ({ dispose() {} }) },
  } as unknown as import("vscode").WebviewView;
  provider.resolveWebviewView(fakeView);

  let renderedOk = 0;
  let reqDisplayed = 0;
  let intentDisplayed = 0;
  let cmdOrFallbackDisplayed = 0;
  let osShellDisplayed = 0;
  let riskConfDisplayed = 0;
  let approvalDisplayed = 0;

  for (const rec of items) {
    currentRec = rec;
    await recSvc.getRecommendation(rec.user_request);
    provider.render();
    const html = fakeView.webview.html;
    if (html && html.includes("<!DOCTYPE html>")) {
      renderedOk++;
    }
    if (html.includes(escapeHtml(rec.user_request))) {
      reqDisplayed++;
    }
    if (html.includes(escapeHtml(rec.detected_task))) {
      intentDisplayed++;
    }
    const primary = rec.recommended_commands?.[0];
    if (primary && !rec.requires_clarification && rec.detected_task !== "UNKNOWN_PROJECT_TASK") {
      if (html.includes(escapeHtml(primary.command))) {
        cmdOrFallbackDisplayed++;
      }
      if (html.includes("Preview Only")) {
        approvalDisplayed++;
      }
    } else {
      if (html.includes("Clarification Needed") || html.includes("No Reliable Command Found")) {
        cmdOrFallbackDisplayed++;
        approvalDisplayed++;
      }
    }
    if (html.includes(escapeHtml(`${rec.target_os || "Windows"} / ${rec.target_shell || "powershell"}`))) {
      osShellDisplayed++;
    }
    if (html.includes(escapeHtml(rec.risk_level)) && html.includes(`${Math.round(rec.confidence * 100)}%`)) {
      riskConfDisplayed++;
    }
  }

  console.log(
    JSON.stringify({
      total: items.length,
      rendered_ok: renderedOk,
      request_displayed: reqDisplayed,
      intent_displayed: intentDisplayed,
      command_or_fallback_displayed: cmdOrFallbackDisplayed,
      os_shell_displayed: osShellDisplayed,
      risk_conf_displayed: riskConfDisplayed,
      approval_displayed: approvalDisplayed,
    })
  );
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
