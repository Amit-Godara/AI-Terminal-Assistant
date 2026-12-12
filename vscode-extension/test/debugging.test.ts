import * as assert from "node:assert/strict";
import Module = require("node:module");
import { describe, it, beforeEach } from "node:test";

const registeredCommands = new Map<string, (...args: unknown[]) => unknown>();
let mockSelectionText = "";
let mockInputValue: string | undefined;
const infoMessages: string[] = [];

const vscodeMock = {
  TreeItem: class {
    label: string;
    collapsibleState: number;
    constructor(label: string, collapsibleState = 0) {
      this.label = label;
      this.collapsibleState = collapsibleState;
    }
  },
  TreeItemCollapsibleState: { None: 0, Collapsed: 1, Expanded: 2 },
  ThemeIcon: class {
    id: string;
    constructor(id: string) {
      this.id = id;
    }
  },
  EventEmitter: class {
    event = () => ({ dispose() {} });
    fire() {}
  },
  commands: {
    registerCommand(id: string, handler: (...args: unknown[]) => unknown) {
      registeredCommands.set(id, handler);
      return { dispose() {} };
    },
    async executeCommand(id: string, ...args: unknown[]) {
      const fn = registeredCommands.get(id);
      return fn ? fn(...args) : undefined;
    },
  },
  workspace: {
    workspaceFolders: [{ uri: { fsPath: "D:\\Projects\\DemoApp" }, name: "DemoApp" }],
    getConfiguration: () => ({ get: <T>(_k: string, d: T): T => d }),
  },
  window: {
    registerTreeDataProvider: () => ({ dispose() {} }),
    registerWebviewViewProvider: () => ({ dispose() {} }),
    showInformationMessage: async (msg: string) => {
      infoMessages.push(msg);
    },
    showWarningMessage: async () => undefined,
    showErrorMessage: async () => undefined,
    showInputBox: async () => mockInputValue,
    get activeTextEditor() {
      if (!mockSelectionText) {
        return undefined;
      }
      return {
        selection: { isEmpty: false },
        document: { getText: () => mockSelectionText },
      };
    },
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
import { activate } from "../src/extension";
import { SessionService } from "../src/services/sessionService";

describe("Phase 17 VS Code Debugging Integration", () => {
  beforeEach(() => {
    registeredCommands.clear();
    mockSelectionText = "";
    mockInputValue = undefined;
    infoMessages.length = 0;
  });

  it("registers all 3 debugging commands on activation", () => {
    const store = new Map<string, string>();
    const context = {
      secrets: { get: async (k: string) => store.get(k), store: async (k: string, v: string) => store.set(k, v), delete: async (k: string) => store.delete(k) },
      subscriptions: [],
    } as unknown as import("vscode").ExtensionContext;

    activate(context);
    assert.ok(registeredCommands.has("aiTerminalAssistant.diagnoseError"));
    assert.ok(registeredCommands.has("aiTerminalAssistant.explainSelectedError"));
    assert.ok(registeredCommands.has("aiTerminalAssistant.viewDiagnosticReport"));
  });

  it("submits diagnostic requests via ApiClient without executing anything", async () => {
    const store = new Map<string, string>([["aiTerminalAssistant.sessionToken", "tok-123"]]);
    const session = new SessionService({
      get: async (k: string) => store.get(k),
      store: async (k: string, v: string) => store.set(k, v),
      delete: async (k: string) => store.delete(k),
    } as unknown as import("vscode").SecretStorage);

    const mockFetch = (async (url: string) => {
      if (url.endsWith("/api/v1/debugging/analyze")) {
        return new Response(
          JSON.stringify({
            diagnostic_id: "diag-1",
            created_at: "2026-11-26T00:00:00",
            project_root: "D:\\Projects\\DemoApp",
            project_name: "DemoApp",
            classification: { ecosystem: "Python", category: "MISSING_DEPENDENCY", error_type: "ModuleNotFoundError", confidence: 0.95, is_known: true },
            error_context: { ecosystem: "Python", file_paths: ["app.py"], line_numbers: [1], error_message: "ModuleNotFoundError: No module named 'fastapi'", missing_symbol_or_module: "fastapi", was_truncated: false },
            evidence: [],
            hypotheses: [{ rank: 1, category: "MISSING_OR_UNINSTALLED_DEPENDENCY", description: "FastAPI missing", supporting_evidence: [], contradicting_or_missing_evidence: [], confidence: 0.86, verification_step: "Check requirements.txt", is_inferred: true }],
            recommendations: [],
            warnings: [],
            limitations: [],
            is_analysis_only: true,
          }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ diagnostic_id: "diag-1" }), { status: 200 });
    }) as typeof fetch;

    const client = new ApiClient("http://127.0.0.1:8765", 5000, session, mockFetch);
    const report = await client.diagnoseError("ModuleNotFoundError: No module named 'fastapi'", "D:\\Projects\\DemoApp");
    assert.equal(report.is_analysis_only, true);
    assert.equal(report.classification.ecosystem, "Python");
    assert.equal(report.hypotheses[0].description, "FastAPI missing");

    const fetched = await client.getDiagnosticReport("diag-1");
    assert.equal(fetched.diagnostic_id, "diag-1");
  });
});
