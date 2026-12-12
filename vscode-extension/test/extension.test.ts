import * as assert from "node:assert/strict";
import * as fs from "node:fs";
import Module = require("node:module");
import * as path from "node:path";
import { describe, it, beforeEach } from "node:test";

// Lightweight vscode mock registered before importing extension modules
const registeredCommands = new Map<string, (...args: unknown[]) => unknown>();
const createdTerminals: Array<{ name: string; cwd?: string; sent: string[] }> = [];
let mockWorkspaceFolders: Array<{ uri: { fsPath: string }; name: string }> = [
  { uri: { fsPath: "D:\\Projects\\DemoApp" }, name: "DemoApp" },
];
let mockPickedFolder: { uri: { fsPath: string }; name: string } | undefined;
let mockInputValue: string | undefined;

const vscodeMock = {
  TreeItem: class {
    label: string;
    collapsibleState: number;
    description?: string;
    iconPath?: unknown;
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
    get workspaceFolders() {
      return mockWorkspaceFolders;
    },
    getConfiguration() {
      return {
        get: <T>(_key: string, defaultVal: T): T => defaultVal,
      };
    },
  },
  window: {
    registerTreeDataProvider: () => ({ dispose() {} }),
    registerWebviewViewProvider: () => ({ dispose() {} }),
    showInformationMessage: async () => undefined,
    showWarningMessage: async () => undefined,
    showErrorMessage: async () => undefined,
    showInputBox: async () => mockInputValue,
    showWorkspaceFolderPick: async () => mockPickedFolder,
    createTerminal: (opts: { name: string; cwd?: string }) => {
      const term = { name: opts.name, cwd: opts.cwd, sent: [] as string[] };
      createdTerminals.push(term);
      return {
        show: () => {},
        sendText: (txt: string) => term.sent.push(txt),
      };
    },
  },
  env: {
    clipboard: {
      writeText: async () => {},
    },
  },
};

const origRequire = Module.prototype.require;
Module.prototype.require = function (this: unknown, id: string, ...rest: unknown[]) {
  if (id === "vscode") {
    return vscodeMock;
  }
  return origRequire.apply(this, [id, ...rest] as [string]);
};

import { ApiClient, ApiClientError } from "../src/api/apiClient";
import { activate } from "../src/extension";
import { RecommendationViewProvider } from "../src/providers/recommendationViewProvider";
import { PreviewService } from "../src/services/previewService";
import { ProjectService } from "../src/services/projectService";
import { RecommendationService } from "../src/services/recommendationService";
import { SessionService } from "../src/services/sessionService";
import { validateLocalApiUrl } from "../src/utils/urlValidator";

function makeMemorySecrets() {
  const store = new Map<string, string>();
  return {
    storeMap: store,
    get: async (k: string) => store.get(k),
    store: async (k: string, v: string) => {
      store.set(k, v);
    },
    delete: async (k: string) => {
      store.delete(k);
    },
    onDidChange: () => ({ dispose() {} }),
  };
}

describe("Phase 16 VS Code Extension", () => {
  beforeEach(() => {
    registeredCommands.clear();
    createdTerminals.length = 0;
    mockWorkspaceFolders = [{ uri: { fsPath: "D:\\Projects\\DemoApp" }, name: "DemoApp" }];
    mockPickedFolder = undefined;
    mockInputValue = undefined;
  });

  it("activates and registers all 10 required commands", () => {
    const secrets = makeMemorySecrets();
    const context = {
      secrets,
      subscriptions: [] as Array<{ dispose(): void }>,
    } as unknown as import("vscode").ExtensionContext;

    activate(context);

    const expected = [
      "aiTerminalAssistant.connect",
      "aiTerminalAssistant.disconnect",
      "aiTerminalAssistant.checkStatus",
      "aiTerminalAssistant.detectProject",
      "aiTerminalAssistant.analyzeProject",
      "aiTerminalAssistant.ask",
      "aiTerminalAssistant.getRecommendation",
      "aiTerminalAssistant.previewCommand",
      "aiTerminalAssistant.openTerminalCopilot",
      "aiTerminalAssistant.refreshProject",
      "aiTerminalAssistant.startEngine",
      "aiTerminalAssistant.stopEngine",
      "aiTerminalAssistant.restartEngine",
      "aiTerminalAssistant.checkEngineStatus",
      "aiTerminalAssistant.viewEngineLogs",
      "aiTerminalAssistant.repairEngine",
      "aiTerminalAssistant.uninstallEngine",
    ];
    for (const cmd of expected) {
      assert.ok(registeredCommands.has(cmd), `Missing command: ${cmd}`);
    }
  });

  it("validates loopback-only URLs and rejects external hosts", () => {
    assert.equal(validateLocalApiUrl("http://127.0.0.1:8765/"), "http://127.0.0.1:8765");
    assert.equal(validateLocalApiUrl("http://localhost:8765"), "http://localhost:8765");
    assert.throws(() => validateLocalApiUrl("http://192.168.1.50:8765"), /Non-loopback/);
    assert.throws(() => validateLocalApiUrl("https://evil.example.com"), /Non-loopback/);
  });

  it("stores and removes session token exclusively in SecretStorage", async () => {
    const secrets = makeMemorySecrets();
    const session = new SessionService(secrets as unknown as import("vscode").SecretStorage);
    await session.setToken("tok-secret-123");
    assert.equal(await session.getToken(), "tok-secret-123");
    assert.equal(await session.hasToken(), true);

    await session.clearToken();
    assert.equal(await session.getToken(), undefined);
    assert.equal(await session.hasToken(), false);
  });

  it("handles API health, invalid token (401), unavailable (ECONNREFUSED), and timeout", async () => {
    const secrets = makeMemorySecrets();
    const session = new SessionService(secrets as unknown as import("vscode").SecretStorage);

    const clientUnauth = new ApiClient("http://127.0.0.1:8765", 5000, session, (async () =>
      new Response(JSON.stringify({ status: "ok", bind_scope: "127.0.0.1", execution_via_http_allowed: false }), {
        status: 200,
      })) as typeof fetch);
    const health = await clientUnauth.checkHealth();
    assert.equal(health.status, "ok");

    await session.setToken("bad-token");
    const client401 = new ApiClient("http://127.0.0.1:8765", 5000, session, (async () =>
      new Response(JSON.stringify({ detail: "Invalid token" }), { status: 401 })) as typeof fetch);
    await assert.rejects(() => client401.getCurrentProject(), (e: ApiClientError) => e.code === "UNAUTHORIZED");

    const clientDown = new ApiClient("http://127.0.0.1:8765", 5000, session, (async () => {
      throw new Error("connect ECONNREFUSED 127.0.0.1:8765");
    }) as typeof fetch);
    await assert.rejects(() => clientDown.checkHealth(), (e: ApiClientError) => e.code === "CONNECTION_REFUSED");

    const clientTimeout = new ApiClient("http://127.0.0.1:8765", 1000, session, (async () => {
      const err = new Error("aborted");
      err.name = "AbortError";
      throw err;
    }) as typeof fetch);
    await assert.rejects(() => clientTimeout.checkHealth(), (e: ApiClientError) => e.code === "TIMEOUT");
  });

  it("supports project detection, analysis, and multi-root workspace selection", async () => {
    const secrets = makeMemorySecrets();
    const session = new SessionService(secrets as unknown as import("vscode").SecretStorage);
    await session.setToken("valid-token");

    const calls: string[] = [];
    const mockFetch = (async (url: string) => {
      calls.push(url);
      if (url.endsWith("/detect")) {
        return new Response(
          JSON.stringify({
            project_root: "D:\\Projects\\Backend",
            is_valid_directory: true,
            detection_status: "SUCCESS",
            detected_languages: ["Python"],
            frameworks: ["FastAPI"],
            build_tools: [],
            package_managers: ["pip"],
            infrastructure: [],
            project_markers: ["requirements.txt"],
            evidence: {},
            detection_warnings: [],
            is_monorepo: false,
            monorepo_type: null,
            has_git: true,
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/switch")) {
        return new Response(JSON.stringify({ switched: true }), { status: 200 });
      }
      return new Response(
        JSON.stringify({
          project_root: "D:\\Projects\\Backend",
          project_name: "Backend",
          dependencies: ["fastapi"],
          entry_points: ["main.py"],
          detection_result: { detected_languages: ["Python"], frameworks: ["FastAPI"], build_tools: [], package_managers: ["pip"], detection_warnings: [] },
          analysis_warnings: [],
        }),
        { status: 200 }
      );
    }) as typeof fetch;

    mockWorkspaceFolders = [
      { uri: { fsPath: "D:\\Projects\\Frontend" }, name: "Frontend" },
      { uri: { fsPath: "D:\\Projects\\Backend" }, name: "Backend" },
    ];
    mockPickedFolder = mockWorkspaceFolders[1];

    const client = new ApiClient("http://127.0.0.1:8765", 5000, session, mockFetch);
    const projectService = new ProjectService(client);
    const det = await projectService.detect();
    assert.equal(det.primary_language ?? det.detected_languages[0], "Python");

    const ana = await projectService.analyze();
    assert.equal(ana.project_name, "Backend");
    assert.ok(calls.some((c) => c.endsWith("/switch")));
  });

  it("handles recommendation requests, preview creation, and preview cancellation without approved=true", async () => {
    const secrets = makeMemorySecrets();
    const session = new SessionService(secrets as unknown as import("vscode").SecretStorage);
    await session.setToken("valid-token");

    const sentBodies: Array<Record<string, unknown>> = [];
    const mockFetch = (async (url: string, init?: RequestInit) => {
      if (init?.body) {
        const parsed = JSON.parse(String(init.body));
        sentBodies.push(parsed);
        assert.equal("approved" in parsed, false, "Extension must never send approved=true");
      }
      if (url.endsWith("/recommendations")) {
        return new Response(
          JSON.stringify({
            user_request: "How do I run tests?",
            detected_task: "RUN_TESTS",
            project_name: "DemoApp",
            project_root: "D:\\Projects\\DemoApp",
            recommended_commands: [
              {
                command: "python -m pytest",
                arguments: ["-m", "pytest"],
                working_directory: "D:\\Projects\\DemoApp",
                explanation: "Run pytest",
                evidence_source: "requirements.txt",
                evidence_category: "CONVENTIONAL",
                confidence: 0.92,
                risk_level: "MEDIUM",
                warnings: [],
              },
            ],
            alternative_commands: [],
            explanations: ["Run pytest"],
            evidence_sources: ["requirements.txt"],
            confidence: 0.92,
            requires_clarification: false,
            clarification_question: null,
            risk_level: "MEDIUM",
            execution_eligible: true,
            execution_allowed: false,
            warnings: [],
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/preview")) {
        return new Response(
          JSON.stringify({
            preview_id: "prev-1",
            preview_hash: "abc",
            created_at: "2026-11-26T00:00:00",
            expires_at: "2026-11-26T00:05:00",
            user_request: "How do I run tests?",
            project_name: "DemoApp",
            authorized_project_root: "D:\\Projects\\DemoApp",
            command: "python -m pytest",
            executable: "python",
            arguments: ["-m", "pytest"],
            working_directory: "D:\\Projects\\DemoApp",
            evidence_source: "requirements.txt",
            evidence_category: "CONVENTIONAL",
            risk_level: "MEDIUM",
            expected_operation: "Run pytest",
            executes_project_code: true,
            warnings: [],
            timeout_seconds: 15,
            approval_required: true,
            http_approval_supported: false,
            status: "PREVIEW_CREATED",
            is_blocked: false,
            block_reason: null,
          }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ preview_id: "prev-1", status: "REJECTED" }), { status: 200 });
    }) as typeof fetch;

    const client = new ApiClient("http://127.0.0.1:8765", 5000, session, mockFetch);
    const projectService = new ProjectService(client);
    const recService = new RecommendationService(client, projectService);
    const prevService = new PreviewService(client, projectService);

    const rec = await recService.getRecommendation("How do I run tests?");
    assert.equal(rec.execution_allowed, false);
    assert.equal(rec.recommended_commands[0].command, "python -m pytest");

    const prev = await prevService.createPreview("How do I run tests?");
    assert.equal(prev.http_approval_supported, false);
    const cancelled = await prevService.cancelCurrentPreview();
    assert.equal(cancelled?.status, "REJECTED");
  });

  it("opens integrated Terminal Copilot without invoking child_process", async () => {
    const secrets = makeMemorySecrets();
    const context = {
      secrets,
      subscriptions: [] as Array<{ dispose(): void }>,
    } as unknown as import("vscode").ExtensionContext;

    activate(context);
    await vscodeMock.commands.executeCommand("aiTerminalAssistant.openTerminalCopilot");
    assert.equal(createdTerminals.length, 1);
    assert.ok(createdTerminals[0].sent[0].includes("app.py --copilot --project"));
  });

  it("restricts child_process exclusively to backendManager.ts with shell: false", () => {
    const srcRoot = path.resolve(__dirname, "..", "..", "src");
    const stack = [srcRoot];
    while (stack.length > 0) {
      const dir = stack.pop()!;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          stack.push(full);
        } else if (entry.name.endsWith(".ts")) {
          const content = fs.readFileSync(full, "utf-8");
          const isBackendManager = full.endsWith(path.join("services", "backendManager.ts"));
          if (!isBackendManager) {
            assert.equal(content.includes("child_process"), false, `Forbidden child_process in ${full}`);
          } else {
            assert.equal(content.includes("shell: false"), true, "backendManager.ts must explicitly enforce shell: false");
            assert.equal(content.includes("shell: true"), false, "backendManager.ts must never use shell: true");
          }
          assert.equal(/\b(exec|execFile|execSync|spawnSync)\b/.test(content), false, `Forbidden exec/spawnSync in ${full}`);
        }
      }
    }
  });

  it("renders full recommendation details and unsupported/clarification states in Webview HTML", async () => {
    const secrets = makeMemorySecrets();
    const session = new SessionService(secrets as unknown as import("vscode").SecretStorage);
    await session.setToken("valid-token");

    let nextResponse: Record<string, unknown> = {
      user_request: "Create a folder named demo",
      detected_task: "CREATE_DIRECTORY",
      project_name: "DemoApp",
      project_root: "D:\\Projects\\DemoApp",
      recommended_commands: [
        {
          command: 'New-Item -ItemType Directory -Name "demo"',
          arguments: ["-ItemType", "Directory", "-Name", "demo"],
          working_directory: "D:\\Projects\\DemoApp",
          explanation: 'Creates a new directory named "demo" in PowerShell.',
          evidence_source: "OS/Shell Policy (Windows / powershell)",
          evidence_category: "CONVENTIONAL",
          confidence: 0.95,
          risk_level: "MEDIUM",
          warnings: [],
        },
      ],
      alternative_commands: [],
      explanations: ['Creates a new directory named "demo".'],
      evidence_sources: ["OS/Shell Policy"],
      confidence: 0.95,
      requires_clarification: false,
      clarification_question: null,
      risk_level: "MEDIUM",
      extracted_entities: { DIRECTORY_NAME: "demo" },
      target_os: "Windows",
      target_shell: "powershell",
      execution_eligible: true,
      execution_allowed: false,
      warnings: [],
    };

    const mockFetch = (async () => new Response(JSON.stringify(nextResponse), { status: 200 })) as typeof fetch;
    const client = new ApiClient("http://127.0.0.1:8765", 5000, session, mockFetch);
    const projSvc = new ProjectService(client);
    const recSvc = new RecommendationService(client, projSvc);
    const prevSvc = new PreviewService(client, projSvc);
    const viewProvider = new RecommendationViewProvider(projSvc, recSvc, prevSvc);

    const fakeWebviewView = {
      webview: {
        options: {},
        html: "",
        onDidReceiveMessage: () => ({ dispose() {} }),
      },
    } as unknown as import("vscode").WebviewView;

    viewProvider.resolveWebviewView(fakeWebviewView);
    await recSvc.getRecommendation("Create a folder named demo");
    viewProvider.render();

    const html = fakeWebviewView.webview.html;
    assert.ok(html.includes("Create a folder named demo"));
    assert.ok(html.includes("CREATE_DIRECTORY"));
    assert.ok(html.includes("DIRECTORY_NAME=demo"));
    assert.ok(html.includes("New-Item -ItemType Directory -Name"));
    assert.ok(html.includes("Windows / powershell"));
    assert.ok(html.includes("MEDIUM"));
    assert.ok(html.includes("95%"));
    assert.ok(html.includes("Preview Only"));

    // Now test UNKNOWN_PROJECT_TASK rendering
    nextResponse = {
      ...nextResponse,
      user_request: "Book me a flight",
      detected_task: "UNKNOWN_PROJECT_TASK",
      recommended_commands: [],
      explanations: ["No reliable command suggestion is available."],
      confidence: 0.1,
      risk_level: "LOW",
    };
    await recSvc.getRecommendation("Book me a flight");
    viewProvider.render();
    assert.ok(fakeWebviewView.webview.html.includes("No Reliable Command Found"));
  });
});
