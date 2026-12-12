import { validateLocalApiUrl } from "../utils/urlValidator";
import { SessionService } from "../services/sessionService";
import {
  CurrentProjectResponse,
  DebuggingReport,
  ExecutionPreviewResponse,
  HealthResponse,
  ProjectAnalysisResult,
  ProjectDetectionResult,
  RecommendationResponse,
} from "./types";

export class ApiClientError extends Error {
  public readonly statusCode?: number;
  public readonly code: string;

  constructor(message: string, code: string, statusCode?: number) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.statusCode = statusCode;
  }
}

export type FetchLike = typeof fetch;

export class ApiClient {
  private baseUrl: string;
  private timeoutMs: number;
  private readonly sessionService: SessionService;
  private readonly fetchFn: FetchLike;

  constructor(
    baseUrl: string,
    timeoutMs: number,
    sessionService: SessionService,
    fetchFn: FetchLike = fetch
  ) {
    this.baseUrl = validateLocalApiUrl(baseUrl);
    this.timeoutMs = Math.max(1000, timeoutMs);
    this.sessionService = sessionService;
    this.fetchFn = fetchFn;
  }

  updateConfig(baseUrl: string, timeoutMs: number): void {
    this.baseUrl = validateLocalApiUrl(baseUrl);
    this.timeoutMs = Math.max(1000, timeoutMs);
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  private async request<T>(
    method: "GET" | "POST",
    path: string,
    body?: Record<string, unknown>,
    requiresAuth = true
  ): Promise<T> {
    const headers: Record<string, string> = {
      Accept: "application/json",
    };

    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }

    if (requiresAuth) {
      const token = await this.sessionService.getToken();
      if (!token) {
        throw new ApiClientError(
          "No session token configured. Run 'AI Terminal: Connect to Local Service' first.",
          "NO_TOKEN",
          401
        );
      }
      headers["X-Session-Token"] = token;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await this.fetchFn(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });

      const text = await response.text();
      let parsed: unknown = null;
      if (text) {
        try {
          parsed = JSON.parse(text);
        } catch {
          throw new ApiClientError(
            "Received invalid JSON response from local API service.",
            "INVALID_JSON",
            response.status
          );
        }
      }

      if (!response.ok) {
        const detail =
          parsed && typeof parsed === "object" && "detail" in parsed
            ? String((parsed as { detail: unknown }).detail)
            : `HTTP ${response.status}`;

        if (response.status === 401) {
          throw new ApiClientError(
            "Authentication failed (invalid or expired session token). Reconnect with a valid X-Session-Token.",
            "UNAUTHORIZED",
            401
          );
        }
        if (response.status === 403) {
          throw new ApiClientError(`Access forbidden: ${detail}`, "FORBIDDEN", 403);
        }
        if (response.status === 404) {
          throw new ApiClientError(`Resource not found: ${detail}`, "NOT_FOUND", 404);
        }
        throw new ApiClientError(detail, "HTTP_ERROR", response.status);
      }

      return parsed as T;
    } catch (err) {
      if (err instanceof ApiClientError) {
        throw err;
      }
      if (err instanceof Error && err.name === "AbortError") {
        throw new ApiClientError(
          `Request timed out after ${this.timeoutMs}ms.`,
          "TIMEOUT"
        );
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("ECONNREFUSED") || msg.includes("fetch failed")) {
        throw new ApiClientError(
          `Cannot reach local API at ${this.baseUrl}. Start it with: python app.py --api --port 8765`,
          "CONNECTION_REFUSED"
        );
      }
      throw new ApiClientError(`Network error: ${msg}`, "NETWORK_ERROR");
    } finally {
      clearTimeout(timer);
    }
  }

  async checkHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/api/v1/health", undefined, false);
  }

  async detectProject(projectPath: string): Promise<ProjectDetectionResult> {
    return this.request<ProjectDetectionResult>("POST", "/api/v1/projects/detect", {
      project_path: projectPath,
    });
  }

  async analyzeProject(projectPath: string): Promise<ProjectAnalysisResult> {
    return this.request<ProjectAnalysisResult>("POST", "/api/v1/projects/analyze", {
      project_path: projectPath,
    });
  }

  async getCurrentProject(): Promise<CurrentProjectResponse> {
    return this.request<CurrentProjectResponse>("GET", "/api/v1/projects/current");
  }

  async switchProject(projectPath: string): Promise<{ switched: boolean; project_root: string; project_name: string | null }> {
    return this.request("POST", "/api/v1/projects/switch", {
      project_path: projectPath,
    });
  }

  async getRecommendations(
    userRequest: string,
    projectPath?: string
  ): Promise<RecommendationResponse> {
    const payload: Record<string, unknown> = { user_request: userRequest };
    if (projectPath) {
      payload.project_path = projectPath;
    }
    return this.request<RecommendationResponse>("POST", "/api/v1/recommendations", payload);
  }

  async createPreview(
    userRequest: string,
    projectPath?: string,
    selectedCommandIndex = 0
  ): Promise<ExecutionPreviewResponse> {
    const payload: Record<string, unknown> = {
      user_request: userRequest,
      selected_command_index: selectedCommandIndex,
    };
    if (projectPath) {
      payload.project_path = projectPath;
    }
    return this.request<ExecutionPreviewResponse>("POST", "/api/v1/execution/preview", payload);
  }

  async getPreview(previewId: string): Promise<ExecutionPreviewResponse> {
    return this.request<ExecutionPreviewResponse>(
      "GET",
      `/api/v1/execution/${encodeURIComponent(previewId)}`
    );
  }

  async cancelPreview(previewId: string): Promise<ExecutionPreviewResponse> {
    return this.request<ExecutionPreviewResponse>(
      "POST",
      `/api/v1/execution/${encodeURIComponent(previewId)}/cancel`,
      {}
    );
  }

  async diagnoseError(
    errorText: string,
    projectPath?: string,
    commandContext?: string
  ): Promise<DebuggingReport> {
    const payload: Record<string, unknown> = { error_text: errorText };
    if (projectPath) {
      payload.project_path = projectPath;
    }
    if (commandContext) {
      payload.command_context = commandContext;
    }
    return this.request<DebuggingReport>("POST", "/api/v1/debugging/analyze", payload);
  }

  async getDiagnosticReport(diagnosticId: string): Promise<DebuggingReport> {
    return this.request<DebuggingReport>(
      "GET",
      `/api/v1/debugging/${encodeURIComponent(diagnosticId)}`
    );
  }
}
