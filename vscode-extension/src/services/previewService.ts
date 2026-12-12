import { ApiClient } from "../api/apiClient";
import { ExecutionPreviewResponse } from "../api/types";
import { ProjectService } from "./projectService";

export class PreviewService {
  private readonly apiClient: ApiClient;
  private readonly projectService: ProjectService;
  private currentPreview: ExecutionPreviewResponse | null = null;

  constructor(apiClient: ApiClient, projectService: ProjectService) {
    this.apiClient = apiClient;
    this.projectService = projectService;
  }

  async createPreview(
    userRequest: string,
    selectedCommandIndex = 0
  ): Promise<ExecutionPreviewResponse> {
    const projectPath = await this.projectService.resolveWorkspaceFolderPath();
    if (!projectPath) {
      throw new Error("No workspace folder is open. Open a project folder first.");
    }
    const preview = await this.apiClient.createPreview(
      userRequest,
      projectPath,
      selectedCommandIndex
    );
    this.currentPreview = preview;
    return preview;
  }

  async refreshPreview(): Promise<ExecutionPreviewResponse | null> {
    if (!this.currentPreview) {
      return null;
    }
    const updated = await this.apiClient.getPreview(this.currentPreview.preview_id);
    this.currentPreview = updated;
    return updated;
  }

  async cancelCurrentPreview(): Promise<ExecutionPreviewResponse | null> {
    if (!this.currentPreview) {
      return null;
    }
    const cancelled = await this.apiClient.cancelPreview(this.currentPreview.preview_id);
    this.currentPreview = cancelled;
    return cancelled;
  }

  getCurrentPreview(): ExecutionPreviewResponse | null {
    return this.currentPreview;
  }

  clear(): void {
    this.currentPreview = null;
  }
}
