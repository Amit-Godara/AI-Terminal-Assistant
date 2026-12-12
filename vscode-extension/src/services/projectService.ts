import * as vscode from "vscode";
import { ApiClient } from "../api/apiClient";
import { ProjectAnalysisResult, ProjectDetectionResult } from "../api/types";

export class ProjectService {
  private readonly apiClient: ApiClient;
  private selectedWorkspacePath: string | undefined;
  private lastDetection: ProjectDetectionResult | null = null;
  private lastAnalysis: ProjectAnalysisResult | null = null;

  constructor(apiClient: ApiClient) {
    this.apiClient = apiClient;
  }

  async resolveWorkspaceFolderPath(forcePick = false): Promise<string | undefined> {
    const folders = vscode.workspace.workspaceFolders;
    if (!folders || folders.length === 0) {
      return undefined;
    }

    if (folders.length === 1) {
      this.selectedWorkspacePath = folders[0].uri.fsPath;
      return this.selectedWorkspacePath;
    }

    if (!forcePick && this.selectedWorkspacePath) {
      return this.selectedWorkspacePath;
    }

    const picked = await vscode.window.showWorkspaceFolderPick({
      placeHolder: "Select a workspace folder for AI Terminal Assistant",
    });
    if (!picked) {
      return undefined;
    }
    this.selectedWorkspacePath = picked.uri.fsPath;
    return this.selectedWorkspacePath;
  }

  getActiveProjectPath(): string | undefined {
    return this.selectedWorkspacePath;
  }

  getLastDetection(): ProjectDetectionResult | null {
    return this.lastDetection;
  }

  getLastAnalysis(): ProjectAnalysisResult | null {
    return this.lastAnalysis;
  }

  clearState(): void {
    this.lastDetection = null;
    this.lastAnalysis = null;
  }

  async detect(projectPath?: string): Promise<ProjectDetectionResult> {
    const target = projectPath || (await this.resolveWorkspaceFolderPath());
    if (!target) {
      throw new Error("No workspace folder is open. Open a project folder first.");
    }
    this.selectedWorkspacePath = target;
    const result = await this.apiClient.detectProject(target);
    this.lastDetection = result;
    return result;
  }

  async analyze(projectPath?: string): Promise<ProjectAnalysisResult> {
    const target = projectPath || (await this.resolveWorkspaceFolderPath());
    if (!target) {
      throw new Error("No workspace folder is open. Open a project folder first.");
    }
    this.selectedWorkspacePath = target;
    await this.apiClient.switchProject(target);
    const result = await this.apiClient.analyzeProject(target);
    this.lastAnalysis = result;
    this.lastDetection = result.detection_result;
    return result;
  }
}
