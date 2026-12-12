import { ApiClient } from "../api/apiClient";
import { RecommendationResponse } from "../api/types";
import { ProjectService } from "./projectService";

export class RecommendationService {
  private readonly apiClient: ApiClient;
  private readonly projectService: ProjectService;
  private lastRecommendation: RecommendationResponse | null = null;

  constructor(apiClient: ApiClient, projectService: ProjectService) {
    this.apiClient = apiClient;
    this.projectService = projectService;
  }

  async getRecommendation(userRequest: string): Promise<RecommendationResponse> {
    const cleaned = (userRequest || "").trim();
    if (!cleaned) {
      throw new Error("Please enter a natural-language request.");
    }
    const projectPath = await this.projectService.resolveWorkspaceFolderPath();
    if (!projectPath) {
      throw new Error("No workspace folder is open. Open a project folder first.");
    }
    const rec = await this.apiClient.getRecommendations(cleaned, projectPath);
    this.lastRecommendation = rec;
    return rec;
  }

  getLastRecommendation(): RecommendationResponse | null {
    return this.lastRecommendation;
  }

  clear(): void {
    this.lastRecommendation = null;
  }
}
