export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  bind_scope: string;
  execution_via_http_allowed: boolean;
}

export interface ProjectDetectionResult {
  project_root: string;
  is_valid_directory: boolean;
  detection_status: string;
  primary_language: string | null;
  detected_languages: string[];
  frameworks: string[];
  build_tools: string[];
  package_managers: string[];
  infrastructure: string[];
  project_markers: string[];
  evidence: Record<string, string[]>;
  detection_warnings: string[];
  is_monorepo: boolean;
  monorepo_type: string | null;
  has_git: boolean;
}

export interface ProjectAnalysisResult {
  project_root: string;
  detection_result: ProjectDetectionResult;
  project_name: string | null;
  project_version: string | null;
  project_description: string | null;
  project_structure: Record<string, unknown>;
  dependencies: string[];
  development_dependencies: string[];
  available_scripts: Record<string, string>;
  entry_points: string[];
  build_configuration: Record<string, unknown>;
  test_configuration: Record<string, unknown>;
  documented_installation_instructions: string | null;
  documented_run_instructions: string | null;
  documented_test_instructions: string | null;
  infrastructure_configuration: Record<string, unknown>;
  analysis_warnings: string[];
  files_analyzed: string[];
  evidence: Record<string, string[]>;
}

export interface RecommendationItemResponse {
  command: string;
  arguments: string[];
  working_directory: string;
  explanation: string;
  evidence_source: string;
  evidence_category: string;
  confidence: number;
  risk_level: string;
  warnings: string[];
}

export interface RecommendationResponse {
  user_request: string;
  detected_task: string;
  project_name: string | null;
  project_root: string;
  recommended_commands: RecommendationItemResponse[];
  alternative_commands: RecommendationItemResponse[];
  explanations: string[];
  evidence_sources: string[];
  confidence: number;
  requires_clarification: boolean;
  clarification_question: string | null;
  risk_level: string;
  extracted_entities?: Record<string, unknown>;
  target_os?: string;
  target_shell?: string;
  execution_eligible: boolean;
  execution_allowed: boolean;
  warnings: string[];
}

export interface ExecutionPreviewResponse {
  preview_id: string;
  preview_hash: string;
  created_at: string;
  expires_at: string;
  user_request: string;
  project_name: string | null;
  authorized_project_root: string;
  command: string;
  executable: string;
  arguments: string[];
  working_directory: string;
  evidence_source: string;
  evidence_category: string;
  risk_level: string;
  expected_operation: string;
  executes_project_code: boolean;
  warnings: string[];
  timeout_seconds: number;
  approval_required: boolean;
  http_approval_supported: boolean;
  status: string;
  is_blocked: boolean;
  block_reason: string | null;
}

export interface CurrentProjectResponse {
  has_active_project: boolean;
  project_root: string | null;
  project_name: string | null;
  detection_result: ProjectDetectionResult | null;
  analysis_result: ProjectAnalysisResult | null;
}

export interface DiagnosticEvidence {
  source_file: string;
  line_or_section: string | null;
  observed_summary: string;
  relationship: string;
  is_observed: boolean;
  limitations: string | null;
}

export interface RootCauseHypothesis {
  rank: number;
  category: string;
  description: string;
  supporting_evidence: string[];
  contradicting_or_missing_evidence: string[];
  confidence: number;
  verification_step: string;
  is_inferred: boolean;
}

export interface FixRecommendation {
  category: string;
  problem: string;
  proposed_solution: string;
  reasoning: string;
  expected_impact: string;
  risk_level: string;
  required_user_action: string;
  execution_supported_by_engine: boolean;
  suggested_verification_command: string | null;
}

export interface DebuggingReport {
  diagnostic_id: string;
  created_at: string;
  project_root: string | null;
  project_name: string | null;
  classification: {
    ecosystem: string;
    category: string;
    error_type: string;
    confidence: number;
    is_known: boolean;
  };
  error_context: {
    ecosystem: string;
    file_paths: string[];
    line_numbers: number[];
    error_message: string;
    missing_symbol_or_module: string | null;
    was_truncated: boolean;
  };
  evidence: DiagnosticEvidence[];
  hypotheses: RootCauseHypothesis[];
  recommendations: FixRecommendation[];
  warnings: string[];
  limitations: string[];
  is_analysis_only: boolean;
}
