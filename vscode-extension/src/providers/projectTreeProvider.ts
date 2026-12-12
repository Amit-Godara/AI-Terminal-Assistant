import * as vscode from "vscode";
import { ProjectService } from "../services/projectService";

export class ProjectTreeItem extends vscode.TreeItem {
  public readonly children?: ProjectTreeItem[];

  constructor(
    label: string,
    collapsibleState: vscode.TreeItemCollapsibleState = vscode.TreeItemCollapsibleState.None,
    description?: string,
    children?: ProjectTreeItem[],
    iconId?: string
  ) {
    super(label, collapsibleState);
    this.description = description;
    this.children = children;
    if (iconId) {
      this.iconPath = new vscode.ThemeIcon(iconId);
    }
  }
}

export class ProjectTreeProvider implements vscode.TreeDataProvider<ProjectTreeItem> {
  private readonly _onDidChangeTreeData = new vscode.EventEmitter<ProjectTreeItem | undefined | void>();
  public readonly onDidChangeTreeData = this._onDidChangeTreeData.event;
  private readonly projectService: ProjectService;

  constructor(projectService: ProjectService) {
    this.projectService = projectService;
  }

  refresh(): void {
    this._onDidChangeTreeData.fire();
  }

  getTreeItem(element: ProjectTreeItem): vscode.TreeItem {
    return element;
  }

  getChildren(element?: ProjectTreeItem): ProjectTreeItem[] {
    if (element) {
      return element.children || [];
    }

    const detection = this.projectService.getLastDetection();
    const analysis = this.projectService.getLastAnalysis();

    if (!detection) {
      return [
        new ProjectTreeItem(
          "No project analyzed yet",
          vscode.TreeItemCollapsibleState.None,
          "Run 'AI Terminal: Analyze Project'",
          undefined,
          "info"
        ),
      ];
    }

    const items: ProjectTreeItem[] = [];

    items.push(
      new ProjectTreeItem(
        "Project Root",
        vscode.TreeItemCollapsibleState.None,
        analysis?.project_name || detection.project_root,
        undefined,
        "folder"
      )
    );

    if (detection.detected_languages.length > 0) {
      items.push(
        new ProjectTreeItem(
          "Languages",
          vscode.TreeItemCollapsibleState.Expanded,
          `${detection.detected_languages.length}`,
          detection.detected_languages.map((l) => new ProjectTreeItem(l, vscode.TreeItemCollapsibleState.None, undefined, undefined, "code")),
          "symbol-keyword"
        )
      );
    }

    if (detection.frameworks.length > 0) {
      items.push(
        new ProjectTreeItem(
          "Frameworks",
          vscode.TreeItemCollapsibleState.Expanded,
          `${detection.frameworks.length}`,
          detection.frameworks.map((f) => new ProjectTreeItem(f, vscode.TreeItemCollapsibleState.None, undefined, undefined, "layers")),
          "extensions"
        )
      );
    }

    const tooling = [...detection.package_managers, ...detection.build_tools];
    if (tooling.length > 0) {
      items.push(
        new ProjectTreeItem(
          "Tooling & Package Managers",
          vscode.TreeItemCollapsibleState.Collapsed,
          `${tooling.length}`,
          tooling.map((t) => new ProjectTreeItem(t, vscode.TreeItemCollapsibleState.None, undefined, undefined, "tools")),
          "wrench"
        )
      );
    }

    if (analysis && analysis.entry_points.length > 0) {
      items.push(
        new ProjectTreeItem(
          "Entry Points",
          vscode.TreeItemCollapsibleState.Collapsed,
          `${analysis.entry_points.length}`,
          analysis.entry_points.map((ep) => new ProjectTreeItem(ep, vscode.TreeItemCollapsibleState.None, undefined, undefined, "file-code")),
          "play"
        )
      );
    }

    const warnings = [...(detection.detection_warnings || []), ...(analysis?.analysis_warnings || [])];
    if (warnings.length > 0) {
      items.push(
        new ProjectTreeItem(
          "Warnings",
          vscode.TreeItemCollapsibleState.Collapsed,
          `${warnings.length}`,
          warnings.map((w) => new ProjectTreeItem(w, vscode.TreeItemCollapsibleState.None, undefined, undefined, "warning")),
          "warning"
        )
      );
    }

    return items;
  }
}
