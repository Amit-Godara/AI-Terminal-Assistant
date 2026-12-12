import type * as vscode from "vscode";

const SESSION_TOKEN_KEY = "aiTerminalAssistant.sessionToken";

export class SessionService {
  private readonly secrets: vscode.SecretStorage;

  constructor(secrets: vscode.SecretStorage) {
    this.secrets = secrets;
  }

  async getToken(): Promise<string | undefined> {
    const token = await this.secrets.get(SESSION_TOKEN_KEY);
    return token && token.trim().length > 0 ? token.trim() : undefined;
  }

  async setToken(token: string): Promise<void> {
    const cleaned = (token || "").trim();
    if (!cleaned) {
      throw new Error("Session token cannot be empty.");
    }
    await this.secrets.store(SESSION_TOKEN_KEY, cleaned);
  }

  async clearToken(): Promise<void> {
    await this.secrets.delete(SESSION_TOKEN_KEY);
  }

  async hasToken(): Promise<boolean> {
    const token = await this.getToken();
    return Boolean(token);
  }
}
