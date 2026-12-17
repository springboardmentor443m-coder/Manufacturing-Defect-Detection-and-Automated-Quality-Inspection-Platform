import type {
  AuthSessionResponse,
  LoginInput,
  LogoutResponse,
  RegisterInput,
} from "../types/auth";
import { ApiClient, defaultApiClient } from "./apiClient";

export class AuthService {
  constructor(private readonly client: ApiClient = defaultApiClient) {}

  async getCurrentSession(signal?: AbortSignal): Promise<AuthSessionResponse> {
    const session = await this.client.getJson<AuthSessionResponse>("/auth/me", {
      signal,
      skipUnauthorizedHook: true,
    });
    this.client.setCsrfToken(session.csrf_token);
    return session;
  }

  async login(input: LoginInput, signal?: AbortSignal): Promise<AuthSessionResponse> {
    const session = await this.client.postJson<AuthSessionResponse>("/auth/login", input, {
      signal,
      skipUnauthorizedHook: true,
    });
    this.client.setCsrfToken(session.csrf_token);
    return session;
  }

  async register(
    input: RegisterInput,
    signal?: AbortSignal
  ): Promise<AuthSessionResponse> {
    const session = await this.client.postJson<AuthSessionResponse>(
      "/auth/register",
      input,
      {
        signal,
        skipUnauthorizedHook: true,
      }
    );
    this.client.setCsrfToken(session.csrf_token);
    return session;
  }

  async logout(): Promise<LogoutResponse> {
    try {
      return await this.client.postJson<LogoutResponse>("/auth/logout", undefined, {
        skipUnauthorizedHook: true,
      });
    } finally {
      this.client.clearCsrfToken();
    }
  }

  async forgotPassword(email: string, signal?: AbortSignal): Promise<unknown> {
    return this.client.postJson(
      "/auth/forgot-password",
      { email },
      { signal, skipUnauthorizedHook: true }
    );
  }
}

export const authService = new AuthService();
