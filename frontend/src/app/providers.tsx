import { useCallback, useEffect, useState, type ReactNode } from "react";
import { AuthContext, type AuthStatus } from "../hooks/authContext";
import { BackendStatusContext } from "../hooks/backendStatusContext";
import { ApiError, defaultApiClient } from "../services/apiClient";
import { authService } from "../services/authService";
import { modelService } from "../services/modelService";
import type { ModelsCatalogResponse } from "../types/api";
import type {
  AuthSessionResponse,
  LoginInput,
  RegisterInput,
  UserProfile,
} from "../types/auth";

export interface AuthProviderProps {
  children: ReactNode;
  initialSession?: AuthSessionResponse | null;
  autoRestore?: boolean;
}

export function AuthProvider({
  children,
  initialSession = null,
  autoRestore = true,
}: AuthProviderProps) {
  const [status, setStatus] = useState<AuthStatus>(
    initialSession ? "authenticated" : autoRestore ? "loading" : "unauthenticated"
  );
  const [user, setUser] = useState<UserProfile | null>(initialSession?.user ?? null);
  const [sessionExpiresAt, setSessionExpiresAt] = useState<string | null>(
    initialSession?.expires_at ?? null
  );
  const [rememberMe, setRememberMe] = useState<boolean>(
    Boolean(initialSession?.remember_me)
  );
  const [sessionMessage, setSessionMessage] = useState<string | null>(null);

  const applySession = useCallback((session: AuthSessionResponse) => {
    defaultApiClient.setCsrfToken(session.csrf_token);
    setUser(session.user);
    setSessionExpiresAt(session.expires_at);
    setRememberMe(Boolean(session.remember_me));
    setStatus("authenticated");
    setSessionMessage(null);
  }, []);

  const clearSessionState = useCallback((message?: string) => {
    defaultApiClient.clearCsrfToken();
    setUser(null);
    setSessionExpiresAt(null);
    setRememberMe(false);
    setStatus("unauthenticated");
    if (message) {
      setSessionMessage(message);
    }
  }, []);

  const restoreSession = useCallback(async () => {
    setStatus("loading");
    try {
      const session = await authService.getCurrentSession();
      applySession(session);
    } catch {
      clearSessionState();
    }
  }, [applySession, clearSessionState]);

  useEffect(() => {
    defaultApiClient.setUnauthorizedHandler(() => {
      clearSessionState("Your session expired or was signed out. Please sign in again.");
    });
    return () => {
      defaultApiClient.setUnauthorizedHandler(null);
    };
  }, [clearSessionState]);

  useEffect(() => {
    if (initialSession) {
      defaultApiClient.setCsrfToken(initialSession.csrf_token);
      return;
    }
    if (!autoRestore) {
      return;
    }
    const controller = new AbortController();
    authService
      .getCurrentSession(controller.signal)
      .then((session) => {
        if (!controller.signal.aborted) {
          applySession(session);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          clearSessionState();
        }
      });

    return () => {
      controller.abort();
    };
  }, [autoRestore, applySession, clearSessionState, initialSession]);

  const login = useCallback(
    async (input: LoginInput) => {
      const session = await authService.login(input);
      applySession(session);
    },
    [applySession]
  );

  const register = useCallback(
    async (input: RegisterInput) => {
      const session = await authService.register(input);
      applySession(session);
    },
    [applySession]
  );

  const logout = useCallback(async () => {
    try {
      await authService.logout();
    } catch {
      // Clear local session state even if cookie was already revoked/expired server-side.
    } finally {
      clearSessionState();
    }
  }, [clearSessionState]);

  const clearSessionMessage = useCallback(() => {
    setSessionMessage(null);
  }, []);

  return (
    <AuthContext.Provider
      value={{
        status,
        isAuthenticated: status === "authenticated" && user !== null,
        user,
        sessionExpiresAt,
        rememberMe,
        sessionMessage,
        clearSessionMessage,
        login,
        register,
        logout,
        restoreSession,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export interface BackendStatusProviderProps {
  children: ReactNode;
  initialCatalog?: ModelsCatalogResponse | null;
  autoCheck?: boolean;
}

export function BackendStatusProvider({
  children,
  initialCatalog = null,
  autoCheck = true,
}: BackendStatusProviderProps) {
  const [catalog, setCatalog] = useState<ModelsCatalogResponse | null>(initialCatalog);
  const [connected, setConnected] = useState<boolean>(Boolean(initialCatalog));
  const [checking, setChecking] = useState<boolean>(autoCheck && !initialCatalog);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(
    initialCatalog ? new Date().toISOString() : null
  );
  const [tick, setTick] = useState(0);

  const refresh = useCallback(() => {
    setTick((n) => n + 1);
  }, []);

  useEffect(() => {
    if (!autoCheck && tick === 0) {
      return;
    }
    const controller = new AbortController();
    setChecking(true);

    modelService
      .getCatalog(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setCatalog(res);
          setConnected(true);
          setError(null);
          setLastCheckedAt(new Date().toISOString());
          setChecking(false);
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setConnected(false);
        setError(err instanceof Error ? err : new Error("Backend unreachable."));
        setLastCheckedAt(new Date().toISOString());
        setChecking(false);
      });

    return () => {
      controller.abort();
    };
  }, [autoCheck, tick]);

  return (
    <BackendStatusContext.Provider
      value={{ catalog, connected, checking, error, lastCheckedAt, refresh }}
    >
      {children}
    </BackendStatusContext.Provider>
  );
}
