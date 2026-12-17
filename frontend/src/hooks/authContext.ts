import { createContext } from "react";
import type { LoginInput, RegisterInput, UserProfile } from "../types/auth";

export type AuthStatus = "loading" | "authenticated" | "unauthenticated";

export interface AuthContextValue {
  status: AuthStatus;
  isAuthenticated: boolean;
  user: UserProfile | null;
  sessionExpiresAt: string | null;
  rememberMe: boolean;
  sessionMessage: string | null;
  clearSessionMessage: () => void;
  login: (input: LoginInput) => Promise<void>;
  register: (input: RegisterInput) => Promise<void>;
  logout: () => Promise<void>;
  restoreSession: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);
