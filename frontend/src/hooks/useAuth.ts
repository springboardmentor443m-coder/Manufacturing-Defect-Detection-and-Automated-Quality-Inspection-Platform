import { useContext } from "react";
import { AuthContext, type AuthContextValue } from "./authContext";

const FALLBACK_AUTH: AuthContextValue = {
  status: "unauthenticated",
  isAuthenticated: false,
  user: null,
  sessionExpiresAt: null,
  rememberMe: false,
  sessionMessage: null,
  clearSessionMessage: () => {},
  login: async () => {
    throw new Error("AuthProvider is not mounted.");
  },
  register: async () => {
    throw new Error("AuthProvider is not mounted.");
  },
  logout: async () => {},
  restoreSession: async () => {},
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  return ctx ?? FALLBACK_AUTH;
}
