import { createContext } from "react";
import { ApiError } from "../services/apiClient";
import type { ModelsCatalogResponse } from "../types/api";

export interface BackendStatusContextValue {
  catalog: ModelsCatalogResponse | null;
  connected: boolean;
  checking: boolean;
  error: ApiError | Error | null;
  lastCheckedAt: string | null;
  refresh: () => void;
}

export const BackendStatusContext =
  createContext<BackendStatusContextValue | null>(null);
