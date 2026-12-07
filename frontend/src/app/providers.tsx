import { useCallback, useEffect, useState, type ReactNode } from "react";
import { BackendStatusContext } from "../hooks/backendStatusContext";
import { ApiError } from "../services/apiClient";
import { modelService } from "../services/modelService";
import type { ModelsCatalogResponse } from "../types/api";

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
