import { useContext } from "react";
import {
  BackendStatusContext,
  type BackendStatusContextValue,
} from "./backendStatusContext";

export function useBackendStatus(): BackendStatusContextValue {
  const ctx = useContext(BackendStatusContext);
  if (!ctx) {
    throw new Error("useBackendStatus must be used inside BackendStatusProvider.");
  }
  return ctx;
}
