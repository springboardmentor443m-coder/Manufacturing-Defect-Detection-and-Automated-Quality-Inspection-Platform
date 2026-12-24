import type { InspectionResponse, SessionInspectionEntry } from "../types/api";

/**
 * In-memory, current-tab index of inspections inspected or submitted during this runtime.
 * Never persisted to localStorage/sessionStorage and never contains image bytes or paths.
 */
const MAX_ENTRIES = 25;
let entries: SessionInspectionEntry[] = [];
const listeners = new Set<() => void>();

export function recordSessionInspection(response: InspectionResponse): void {
  const item: SessionInspectionEntry = {
    inspectionId: response.inspection_id,
    category: response.category,
    modelMode: response.model_mode,
    lifecycleStatus: response.lifecycle_status,
    disposition: response.qc_decision?.disposition ?? null,
    originalFilename: response.original_filename,
    createdAt: response.created_at,
  };
  entries = [
    item,
    ...entries.filter((existing) => existing.inspectionId !== item.inspectionId),
  ].slice(0, MAX_ENTRIES);
  listeners.forEach((cb) => cb());
}

export function getSessionInspections(): SessionInspectionEntry[] {
  return entries;
}

export function subscribeSessionInspections(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
