import type { ModelsCatalogResponse } from "../types/api";
import { ApiClient, defaultApiClient } from "./apiClient";

export class ModelService {
  constructor(private readonly client: ApiClient = defaultApiClient) {}

  getCatalog(signal?: AbortSignal): Promise<ModelsCatalogResponse> {
    return this.client.getJson<ModelsCatalogResponse>("/models", { signal });
  }
}

export const modelService = new ModelService();
