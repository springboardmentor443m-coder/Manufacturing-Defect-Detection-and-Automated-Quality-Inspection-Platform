import type { AnalyticsOverviewResponse } from "../types/api";
import { ApiClient, defaultApiClient } from "./apiClient";

export interface AnalyticsOverviewParams {
  category?: string;
  startDate?: string;
  endDate?: string;
}

export class AnalyticsService {
  constructor(private readonly client: ApiClient = defaultApiClient) {}

  getOverview(
    params: AnalyticsOverviewParams = {},
    signal?: AbortSignal
  ): Promise<AnalyticsOverviewResponse> {
    return this.client.getJson<AnalyticsOverviewResponse>("/analytics/overview", {
      query: {
        category: params.category || undefined,
        start_date: params.startDate || undefined,
        end_date: params.endDate || undefined,
      },
      signal,
    });
  }
}

export const analyticsService = new AnalyticsService();
