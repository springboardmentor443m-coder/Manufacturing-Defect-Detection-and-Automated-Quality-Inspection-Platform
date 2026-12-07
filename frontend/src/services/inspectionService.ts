import type {
  ArtifactType,
  InspectionResponse,
  ModelMode,
  ProductCategory,
} from "../types/api";
import { ApiClient, defaultApiClient, type BlobFetchResult } from "./apiClient";

export interface SubmitInspectionInput {
  image: File;
  category: ProductCategory | string;
  modelMode: ModelMode;
}

export class InspectionService {
  constructor(private readonly client: ApiClient = defaultApiClient) {}

  submitInspection(
    input: SubmitInspectionInput,
    signal?: AbortSignal
  ): Promise<InspectionResponse> {
    const formData = new FormData();
    formData.append("image", input.image, input.image.name);
    formData.append("category", input.category);
    formData.append("model_mode", input.modelMode);
    return this.client.postForm<InspectionResponse>("/inspections", formData, {
      signal,
    });
  }

  getInspection(
    inspectionId: string,
    signal?: AbortSignal
  ): Promise<InspectionResponse> {
    return this.client.getJson<InspectionResponse>(
      `/inspections/${encodeURIComponent(inspectionId.trim())}`,
      { signal }
    );
  }

  fetchOverlay(
    inspectionId: string,
    artifactType?: ArtifactType | string,
    signal?: AbortSignal
  ): Promise<BlobFetchResult> {
    const encodedId = encodeURIComponent(inspectionId.trim());
    const url = artifactType
      ? `/inspections/${encodedId}/overlay?artifact_type=${encodeURIComponent(artifactType)}`
      : `/inspections/${encodedId}/overlay`;
    return this.client.getImageBlob(url, { signal });
  }
}

export const inspectionService = new InspectionService();
