import type { ErrorResponse } from "../types/api";

export const DEFAULT_API_BASE_URL = "http://localhost:8000";

export class ApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId: string | null;
  readonly details: Record<string, unknown> | null;
  readonly isNetworkError: boolean;
  readonly isTimeout: boolean;

  constructor(params: {
    status: number;
    errorCode: string;
    message: string;
    requestId?: string | null;
    details?: Record<string, unknown> | null;
    isNetworkError?: boolean;
    isTimeout?: boolean;
  }) {
    super(params.message);
    this.name = "ApiError";
    this.status = params.status;
    this.errorCode = params.errorCode;
    this.requestId = params.requestId ?? null;
    this.details = params.details ?? null;
    this.isNetworkError = Boolean(params.isNetworkError);
    this.isTimeout = Boolean(params.isTimeout);
  }
}

export interface BlobFetchResult {
  blob: Blob;
  objectUrl: string;
  contentType: string;
  sha256: string | null;
  artifactType: string | null;
  requestId: string | null;
}

export interface ApiClientConfig {
  baseUrl?: string;
  fetchFn?: typeof fetch;
}

export function resolveApiBaseUrl(explicit?: string): string {
  const raw =
    explicit ??
    (typeof import.meta !== "undefined" && import.meta.env
      ? (import.meta.env.VITE_API_BASE_URL as string | undefined)
      : undefined) ??
    DEFAULT_API_BASE_URL;
  const trimmed = raw.trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_BASE_URL;
}

function generateRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `vi-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function mapFriendlyFallbackMessage(status: number, errorCode: string, rawMsg: string): string {
  if (errorCode === "ERR_INFERENCE_TIMEOUT" || status === 504) {
    return rawMsg || "Inference timed out before completing. Please retry or check server load.";
  }
  if (errorCode === "ERR_SERVICE_SHUTTING_DOWN") {
    return rawMsg || "Inspection service is shutting down and temporarily unavailable.";
  }
  if (errorCode === "ERR_DATABASE_UNAVAILABLE") {
    return rawMsg || "Backend database is not configured or temporarily unavailable.";
  }
  if (errorCode === "ERR_MODEL_UNAVAILABLE") {
    return rawMsg || "Requested model artifacts are unavailable or failed backend verification.";
  }
  if (status === 413) {
    return rawMsg || "Uploaded image exceeds the server size limit.";
  }
  if (status === 415) {
    return rawMsg || "Unsupported image format. Upload a valid PNG or JPEG file.";
  }
  return rawMsg || `Request failed with HTTP ${status}.`;
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  const headerReqId = response.headers.get("X-Request-ID");
  let errorCode = `HTTP_${response.status}`;
  let message = response.statusText || `HTTP error ${response.status}`;
  let requestId: string | null = headerReqId;
  let details: Record<string, unknown> | null = null;

  try {
    const contentType = response.headers.get("Content-Type") ?? "";
    if (contentType.toLowerCase().includes("application/json")) {
      const payload = (await response.json()) as Partial<ErrorResponse> & {
        detail?: string;
      };
      if (typeof payload.error_code === "string" && payload.error_code) {
        errorCode = payload.error_code;
      }
      if (typeof payload.message === "string" && payload.message) {
        message = payload.message;
      } else if (typeof payload.detail === "string" && payload.detail) {
        message = payload.detail;
      }
      if (typeof payload.request_id === "string" && payload.request_id) {
        requestId = payload.request_id;
      }
      if (payload.details && typeof payload.details === "object") {
        details = payload.details;
      }
    } else {
      const text = (await response.text()).trim();
      if (text && text.length < 300) {
        message = text;
      }
    }
  } catch {
    // Keep status fallback if error body could not be decoded cleanly
  }

  return new ApiError({
    status: response.status,
    errorCode,
    message: mapFriendlyFallbackMessage(response.status, errorCode, message),
    requestId,
    details,
    isTimeout: response.status === 504 || errorCode === "ERR_INFERENCE_TIMEOUT",
  });
}

export class ApiClient {
  readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;

  constructor(config: ApiClientConfig = {}) {
    this.baseUrl = resolveApiBaseUrl(config.baseUrl);
    this.fetchFn = config.fetchFn ?? ((input, init) => globalThis.fetch(input, init));
  }

  buildUrl(path: string, query?: Record<string, string | undefined | null>): string {
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    const url = new URL(`${this.baseUrl}${cleanPath}`);
    if (query) {
      for (const [key, val] of Object.entries(query)) {
        if (val !== undefined && val !== null && val !== "") {
          url.searchParams.set(key, val);
        }
      }
    }
    return url.toString();
  }

  private async execute(
    url: string,
    init: RequestInit = {}
  ): Promise<Response> {
    const headers = new Headers(init.headers);
    if (!headers.has("X-Request-ID")) {
      headers.set("X-Request-ID", generateRequestId());
    }

    try {
      return await this.fetchFn(url, {
        ...init,
        headers,
      });
    } catch (err) {
      const msg =
        err instanceof Error && err.name === "AbortError"
          ? "Request was cancelled before completion."
          : "Unable to reach the VisionInspect AI backend server. Check that FastAPI is running and CORS is allowed.";
      throw new ApiError({
        status: 0,
        errorCode: err instanceof Error && err.name === "AbortError" ? "ERR_ABORTED" : "ERR_NETWORK_UNREACHABLE",
        message: msg,
        isNetworkError: true,
      });
    }
  }

  async getJson<T>(
    path: string,
    options?: {
      query?: Record<string, string | undefined | null>;
      signal?: AbortSignal;
    }
  ): Promise<T> {
    const url = this.buildUrl(path, options?.query);
    const response = await this.execute(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: options?.signal,
    });
    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return (await response.json()) as T;
  }

  async postForm<T>(
    path: string,
    formData: FormData,
    options?: { signal?: AbortSignal }
  ): Promise<T> {
    const url = this.buildUrl(path);
    // Intentionally omit Content-Type so the browser generates the multipart boundary
    const response = await this.execute(url, {
      method: "POST",
      body: formData,
      headers: { Accept: "application/json" },
      signal: options?.signal,
    });
    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return (await response.json()) as T;
  }

  async getImageBlob(
    pathOrRelativeUrl: string,
    options?: { signal?: AbortSignal }
  ): Promise<BlobFetchResult> {
    const url = pathOrRelativeUrl.startsWith("http")
      ? pathOrRelativeUrl
      : `${this.baseUrl}${pathOrRelativeUrl.startsWith("/") ? pathOrRelativeUrl : `/${pathOrRelativeUrl}`}`;

    const response = await this.execute(url, {
      method: "GET",
      headers: { Accept: "image/png,image/jpeg,image/*" },
      signal: options?.signal,
    });

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }

    const contentType = response.headers.get("Content-Type") ?? "";
    if (!contentType.toLowerCase().startsWith("image/")) {
      throw new ApiError({
        status: response.status,
        errorCode: "ERR_UNEXPECTED_CONTENT_TYPE",
        message: `Expected an image response, received '${contentType || "unknown"}'.`,
        requestId: response.headers.get("X-Request-ID"),
      });
    }

    const blob = await response.blob();
    if (blob.size === 0) {
      throw new ApiError({
        status: response.status,
        errorCode: "ERR_EMPTY_ARTIFACT",
        message: "Backend returned an empty image artifact.",
        requestId: response.headers.get("X-Request-ID"),
      });
    }

    const objectUrl = URL.createObjectURL(blob);
    return {
      blob,
      objectUrl,
      contentType,
      sha256: response.headers.get("X-Artifact-SHA256"),
      artifactType: response.headers.get("X-Artifact-Type"),
      requestId: response.headers.get("X-Request-ID"),
    };
  }
}

export const defaultApiClient = new ApiClient();
