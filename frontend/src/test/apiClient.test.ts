import { describe, expect, it, vi } from "vitest";
import { ApiClient, ApiError } from "../services/apiClient";

describe("ApiClient", () => {
  it("constructs URLs cleanly and sends GET JSON with X-Request-ID", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe(
        "http://localhost:8000/analytics/overview?category=bottle"
      );
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Request-ID")).toMatch(/^[A-Za-z0-9._-]{8,64}$/);
      return new Response(JSON.stringify({ total_inspections: 3 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const client = new ApiClient({ baseUrl: "http://localhost:8000/", fetchFn: mockFetch });
    const res = await client.getJson<{ total_inspections: number }>("/analytics/overview", {
      query: { category: "bottle", start_date: undefined },
    });
    expect(res.total_inspections).toBe(3);
  });

  it("uploads multipart FormData without forcing a JSON Content-Type header", async () => {
    const mockFetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      expect(headers.has("Content-Type")).toBe(false);
      expect(init?.body).toBeInstanceOf(FormData);
      return new Response(JSON.stringify({ ok: true }), {
        status: 201,
        headers: { "Content-Type": "application/json" },
      });
    });

    const client = new ApiClient({ baseUrl: "http://127.0.0.1:8000", fetchFn: mockFetch });
    const fd = new FormData();
    fd.append("category", "bottle");
    const res = await client.postForm<{ ok: boolean }>("/inspections", fd);
    expect(res.ok).toBe(true);
  });

  it("parses structured backend ErrorResponse on 504 timeout", async () => {
    const mockFetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          error_code: "ERR_INFERENCE_TIMEOUT",
          message: "Inspection inference exceeded configured timeout (5.00s).",
          request_id: "req-timeout-001",
          details: { timeout_sec: 5.0 },
        }),
        {
          status: 504,
          headers: {
            "Content-Type": "application/json",
            "X-Request-ID": "req-timeout-001",
          },
        }
      );
    });

    const client = new ApiClient({ baseUrl: "http://localhost:8000", fetchFn: mockFetch });
    await expect(client.getJson("/inspections/123")).rejects.toMatchObject({
      name: "ApiError",
      status: 504,
      errorCode: "ERR_INFERENCE_TIMEOUT",
      requestId: "req-timeout-001",
      isTimeout: true,
    });
  });

  it("handles image/png blobs cleanly and rejects non-image payloads", async () => {
    const pngBlob = new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" });
    const mockFetchImage = vi.fn(async () => {
      return new Response(pngBlob, {
        status: 200,
        headers: {
          "Content-Type": "image/png",
          "X-Artifact-SHA256": "f".repeat(64),
          "X-Artifact-Type": "composite_visualization",
          "X-Request-ID": "req-blob-1234",
        },
      });
    });

    const client1 = new ApiClient({ baseUrl: "http://localhost:8000", fetchFn: mockFetchImage });
    const result = await client1.getImageBlob("/inspections/id1/overlay");
    expect(result.contentType).toBe("image/png");
    expect(result.sha256).toBe("f".repeat(64));
    expect(result.artifactType).toBe("composite_visualization");
    expect(result.objectUrl).toContain("blob:");
    URL.revokeObjectURL(result.objectUrl);

    const mockFetchWrongType = vi.fn(async () => {
      return new Response(JSON.stringify({ unexpected: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const client2 = new ApiClient({
      baseUrl: "http://localhost:8000",
      fetchFn: mockFetchWrongType,
    });
    await expect(client2.getImageBlob("/inspections/id1/overlay")).rejects.toBeInstanceOf(
      ApiError
    );
  });

  it("sends credentials=include, attaches X-CSRF-Token on POST, and triggers unauthorized callback on 401", async () => {
    const mockFetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      expect(init?.credentials).toBe("include");
      const headers = new Headers(init?.headers);
      expect(headers.get("X-CSRF-Token")).toBe("csrf-secret-xyz");
      return new Response(
        JSON.stringify({
          error_code: "ERR_SESSION_INVALID_OR_EXPIRED",
          message: "Session expired.",
          request_id: "req-401",
          details: null,
        }),
        {
          status: 401,
          headers: { "Content-Type": "application/json" },
        }
      );
    });

    const onUnauthorized = vi.fn();
    const client = new ApiClient({ baseUrl: "http://localhost:8000", fetchFn: mockFetch });
    client.setCsrfToken("csrf-secret-xyz");
    client.setUnauthorizedHandler(onUnauthorized);

    await expect(client.postJson("/auth/logout")).rejects.toMatchObject({
      status: 401,
      errorCode: "ERR_SESSION_INVALID_OR_EXPIRED",
    });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });
});
