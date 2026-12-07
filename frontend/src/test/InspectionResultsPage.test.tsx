import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendStatusProvider } from "../app/providers";
import { InspectionResultsPage } from "../pages/InspectionResultsPage";
import { ApiError } from "../services/apiClient";
import { inspectionService } from "../services/inspectionService";
import { SAMPLE_DUAL_INSPECTION, SAMPLE_MODELS_CATALOG } from "./fixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

function renderResults(id: string) {
  return render(
    <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
      <MemoryRouter initialEntries={[`/inspections/${id}`]}>
        <Routes>
          <Route path="/inspections/:inspectionId" element={<InspectionResultsPage />} />
        </Routes>
      </MemoryRouter>
    </BackendStatusProvider>
  );
}

describe("InspectionResultsPage", () => {
  it("renders UNDECIDED QC state, separate PatchCore distance & U-Net metrics, and overlay views", async () => {
    vi.spyOn(inspectionService, "getInspection").mockResolvedValue(
      SAMPLE_DUAL_INSPECTION
    );
    const overlaySpy = vi.spyOn(inspectionService, "fetchOverlay").mockImplementation(
      async (_id, artifactType) => ({
        blob: new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" }),
        objectUrl: `blob:mock-${artifactType ?? "default"}`,
        contentType: "image/png",
        sha256: "f".repeat(64),
        artifactType: artifactType ?? "composite_visualization",
        requestId: "req-ov-1",
      })
    );

    const user = userEvent.setup();
    renderResults(SAMPLE_DUAL_INSPECTION.inspection_id);

    // QC UNDECIDED and reason code
    expect(await screen.findByText("QC_POLICY_UNCONFIGURED")).toBeInTheDocument();
    expect(
      screen.getByText(/Organizational QC Policy Notice/i)
    ).toBeInTheDocument();

    // PatchCore explicitly labeled as distance, not probability
    expect(
      screen.getByText(/Euclidean k-NN distance, not probability/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/4.5123/)).toBeInTheDocument();

    // U-Net metrics rendered separately
    expect(screen.getByText("0.6409%")).toBeInTheDocument();
    expect(screen.getByText(/\[20, 30, 42, 50\]/)).toBeInTheDocument();

    // Dual separation + model agreement badge
    expect(screen.getByText(/Model Agreement: BOTH_POSITIVE/i)).toBeInTheDocument();

    // Overlay images requested for composite visualization & reference original
    await waitFor(() => expect(overlaySpy).toHaveBeenCalled());
    expect(
      await screen.findByAltText(/Composite Visualization/i)
    ).toBeInTheDocument();

    // Switch tab to Original Image
    await user.click(screen.getByRole("tab", { name: /Original Image/i }));
    await waitFor(() =>
      expect(overlaySpy).toHaveBeenCalledWith(
        SAMPLE_DUAL_INSPECTION.inspection_id,
        "original_image",
        expect.any(AbortSignal)
      )
    );
  });

  it("handles artifact fetch errors cleanly without crashing the results page", async () => {
    vi.spyOn(inspectionService, "getInspection").mockResolvedValue({
      ...SAMPLE_DUAL_INSPECTION,
      qc_decision: {
        ...SAMPLE_DUAL_INSPECTION.qc_decision!,
        disposition: "REJECT",
        policy_configured: true,
        reason_codes: ["AREA_EXCEEDS_LIMIT"],
        explanation: "Rejected by configured tolerance rule.",
      },
    });
    vi.spyOn(inspectionService, "fetchOverlay").mockRejectedValue(
      new ApiError({
        status: 404,
        errorCode: "ERR_ARTIFACT_NOT_FOUND",
        message: "Requested artifact was not found.",
        requestId: "req-404-art",
      })
    );

    renderResults(SAMPLE_DUAL_INSPECTION.inspection_id);

    expect(await screen.findByLabelText("QC Disposition: REJECT")).toBeInTheDocument();
    expect(
      (await screen.findAllByText(/ERR_ARTIFACT_NOT_FOUND/i)).length
    ).toBeGreaterThanOrEqual(1);
  });
});
