import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendStatusProvider } from "../app/providers";
import { NewInspectionPage } from "../pages/NewInspectionPage";
import { ApiError } from "../services/apiClient";
import { inspectionService } from "../services/inspectionService";
import { SAMPLE_DUAL_INSPECTION, SAMPLE_MODELS_CATALOG } from "./fixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

function renderNewInspection() {
  return render(
    <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
      <MemoryRouter initialEntries={["/inspections/new"]}>
        <Routes>
          <Route path="/inspections/new" element={<NewInspectionPage />} />
          <Route
            path="/inspections/:inspectionId"
            element={<div>Navigated to Results View</div>}
          />
        </Routes>
      </MemoryRouter>
    </BackendStatusProvider>
  );
}

describe("NewInspectionPage", () => {
  it("validates missing and unsupported image files", async () => {
    const user = userEvent.setup();
    renderNewInspection();

    // Submit with no file
    await user.click(screen.getByRole("button", { name: /Run Quality Inspection/i }));
    expect(
      await screen.findByText(/Please select or drop a PNG or JPEG inspection image/i)
    ).toBeInTheDocument();

    // Select unsupported .txt file via change event (bypassing HTML accept filter as browser drop/custom picker can)
    const fileInput = screen.getByLabelText(/Component Image/i);
    const badFile = new File(["not an image"], "notes.txt", { type: "text/plain" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(
      await screen.findByText(/Unsupported file format/i)
    ).toBeInTheDocument();
  });

  it("enforces backend model availability when switching categories", async () => {
    const user = userEvent.setup();
    renderNewInspection();

    const select = screen.getByLabelText(/Product Category/i);
    await user.selectOptions(select, "metal_nut");

    // In SAMPLE_MODELS_CATALOG, metal_nut supports patchcore only; unet & dual are disabled
    const unetRadio = screen.getByDisplayValue("unet") as HTMLInputElement;
    const dualRadio = screen.getByDisplayValue("dual") as HTMLInputElement;
    const patchcoreRadio = screen.getByDisplayValue("patchcore") as HTMLInputElement;

    expect(unetRadio).toBeDisabled();
    expect(dualRadio).toBeDisabled();
    expect(patchcoreRadio).toBeEnabled();
    expect(patchcoreRadio).toBeChecked();
  });

  it("submits multipart inspection and navigates to results page", async () => {
    const submitSpy = vi
      .spyOn(inspectionService, "submitInspection")
      .mockResolvedValue(SAMPLE_DUAL_INSPECTION);

    const user = userEvent.setup();
    renderNewInspection();

    const fileInput = screen.getByLabelText(/Component Image/i);
    const pngFile = new File([new Uint8Array([137, 80, 78, 71])], "bottle.png", {
      type: "image/png",
    });
    await user.upload(fileInput, pngFile);

    await user.click(screen.getByRole("button", { name: /Run Quality Inspection/i }));

    await waitFor(() => expect(submitSpy).toHaveBeenCalledTimes(1));
    expect(submitSpy).toHaveBeenCalledWith({
      image: pngFile,
      category: "bottle",
      modelMode: "dual",
    });
    expect(await screen.findByText(/Navigated to Results View/i)).toBeInTheDocument();
  });

  it("surfaces 504 timeout error cleanly without claiming success", async () => {
    vi.spyOn(inspectionService, "submitInspection").mockRejectedValue(
      new ApiError({
        status: 504,
        errorCode: "ERR_INFERENCE_TIMEOUT",
        message: "Inspection inference exceeded configured timeout (5.00s).",
        requestId: "req-timeout-504",
        isTimeout: true,
      })
    );

    const user = userEvent.setup();
    renderNewInspection();

    const fileInput = screen.getByLabelText(/Component Image/i);
    const pngFile = new File([new Uint8Array([137, 80, 78, 71])], "bottle.png", {
      type: "image/png",
    });
    await user.upload(fileInput, pngFile);

    await user.click(screen.getByRole("button", { name: /Run Quality Inspection/i }));

    expect(await screen.findByText(/Inspection Request Failed/i)).toBeInTheDocument();
    expect(screen.getByText(/ERR_INFERENCE_TIMEOUT/i)).toBeInTheDocument();
  });
});
