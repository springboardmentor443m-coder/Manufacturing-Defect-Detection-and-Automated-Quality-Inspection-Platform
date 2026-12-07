import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendStatusProvider } from "../app/providers";
import { InspectionHistoryPage } from "../pages/InspectionHistoryPage";
import { inspectionService } from "../services/inspectionService";
import { SAMPLE_DUAL_INSPECTION, SAMPLE_MODELS_CATALOG } from "./fixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("InspectionHistoryPage", () => {
  it("validates UUID input and retrieves persisted inspection via GET /inspections/{id}", async () => {
    const getSpy = vi
      .spyOn(inspectionService, "getInspection")
      .mockResolvedValue(SAMPLE_DUAL_INSPECTION);

    const user = userEvent.setup();
    render(
      <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
        <MemoryRouter initialEntries={["/inspections/history"]}>
          <Routes>
            <Route path="/inspections/history" element={<InspectionHistoryPage />} />
            <Route
              path="/inspections/:inspectionId"
              element={<div>Opened Looked-Up Inspection</div>}
            />
          </Routes>
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(
      screen.getByText(/Paginated History API Not Implemented/i)
    ).toBeInTheDocument();

    const input = screen.getByLabelText(/Inspection UUID/i);
    await user.type(input, "not-a-uuid");
    await user.click(screen.getByRole("button", { name: /Fetch Inspection/i }));
    expect(
      await screen.findByText(/Inspection ID must be a valid UUID/i)
    ).toBeInTheDocument();

    await user.clear(input);
    await user.type(input, SAMPLE_DUAL_INSPECTION.inspection_id);
    await user.click(screen.getByRole("button", { name: /Fetch Inspection/i }));

    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(SAMPLE_DUAL_INSPECTION.inspection_id)
    );
    expect(
      await screen.findByText(/Opened Looked-Up Inspection/i)
    ).toBeInTheDocument();
  });
});
