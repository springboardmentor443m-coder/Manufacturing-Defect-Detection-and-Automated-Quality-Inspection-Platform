import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendStatusProvider } from "../app/providers";
import { DashboardPage } from "../pages/DashboardPage";
import { analyticsService } from "../services/analyticsService";
import { ApiError } from "../services/apiClient";
import { SAMPLE_ANALYTICS, SAMPLE_MODELS_CATALOG } from "./fixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("DashboardPage", () => {
  it("renders analytics metrics and model catalog from backend", async () => {
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue(SAMPLE_ANALYTICS);

    render(
      <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
        <MemoryRouter>
          <DashboardPage />
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(await screen.findByText("14")).toBeInTheDocument();
    expect(screen.getByText(/QC Disposition Distribution/i)).toBeInTheDocument();
    expect(screen.getByText("UNDECIDED")).toBeInTheDocument();
    expect(screen.getByText(/Registered Model Availability/i)).toBeInTheDocument();
  });

  it("renders empty state when backend returns zero inspections", async () => {
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue({
      ...SAMPLE_ANALYTICS,
      total_inspections: 0,
      completed_inspections: 0,
      partial_failure_inspections: 0,
      failed_inspections: 0,
      counts_by_category: {},
      counts_by_lifecycle_status: {},
      counts_by_qc_disposition: {},
      counts_by_model_mode: {},
    });

    render(
      <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
        <MemoryRouter>
          <DashboardPage />
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(await screen.findByText(/No Inspections Recorded Yet/i)).toBeInTheDocument();
  });

  it("displays database error banner and retries successfully", async () => {
    const spy = vi
      .spyOn(analyticsService, "getOverview")
      .mockRejectedValueOnce(
        new ApiError({
          status: 503,
          errorCode: "ERR_DATABASE_UNAVAILABLE",
          message: "DATABASE_URL is not configured.",
          requestId: "req-db-503",
        })
      )
      .mockResolvedValueOnce(SAMPLE_ANALYTICS);

    const user = userEvent.setup();
    render(
      <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
        <MemoryRouter>
          <DashboardPage />
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(
      await screen.findByText(/Analytics Database Unavailable/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/ERR_DATABASE_UNAVAILABLE/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Retry/i }));
    expect(await screen.findByText("14")).toBeInTheDocument();
    expect(spy).toHaveBeenCalledTimes(2);
  });
});
