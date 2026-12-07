import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { BackendStatusProvider } from "../app/providers";
import { AppRoutes } from "../app/router";
import { analyticsService } from "../services/analyticsService";
import { modelService } from "../services/modelService";
import { SAMPLE_ANALYTICS, SAMPLE_MODELS_CATALOG } from "./fixtures";

describe("App navigation, connectivity indicator, and 404 handling", () => {
  it("renders shell, shows connected API protocol, navigates routes, and handles unknown routes", async () => {
    vi.spyOn(modelService, "getCatalog").mockResolvedValue(SAMPLE_MODELS_CATALOG);
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue(SAMPLE_ANALYTICS);

    const user = userEvent.setup();
    render(
      <BackendStatusProvider>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(
      await screen.findByText(/API Connected \(protocol_b\)/i)
    ).toBeInTheDocument();

    const nav1 = screen.getByRole("navigation", { name: /Primary navigation/i });
    await user.click(within(nav1).getByRole("link", { name: /New Inspection/i }));
    expect(
      await screen.findByRole("heading", { name: /New Quality Inspection/i })
    ).toBeInTheDocument();

    // Navigate to Inspection History (re-query nav because page wrapper re-renders)
    const nav2 = screen.getByRole("navigation", { name: /Primary navigation/i });
    await user.click(within(nav2).getByRole("link", { name: /Inspection History/i }));
    expect(
      await screen.findByText(/Paginated History API Not Implemented/i)
    ).toBeInTheDocument();

    vi.restoreAllMocks();
  });

  it("renders NotFoundPage for unknown routes and unreachable status when /models fails", async () => {
    vi.spyOn(modelService, "getCatalog").mockRejectedValue(new Error("Connection refused"));

    render(
      <BackendStatusProvider>
        <MemoryRouter initialEntries={["/unknown-path"]}>
          <AppRoutes />
        </MemoryRouter>
      </BackendStatusProvider>
    );

    expect(await screen.findByText(/404 — Route Not Found/i)).toBeInTheDocument();
    expect(await screen.findByText(/API Unreachable/i)).toBeInTheDocument();

    vi.restoreAllMocks();
  });
});
