import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthProvider, BackendStatusProvider } from "../app/providers";
import { AppRoutes } from "../app/router";
import { analyticsService } from "../services/analyticsService";
import { authService } from "../services/authService";
import { modelService } from "../services/modelService";
import type { AuthSessionResponse } from "../types/auth";
import { SAMPLE_ANALYTICS, SAMPLE_MODELS_CATALOG } from "./fixtures";

const SAMPLE_SESSION: AuthSessionResponse = {
  authenticated: true,
  csrf_token: "csrf-test-token-123",
  expires_at: "2026-12-18T12:00:00Z",
  remember_me: false,
  user: {
    id: "00000000-0000-0000-0000-000000000099",
    full_name: "Alex Rivera",
    email: "alex.rivera@plant.local",
    role: "inspector",
    is_active: true,
    created_at: "2026-12-17T08:00:00Z",
    last_login_at: "2026-12-17T08:00:00Z",
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("App navigation, auth gate, connectivity indicator, and 404 handling", () => {
  it("redirects unauthenticated users opening / directly to the Welcome/Login page", async () => {
    vi.spyOn(modelService, "getCatalog").mockResolvedValue(SAMPLE_MODELS_CATALOG);
    vi.spyOn(authService, "getCurrentSession").mockRejectedValue(new Error("Unauthorized"));

    render(
      <AuthProvider autoRestore={true}>
        <BackendStatusProvider>
          <MemoryRouter initialEntries={["/"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    expect(
      await screen.findByRole("heading", { name: /Sign In to VisionInspect AI/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Create Account/i })).toBeInTheDocument();
  });

  it("renders shell for authenticated user, shows API protocol & profile, navigates routes, and handles sign out", async () => {
    vi.spyOn(modelService, "getCatalog").mockResolvedValue(SAMPLE_MODELS_CATALOG);
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue(SAMPLE_ANALYTICS);
    const logoutSpy = vi
      .spyOn(authService, "logout")
      .mockResolvedValue({ status: "logged_out" });

    const user = userEvent.setup();
    render(
      <AuthProvider initialSession={SAMPLE_SESSION} autoRestore={false}>
        <BackendStatusProvider>
          <MemoryRouter initialEntries={["/"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    expect(
      await screen.findByText(/API Connected \(protocol_b\)/i)
    ).toBeInTheDocument();
    expect(screen.getByText("Alex Rivera")).toBeInTheDocument();
    expect(screen.getByText("inspector")).toBeInTheDocument();

    const nav1 = screen.getByRole("navigation", { name: /Primary navigation/i });
    await user.click(within(nav1).getByRole("link", { name: /New Inspection/i }));
    expect(
      await screen.findByRole("heading", { name: /New Quality Inspection/i })
    ).toBeInTheDocument();

    const nav2 = screen.getByRole("navigation", { name: /Primary navigation/i });
    await user.click(within(nav2).getByRole("link", { name: /Inspection History/i }));
    expect(
      await screen.findByText(/Paginated History API Not Implemented/i)
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Sign Out/i }));
    expect(logoutSpy).toHaveBeenCalledTimes(1);
    expect(
      await screen.findByRole("heading", { name: /Sign In to VisionInspect AI/i })
    ).toBeInTheDocument();
  });

  it("renders NotFoundPage for authenticated unknown routes and unreachable status when /models fails", async () => {
    vi.spyOn(modelService, "getCatalog").mockRejectedValue(new Error("Connection refused"));

    render(
      <AuthProvider initialSession={SAMPLE_SESSION} autoRestore={false}>
        <BackendStatusProvider>
          <MemoryRouter initialEntries={["/unknown-path"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    expect(await screen.findByText(/404 — Route Not Found/i)).toBeInTheDocument();
    expect(await screen.findByText(/API Unreachable/i)).toBeInTheDocument();
  });
});
