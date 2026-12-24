import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthProvider, BackendStatusProvider } from "../app/providers";
import { AppRoutes } from "../app/router";
import { analyticsService } from "../services/analyticsService";
import { ApiError } from "../services/apiClient";
import { authService } from "../services/authService";
import type { AuthSessionResponse } from "../types/auth";
import { SAMPLE_ANALYTICS, SAMPLE_MODELS_CATALOG } from "./fixtures";

const REGISTERED_SESSION: AuthSessionResponse = {
  authenticated: true,
  csrf_token: "csrf-reg-token",
  expires_at: "2026-12-18T12:00:00Z",
  remember_me: false,
  user: {
    id: "00000000-0000-0000-0000-000000000077",
    full_name: "Priya Sharma",
    email: "priya.sharma@plant.local",
    role: "inspector",
    is_active: true,
    created_at: "2026-12-17T08:00:00Z",
    last_login_at: "2026-12-17T08:00:00Z",
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Welcome, Login, Create Account, and Forgot Password flows", () => {
  it("supports show/hide password toggle, client validation, and successful login to Dashboard", async () => {
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue(SAMPLE_ANALYTICS);
    const loginSpy = vi.spyOn(authService, "login").mockResolvedValue(REGISTERED_SESSION);
    const user = userEvent.setup();

    render(
      <AuthProvider autoRestore={false}>
        <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
          <MemoryRouter initialEntries={["/login"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    const emailInput = screen.getByLabelText(/Work Email/i);
    const pwInput = screen.getByLabelText(/^Password$/i) as HTMLInputElement;
    expect(pwInput.type).toBe("password");

    await user.click(screen.getByRole("button", { name: /Show password/i }));
    expect(pwInput.type).toBe("text");

    await user.type(emailInput, "priya.sharma@plant.local");
    await user.type(pwInput, "Inspect#Pass2026");
    await user.click(screen.getByLabelText(/Keep me signed in/i));
    await user.click(screen.getByRole("button", { name: /Sign In/i }));

    await waitFor(() =>
      expect(loginSpy).toHaveBeenCalledWith({
        email: "priya.sharma@plant.local",
        password: "Inspect#Pass2026",
        remember_me: true,
      })
    );
    expect(
      await screen.findByRole("heading", { name: /Quality Inspection Dashboard/i })
    ).toBeInTheDocument();
  });

  it("enforces password policy & confirmation on Create Account without exposing privilege role selectors", async () => {
    vi.spyOn(analyticsService, "getOverview").mockResolvedValue(SAMPLE_ANALYTICS);
    const regSpy = vi
      .spyOn(authService, "register")
      .mockResolvedValue(REGISTERED_SESSION);
    const user = userEvent.setup();

    render(
      <AuthProvider autoRestore={false}>
        <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
          <MemoryRouter initialEntries={["/register"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    expect(screen.queryByLabelText(/Role/i)).not.toBeInTheDocument();
    expect(screen.getByText(/At least 10 characters/i)).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Full Name/i), "Priya Sharma");
    await user.type(screen.getByLabelText(/Work Email/i), "priya.sharma@plant.local");
    await user.type(screen.getByLabelText(/^Password$/i), "weak");
    await user.type(screen.getByLabelText(/Confirm Password/i), "weak");
    await user.click(screen.getByRole("button", { name: /Create Account/i }));

    expect(
      await screen.findByText(/Password does not satisfy all documented security requirements/i)
    ).toBeInTheDocument();
    expect(regSpy).not.toHaveBeenCalled();

    await user.clear(screen.getByLabelText(/^Password$/i));
    await user.clear(screen.getByLabelText(/Confirm Password/i));
    await user.type(screen.getByLabelText(/^Password$/i), "Strong#Inspector2026");
    await user.type(screen.getByLabelText(/Confirm Password/i), "Strong#Inspector2026");
    await user.click(screen.getByRole("button", { name: /Create Account/i }));

    await waitFor(() =>
      expect(regSpy).toHaveBeenCalledWith({
        full_name: "Priya Sharma",
        email: "priya.sharma@plant.local",
        password: "Strong#Inspector2026",
        confirm_password: "Strong#Inspector2026",
      })
    );
    expect(
      await screen.findByRole("heading", { name: /Quality Inspection Dashboard/i })
    ).toBeInTheDocument();
  });

  it("displays safe unavailable message on Forgot Password when recovery provider is not configured", async () => {
    vi.spyOn(authService, "forgotPassword").mockRejectedValue(
      new ApiError({
        status: 503,
        errorCode: "ERR_PASSWORD_RESET_UNAVAILABLE",
        message: "Self-service password recovery is currently unavailable.",
        requestId: "req-fp-503",
      })
    );
    const user = userEvent.setup();

    render(
      <AuthProvider autoRestore={false}>
        <BackendStatusProvider initialCatalog={SAMPLE_MODELS_CATALOG} autoCheck={false}>
          <MemoryRouter initialEntries={["/forgot-password"]}>
            <AppRoutes />
          </MemoryRouter>
        </BackendStatusProvider>
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/Work Email/i), "operator@plant.local");
    await user.click(
      screen.getByRole("button", { name: /Check Recovery Availability/i })
    );

    expect(
      await screen.findByText(/Self-service password recovery is currently unavailable/i)
    ).toBeInTheDocument();
  });
});
