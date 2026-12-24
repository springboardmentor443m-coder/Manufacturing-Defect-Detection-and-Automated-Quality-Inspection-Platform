import { useEffect, useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { Eye, EyeOff, Lock, LogIn } from "lucide-react";
import { AuthLayout } from "../components/auth/AuthLayout";
import { ErrorBanner, LoadingPanel } from "../components/common/StateFeedback";
import { useAuth } from "../hooks/useAuth";
import { ApiError } from "../services/apiClient";
import { isValidEmail } from "../utils/authValidation";

interface LocationState {
  from?: { pathname: string; search?: string };
}

export function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const {
    status,
    isAuthenticated,
    login,
    sessionMessage,
    clearSessionMessage,
  } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | Error | string | null>(null);

  const routeState = (location.state as LocationState | null) ?? null;
  const redirectTo = routeState?.from?.pathname
    ? `${routeState.from.pathname}${routeState.from.search ?? ""}`
    : "/";

  useEffect(() => {
    return () => {
      clearSessionMessage();
    };
  }, [clearSessionMessage]);

  if (status === "loading") {
    return (
      <AuthLayout
        heading="Welcome Back"
        subheading="Sign in to access VisionInspect AI."
      >
        <LoadingPanel label="Checking existing session..." />
      </AuthLayout>
    );
  }

  if (isAuthenticated) {
    return <Navigate to={redirectTo === "/login" ? "/" : redirectTo} replace />;
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    clearSessionMessage();

    const trimmedEmail = email.trim();
    if (!isValidEmail(trimmedEmail)) {
      setError("Enter a valid email address.");
      return;
    }
    if (!password) {
      setError("Enter your password.");
      return;
    }

    setSubmitting(true);
    try {
      await login({
        email: trimmedEmail,
        password,
        remember_me: rememberMe,
      });
      navigate(redirectTo === "/login" ? "/" : redirectTo, { replace: true });
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err : new Error("Authentication request failed.")
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthLayout
      heading="Sign In to VisionInspect AI"
      subheading="Enter your authorized operator credentials to begin quality inspection."
    >
      {sessionMessage && (
        <div className="notice-box" role="status">
          <strong>Session Notice</strong>
          <div>{sessionMessage}</div>
        </div>
      )}

      {error && <ErrorBanner title="Sign In Failed" error={error} />}

      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        <div className="form-field">
          <label htmlFor="login-email">Work Email</label>
          <input
            id="login-email"
            type="email"
            autoComplete="email"
            placeholder="inspector@company.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
          />
        </div>

        <div className="form-field">
          <label htmlFor="login-password">Password</label>
          <div className="password-input-wrap">
            <input
              id="login-password"
              type={showPassword ? "text" : "password"}
              autoComplete="current-password"
              placeholder="Enter your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
            <button
              type="button"
              className="password-toggle-btn"
              onClick={() => setShowPassword((prev) => !prev)}
              aria-label={showPassword ? "Hide password" : "Show password"}
              aria-pressed={showPassword}
            >
              {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
            </button>
          </div>
        </div>

        <div className="auth-row-between">
          <label className="checkbox-inline" htmlFor="login-remember">
            <input
              id="login-remember"
              type="checkbox"
              checked={rememberMe}
              onChange={(e) => setRememberMe(e.target.checked)}
            />
            <span>Keep me signed in (7-day server session)</span>
          </label>
          <Link to="/forgot-password" className="auth-link">
            Forgot password?
          </Link>
        </div>

        <button
          type="submit"
          className="btn btn-primary auth-submit-btn"
          disabled={submitting}
        >
          <LogIn size={16} aria-hidden="true" />
          <span>{submitting ? "Signing In..." : "Sign In"}</span>
        </button>
      </form>

      <div className="auth-footer-links">
        <span>Need an operator account?</span>
        <Link to="/register" className="auth-link-strong">
          Create Account
        </Link>
      </div>

      <div className="auth-security-note">
        <Lock size={14} aria-hidden="true" />
        <span>
          Protected by HttpOnly cookie sessions, CSRF verification, and Argon2id hashing.
        </span>
      </div>
    </AuthLayout>
  );
}
