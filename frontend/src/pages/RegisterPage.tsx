import { useMemo, useState, type FormEvent } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { Check, Circle, Eye, EyeOff, UserPlus } from "lucide-react";
import { AuthLayout } from "../components/auth/AuthLayout";
import { ErrorBanner } from "../components/common/StateFeedback";
import { useAuth } from "../hooks/useAuth";
import { ApiError } from "../services/apiClient";
import {
  evaluatePasswordPolicy,
  isPasswordPolicySatisfied,
  isValidEmail,
} from "../utils/authValidation";

export function RegisterPage() {
  const navigate = useNavigate();
  const { isAuthenticated, register } = useAuth();

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | Error | string | null>(null);

  const policyRules = useMemo(() => evaluatePasswordPolicy(password), [password]);

  if (isAuthenticated) {
    return <Navigate to="/" replace />;
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);

    const cleanedName = fullName.trim().replace(/\s+/g, " ");
    const cleanedEmail = email.trim();

    if (cleanedName.length < 2) {
      setError("Full name must contain at least 2 characters.");
      return;
    }
    if (!isValidEmail(cleanedEmail)) {
      setError("Enter a valid email address (for example, name@company.com).");
      return;
    }
    if (!isPasswordPolicySatisfied(password)) {
      setError("Password does not satisfy all documented security requirements.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Password and confirmation password must match.");
      return;
    }

    setSubmitting(true);
    try {
      await register({
        full_name: cleanedName,
        email: cleanedEmail,
        password,
        confirm_password: confirmPassword,
      });
      navigate("/", { replace: true });
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err : new Error("Account registration failed.")
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthLayout
      heading="Create Operator Account"
      subheading="Self-service registration provisions a standard inspector account."
    >
      {error && <ErrorBanner title="Registration Failed" error={error} />}

      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        <div className="form-field">
          <label htmlFor="reg-full-name">Full Name</label>
          <input
            id="reg-full-name"
            type="text"
            autoComplete="name"
            placeholder="Alex Rivera"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
            required
          />
        </div>

        <div className="form-field">
          <label htmlFor="reg-email">Work Email</label>
          <input
            id="reg-email"
            type="email"
            autoComplete="email"
            placeholder="inspector@company.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
          />
        </div>

        <div className="form-field">
          <label htmlFor="reg-password">Password</label>
          <div className="password-input-wrap">
            <input
              id="reg-password"
              type={showPassword ? "text" : "password"}
              autoComplete="new-password"
              placeholder="Create a strong password"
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

        <div className="password-policy-box" aria-label="Password requirements">
          <span className="password-policy-title">Password Requirements</span>
          <ul>
            {policyRules.map((rule) => (
              <li key={rule.id} className={rule.met ? "met" : ""}>
                {rule.met ? (
                  <Check size={13} aria-hidden="true" />
                ) : (
                  <Circle size={11} aria-hidden="true" />
                )}
                <span>{rule.label}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="form-field">
          <label htmlFor="reg-confirm-password">Confirm Password</label>
          <div className="password-input-wrap">
            <input
              id="reg-confirm-password"
              type={showConfirm ? "text" : "password"}
              autoComplete="new-password"
              placeholder="Re-enter your password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              required
            />
            <button
              type="button"
              className="password-toggle-btn"
              onClick={() => setShowConfirm((prev) => !prev)}
              aria-label={
                showConfirm ? "Hide confirmation password" : "Show confirmation password"
              }
              aria-pressed={showConfirm}
            >
              {showConfirm ? <EyeOff size={16} /> : <Eye size={16} />}
            </button>
          </div>
        </div>

        <div className="notice-box" role="note">
          <strong>Least-Privilege Access</strong>
          <div>
            New self-registered accounts are assigned the standard{" "}
            <span className="mono">inspector</span> role. Privileged roles require
            administrative approval.
          </div>
        </div>

        <button
          type="submit"
          className="btn btn-primary auth-submit-btn"
          disabled={submitting}
        >
          <UserPlus size={16} aria-hidden="true" />
          <span>{submitting ? "Creating Account..." : "Create Account"}</span>
        </button>
      </form>

      <div className="auth-footer-links">
        <span>Already have an account?</span>
        <Link to="/login" className="auth-link-strong">
          Sign In
        </Link>
      </div>
    </AuthLayout>
  );
}
