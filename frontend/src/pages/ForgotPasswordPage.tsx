import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, MailWarning } from "lucide-react";
import { AuthLayout } from "../components/auth/AuthLayout";
import { ErrorBanner } from "../components/common/StateFeedback";
import { ApiError } from "../services/apiClient";
import { authService } from "../services/authService";
import { isValidEmail } from "../utils/authValidation";

export function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [statusError, setStatusError] = useState<ApiError | Error | string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setStatusError(null);
    if (!isValidEmail(email)) {
      setStatusError("Enter a valid work email address.");
      return;
    }

    setSubmitting(true);
    try {
      await authService.forgotPassword(email.trim());
    } catch (err: unknown) {
      setStatusError(
        err instanceof Error
          ? err
          : new Error("Password recovery is unavailable in this deployment.")
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthLayout
      heading="Password Recovery"
      subheading="Self-service reset requires an administrator-configured email delivery provider."
    >
      <div className="notice-box" role="note">
        <strong>Security Requirement</strong>
        <div>
          Password recovery tokens are never generated or displayed inside HTTP responses.
          If SMTP or enterprise email delivery is not configured, request a reset from your
          system administrator.
        </div>
      </div>

      {statusError && (
        <ErrorBanner title="Password Recovery Status" error={statusError} />
      )}

      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        <div className="form-field">
          <label htmlFor="forgot-email">Work Email</label>
          <input
            id="forgot-email"
            type="email"
            autoComplete="email"
            placeholder="inspector@company.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
          />
        </div>

        <button
          type="submit"
          className="btn btn-primary auth-submit-btn"
          disabled={submitting}
        >
          <MailWarning size={16} aria-hidden="true" />
          <span>{submitting ? "Checking Recovery Service..." : "Check Recovery Availability"}</span>
        </button>
      </form>

      <div className="auth-footer-links">
        <Link to="/login" className="auth-link-strong inline-link-back">
          <ArrowLeft size={14} aria-hidden="true" />
          <span>Back to Sign In</span>
        </Link>
      </div>
    </AuthLayout>
  );
}
