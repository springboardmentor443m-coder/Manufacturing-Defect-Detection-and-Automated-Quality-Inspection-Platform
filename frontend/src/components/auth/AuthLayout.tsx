import type { ReactNode } from "react";
import { Cpu, Database, ShieldCheck, Wifi, WifiOff } from "lucide-react";
import { useBackendStatus } from "../../hooks/useBackendStatus";

interface AuthLayoutProps {
  heading: string;
  subheading: string;
  children: ReactNode;
}

export function AuthLayout({ heading, subheading, children }: AuthLayoutProps) {
  const { connected, checking, catalog } = useBackendStatus();

  return (
    <div className="auth-shell">
      <section className="auth-hero" aria-label="Platform Overview">
        <div className="auth-hero-inner">
          <div className="auth-brand-row">
            <div className="auth-logo" aria-hidden="true">
              VI
            </div>
            <div>
              <h1 className="auth-brand-title">VisionInspect AI</h1>
              <p className="auth-brand-subtitle">
                Manufacturing Defect Detection and Automated Quality Inspection Platform
              </p>
            </div>
          </div>

          <div className="auth-hero-copy">
            <h2>Deterministic Quality Inspection Backed by Dual-Model Computer Vision</h2>
            <p>
              Sign in with your plant inspection credentials to submit production imagery,
              inspect localized PatchCore and U-Net evidence, and review fail-safe QC
              audit records.
            </p>
          </div>

          <ul className="auth-feature-list">
            <li>
              <Cpu size={18} aria-hidden="true" />
              <div>
                <strong>Dual-Model Inspection Engine</strong>
                <span>
                  Independent PatchCore k-NN anomaly scoring and category-calibrated U-Net
                  defect segmentation across bottle, metal_nut, and tile lines.
                </span>
              </div>
            </li>
            <li>
              <ShieldCheck size={18} aria-hidden="true" />
              <div>
                <strong>Fail-Safe Quality Governance &amp; RBAC</strong>
                <span>
                  Server-managed HttpOnly session security, least-privilege inspector
                  access, and non-fabricated UNDECIDED policy defaults.
                </span>
              </div>
            </li>
            <li>
              <Database size={18} aria-hidden="true" />
              <div>
                <strong>Auditable Artifact Persistence</strong>
                <span>
                  PostgreSQL inspection traceability paired with SHA-256 verified visual
                  overlay retrieval.
                </span>
              </div>
            </li>
          </ul>
        </div>
      </section>

      <main className="auth-main">
        <div className="auth-card">
          <div className="auth-card-top">
            <div>
              <h2 className="auth-card-title">{heading}</h2>
              <p className="auth-card-subtitle">{subheading}</p>
            </div>
            <div className="auth-api-pill" aria-live="polite">
              {checking ? (
                <span className="status-badge status-badge--info">Checking API</span>
              ) : connected ? (
                <span className="status-badge status-badge--pass">
                  <Wifi size={12} aria-hidden="true" />
                  <span>API Connected ({catalog?.active_protocol ?? "ready"})</span>
                </span>
              ) : (
                <span className="status-badge status-badge--reject">
                  <WifiOff size={12} aria-hidden="true" />
                  <span>API Unreachable</span>
                </span>
              )}
            </div>
          </div>

          {children}
        </div>
      </main>
    </div>
  );
}
