import type { QCDecisionSummarySchema } from "../../types/api";
import {
  DISPOSITION_META,
  formatAgreementLabel,
  formatTimestamp,
} from "../../utils/formatters";
import { DispositionBadge } from "../common/StatusBadge";

interface QCEvaluationCardProps {
  decision: QCDecisionSummarySchema | null;
}

export function QCEvaluationCard({ decision }: QCEvaluationCardProps) {
  if (!decision) {
    return (
      <section className="card" aria-labelledby="qc-decision-heading">
        <div className="card-header">
          <div>
            <h3 id="qc-decision-heading" className="card-title">
              Quality Control Decision
            </h3>
            <p className="card-subtitle">
              No persisted QC decision record is available for this inspection.
            </p>
          </div>
          <DispositionBadge disposition="UNDECIDED" />
        </div>
      </section>
    );
  }

  const meta = DISPOSITION_META[decision.disposition] ?? DISPOSITION_META.UNDECIDED;
  const showUnconfiguredNotice =
    decision.disposition === "UNDECIDED" || !decision.policy_configured;

  return (
    <section className="card" aria-labelledby="qc-decision-heading">
      <div className="card-header">
        <div>
          <h3 id="qc-decision-heading" className="card-title">
            Quality Control Decision Engine Output
          </h3>
          <p className="card-subtitle">{meta.summary}</p>
        </div>
        <DispositionBadge disposition={decision.disposition} />
      </div>

      {showUnconfiguredNotice && (
        <div className="alert alert--info" style={{ marginBottom: 14 }} role="note">
          <div>
            <strong>Organizational QC Policy Notice:</strong>{" "}
            {!decision.policy_configured
              ? "Shipped quality policy tolerances are currently unconfigured (`policy_configured: false`). No PASS or REJECT rule was synthesized."
              : "Backend returned UNDECIDED because definitive rule criteria or evidence could not be satisfied."}
          </div>
        </div>
      )}

      <dl className="kv-list">
        <dt>Disposition</dt>
        <dd>
          <strong>{decision.disposition}</strong>
        </dd>

        <dt>Backend Explanation</dt>
        <dd>{decision.explanation}</dd>

        <dt>Reason Codes</dt>
        <dd className="mono">
          {decision.reason_codes.length > 0 ? decision.reason_codes.join(", ") : "—"}
        </dd>

        <dt>Operational / Approval Status</dt>
        <dd className="mono">
          {decision.operational_status} | {decision.approval_status}
        </dd>

        <dt>Policy Configured / Version</dt>
        <dd className="mono">
          {decision.policy_configured ? "Configured" : "Unconfigured"} (
          {decision.policy_version})
        </dd>

        <dt>Model Agreement</dt>
        <dd>{formatAgreementLabel(decision.model_agreement)}</dd>

        <dt>Evaluated Rule IDs</dt>
        <dd className="mono">
          {decision.evaluated_rule_ids.length > 0
            ? decision.evaluated_rule_ids.join(", ")
            : "—"}
        </dd>

        <dt>Triggered / Skipped Rules</dt>
        <dd className="mono">
          Triggered:{" "}
          {decision.triggered_rule_ids.length > 0
            ? decision.triggered_rule_ids.join(", ")
            : "none"}{" "}
          | Skipped:{" "}
          {decision.skipped_rule_ids.length > 0
            ? decision.skipped_rule_ids.join(", ")
            : "none"}
        </dd>

        <dt>Decided At</dt>
        <dd>{formatTimestamp(decision.decided_at)}</dd>
      </dl>

      {decision.warnings.length > 0 && (
        <div className="alert alert--warning" style={{ marginTop: 14 }} role="note">
          <div>
            <strong>QC Engine Warnings:</strong>
            <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
              {decision.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
