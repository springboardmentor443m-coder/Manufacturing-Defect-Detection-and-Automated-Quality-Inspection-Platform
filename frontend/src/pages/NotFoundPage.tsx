import { Link } from "react-router-dom";
import { EmptyStateCard } from "../components/common/StateFeedback";
import { AppShell } from "../components/layout/AppShell";

export function NotFoundPage() {
  return (
    <AppShell
      pageTitle="Page Not Found"
      pageSubtitle="The requested VisionInspect AI view does not exist."
    >
      <EmptyStateCard
        title="404 — Route Not Found"
        description="Check the URL or navigate back to the Quality Inspection Dashboard or submit a new inspection."
        action={
          <div style={{ display: "flex", gap: 10, justifyContent: "center", flexWrap: "wrap" }}>
            <Link to="/" className="btn btn-primary">
              Go to Dashboard
            </Link>
            <Link to="/inspections/new" className="btn">
              New Inspection
            </Link>
          </div>
        }
      />
    </AppShell>
  );
}
