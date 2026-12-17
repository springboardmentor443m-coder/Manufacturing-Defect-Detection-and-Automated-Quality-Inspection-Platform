import { useState, type ReactNode } from "react";
import { NavLink, useNavigate } from "react-router-dom";
import {
  Activity,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  PlusSquare,
  RefreshCw,
  ShieldCheck,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { useAuth } from "../../hooks/useAuth";
import { useBackendStatus } from "../../hooks/useBackendStatus";
import { StatusBadge } from "../common/StatusBadge";

interface AppShellProps {
  pageTitle: string;
  pageSubtitle?: string;
  children: ReactNode;
}

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/inspections/new", label: "New Inspection", icon: PlusSquare, end: false },
  { to: "/inspections/history", label: "Inspection History", icon: History, end: false },
];

export function AppShell({ pageTitle, pageSubtitle, children }: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const { connected, checking, catalog, refresh } = useBackendStatus();
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  async function handleLogout() {
    setSigningOut(true);
    try {
      await logout();
      navigate("/login", { replace: true });
    } finally {
      setSigningOut(false);
    }
  }

  return (
    <div className="app-shell">
      <div
        className={`sidebar-overlay ${mobileOpen ? "open" : ""}`}
        onClick={() => setMobileOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
        <div className="sidebar-brand">
          <div className="sidebar-logo" aria-hidden="true">
            VI
          </div>
          <div className="sidebar-brand-text">
            <h1>VisionInspect AI</h1>
            <span>Manufacturing Quality Platform</span>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `nav-link ${isActive ? "active" : ""}`
                }
              >
                <Icon size={17} aria-hidden="true" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          {user ? (
            <div className="sidebar-user-card">
              <div className="sidebar-user-meta">
                <strong className="sidebar-user-name">{user.full_name}</strong>
                <span className="sidebar-user-email">{user.email}</span>
                <span className="sidebar-role-pill">
                  <ShieldCheck size={12} aria-hidden="true" />
                  <span>{user.role}</span>
                </span>
              </div>
              <button
                type="button"
                className="sidebar-logout-btn"
                onClick={handleLogout}
                disabled={signingOut}
              >
                <LogOut size={14} aria-hidden="true" />
                <span>{signingOut ? "Signing Out..." : "Sign Out"}</span>
              </button>
            </div>
          ) : (
            <>
              <strong>Authenticated Session</strong>
              <div>Protected inspection routes require an active operator session.</div>
            </>
          )}
        </div>
      </aside>

      <div className="main-column">
        <header className="top-header">
          <div className="header-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileOpen((prev) => !prev)}
              aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
              aria-expanded={mobileOpen}
            >
              {mobileOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
            <div>
              <h2 className="header-title">{pageTitle}</h2>
              {pageSubtitle && <p className="header-subtitle">{pageSubtitle}</p>}
            </div>
          </div>

          <div className="connectivity-bar" aria-live="polite">
            {checking ? (
              <StatusBadge label="Checking API" tone="info" />
            ) : connected ? (
              <span
                className="status-badge status-badge--pass"
                role="status"
                aria-label="Backend API Connected"
              >
                <Wifi size={14} aria-hidden="true" />
                <span>
                  API Connected
                  {catalog?.active_protocol ? ` (${catalog.active_protocol})` : ""}
                </span>
              </span>
            ) : (
              <span
                className="status-badge status-badge--reject"
                role="status"
                aria-label="Backend API Unreachable"
              >
                <WifiOff size={14} aria-hidden="true" />
                <span>API Unreachable</span>
              </span>
            )}
            <button
              type="button"
              className="btn btn-sm"
              onClick={refresh}
              disabled={checking}
              title="Refresh backend connectivity and model catalog"
            >
              <RefreshCw size={13} aria-hidden="true" />
              <span>{checking ? "Checking..." : "Check API"}</span>
            </button>
          </div>
        </header>

        <main className="main-content">
          <div className="sr-only" aria-hidden="true">
            <Activity size={1} />
          </div>
          {children}
        </main>
      </div>
    </div>
  );
}
