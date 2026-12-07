import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("VisionInspect UI error boundary caught:", error.message, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <main className="main-content" style={{ maxWidth: 680, marginTop: 48 }}>
          <div className="card" role="alert">
            <h2 className="card-title">Unexpected Application Error</h2>
            <p className="card-subtitle" style={{ marginTop: 8 }}>
              A rendering error interrupted this view. No inspection data was fabricated or altered.
            </p>
            <div style={{ marginTop: 16, display: "flex", gap: 10 }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => this.setState({ error: null })}
              >
                Recover View
              </button>
              <a href="/" className="btn">
                Return to Dashboard
              </a>
            </div>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}
