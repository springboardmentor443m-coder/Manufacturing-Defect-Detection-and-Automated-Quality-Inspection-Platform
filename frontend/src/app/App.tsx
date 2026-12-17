import { BrowserRouter } from "react-router-dom";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { AuthProvider, BackendStatusProvider } from "./providers";
import { AppRoutes } from "./router";

export function App() {
  return (
    <ErrorBoundary>
      <AuthProvider>
        <BackendStatusProvider>
          <BrowserRouter>
            <AppRoutes />
          </BrowserRouter>
        </BackendStatusProvider>
      </AuthProvider>
    </ErrorBoundary>
  );
}

export default App;
