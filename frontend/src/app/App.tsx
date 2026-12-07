import { BrowserRouter } from "react-router-dom";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { BackendStatusProvider } from "./providers";
import { AppRoutes } from "./router";

export function App() {
  return (
    <ErrorBoundary>
      <BackendStatusProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </BackendStatusProvider>
    </ErrorBoundary>
  );
}

export default App;
