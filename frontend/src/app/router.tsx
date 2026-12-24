import { Route, Routes } from "react-router-dom";
import { RequireAuth } from "../components/auth/RequireAuth";
import { DashboardPage } from "../pages/DashboardPage";
import { ForgotPasswordPage } from "../pages/ForgotPasswordPage";
import { InspectionHistoryPage } from "../pages/InspectionHistoryPage";
import { InspectionResultsPage } from "../pages/InspectionResultsPage";
import { LoginPage } from "../pages/LoginPage";
import { NewInspectionPage } from "../pages/NewInspectionPage";
import { NotFoundPage } from "../pages/NotFoundPage";
import { RegisterPage } from "../pages/RegisterPage";

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/welcome" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route path="/forgot-password" element={<ForgotPasswordPage />} />

      <Route
        path="/"
        element={
          <RequireAuth>
            <DashboardPage />
          </RequireAuth>
        }
      />
      <Route
        path="/inspections/new"
        element={
          <RequireAuth>
            <NewInspectionPage />
          </RequireAuth>
        }
      />
      <Route
        path="/inspections/history"
        element={
          <RequireAuth>
            <InspectionHistoryPage />
          </RequireAuth>
        }
      />
      <Route
        path="/inspections/:inspectionId"
        element={
          <RequireAuth>
            <InspectionResultsPage />
          </RequireAuth>
        }
      />
      <Route
        path="*"
        element={
          <RequireAuth>
            <NotFoundPage />
          </RequireAuth>
        }
      />
    </Routes>
  );
}
