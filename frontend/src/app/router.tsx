import { Route, Routes } from "react-router-dom";
import { DashboardPage } from "../pages/DashboardPage";
import { InspectionHistoryPage } from "../pages/InspectionHistoryPage";
import { InspectionResultsPage } from "../pages/InspectionResultsPage";
import { NewInspectionPage } from "../pages/NewInspectionPage";
import { NotFoundPage } from "../pages/NotFoundPage";

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<DashboardPage />} />
      <Route path="/inspections/new" element={<NewInspectionPage />} />
      <Route path="/inspections/history" element={<InspectionHistoryPage />} />
      <Route path="/inspections/:inspectionId" element={<InspectionResultsPage />} />
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}
