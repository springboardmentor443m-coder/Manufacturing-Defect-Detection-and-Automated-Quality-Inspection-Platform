import React, { useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import AnalyticsPage from "./pages/AnalyticsPage";
import DashboardPage from "./pages/DashboardPage";
import InspectionHistoryPage from "./pages/InspectionHistoryPage";
import InspectionResultsPage from "./pages/InspectionResultsPage";
import ModelInfoPage from "./pages/ModelInfoPage";
import NewInspectionPage from "./pages/NewInspectionPage";
import SettingsPage from "./pages/SettingsPage";

export default function App() {
  const [latestInspection, setLatestInspection] = useState(null);

  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route
            path="inspect"
            element={
              <NewInspectionPage onInspectionComplete={setLatestInspection} />
            }
          />
          <Route
            path="results"
            element={<InspectionResultsPage latestInspection={latestInspection} />}
          />
          <Route
            path="results/:id"
            element={<InspectionResultsPage latestInspection={latestInspection} />}
          />
          <Route path="history" element={<InspectionHistoryPage />} />
          <Route path="analytics" element={<AnalyticsPage />} />
          <Route path="models" element={<ModelInfoPage />} />
          <Route path="settings" element={<SettingsPage />} />
        </Route>

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
