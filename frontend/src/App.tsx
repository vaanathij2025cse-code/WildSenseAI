import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { appConfig } from "./config/appConfig";
import { Layout } from "./components/Layout";
import { ToastProvider } from "./components/ToastProvider";
import { OverviewPage } from "./pages/OverviewPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { AnalyzePage } from "./pages/AnalyzePage";
import { WildlifePage } from "./pages/WildlifePage";
import { AcousticPage } from "./pages/AcousticPage";
import { BiodiversityPage } from "./pages/BiodiversityPage";
import { AnomaliesPage } from "./pages/AnomaliesPage";
import { ObservationsPage } from "./pages/ObservationsPage";
import { AlertsPage } from "./pages/AlertsPage";
import { ResearchLabPage } from "./pages/ResearchLabPage";
import { GhostPopulationPage } from "./pages/GhostPopulationPage";
import { SettingsPage } from "./pages/SettingsPage";

const PAGE_ELEMENTS = {
  overview: <OverviewPage />,
  datasets: <DatasetsPage />,
  analyze: <AnalyzePage />,
  wildlife: <WildlifePage />,
  acoustic: <AcousticPage />,
  biodiversity: <BiodiversityPage />,
  anomalies: <AnomaliesPage />,
  observations: <ObservationsPage />,
  alerts: <AlertsPage />,
  research: <ResearchLabPage />,
  ghost: <GhostPopulationPage />,
  settings: <SettingsPage />,
};

export function App() {
  const enabledPages = appConfig.navigation.filter((n) => n.enabled);

  return (
    <ToastProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            {enabledPages.map((item) => (
              <Route
                key={item.key}
                path={item.path}
                element={PAGE_ELEMENTS[item.key]}
              />
            ))}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ToastProvider>
  );
}

export default App;
