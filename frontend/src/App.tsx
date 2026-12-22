import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { appConfig } from "./config/appConfig";
import { Layout } from "./components/Layout";
import { ToastProvider } from "./components/ToastProvider";
const OverviewPage = React.lazy(() => import("./pages/OverviewPage").then(m => ({default:m.OverviewPage})));
const DatasetsPage = React.lazy(() => import("./pages/DatasetsPage").then(m => ({default:m.DatasetsPage})));
const AnalyzePage = React.lazy(() => import("./pages/AnalyzePage").then(m => ({default:m.AnalyzePage})));
const WildlifePage = React.lazy(() => import("./pages/WildlifePage").then(m => ({default:m.WildlifePage})));
const AcousticPage = React.lazy(() => import("./pages/AcousticPage").then(m => ({default:m.AcousticPage})));
const BiodiversityPage = React.lazy(() => import("./pages/BiodiversityPage").then(m => ({default:m.BiodiversityPage})));
const AnomaliesPage = React.lazy(() => import("./pages/AnomaliesPage").then(m => ({default:m.AnomaliesPage})));
const ObservationsPage = React.lazy(() => import("./pages/ObservationsPage").then(m => ({default:m.ObservationsPage})));
const AlertsPage = React.lazy(() => import("./pages/AlertsPage").then(m => ({default:m.AlertsPage})));
const ResearchLabPage = React.lazy(() => import("./pages/ResearchLabPage").then(m => ({default:m.ResearchLabPage})));
const GhostPopulationPage = React.lazy(() => import("./pages/GhostPopulationPage").then(m => ({default:m.GhostPopulationPage})));
const SettingsPage = React.lazy(() => import("./pages/SettingsPage").then(m => ({default:m.SettingsPage})));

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
        <React.Suspense fallback={<p role="status" className="p-6">Loading workspace...</p>}>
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
        </Routes></React.Suspense>
      </BrowserRouter>
    </ToastProvider>
  );
}

export default App;
