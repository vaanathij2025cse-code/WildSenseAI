import React, { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  AudioLines,
  BellRing,
  Binoculars,
  ChevronLeft,
  ChevronRight,
  Database,
  Files,
  FlaskConical,
  Ghost,
  LayoutDashboard,
  Menu,
  Radar,
  ScanSearch,
  Settings,
  Trees,
  X,
} from "lucide-react";
import { appConfig, type PageKey } from "../config/appConfig";
import { apiClient } from "../services/apiClient";
import type { HealthResponse } from "../types/api";

const PAGE_ICONS: Record<PageKey, React.ComponentType<{ className?: string }>> = {
  overview: LayoutDashboard,
  datasets: Files,
  analyze: ScanSearch,
  wildlife: Binoculars,
  acoustic: AudioLines,
  biodiversity: Trees,
  anomalies: Radar,
  observations: Database,
  alerts: BellRing,
  research: FlaskConical,
  ghost: Ghost,
  settings: Settings,
};

export function Layout() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const location = useLocation();

  const enabledNav = appConfig.navigation.filter((n) => n.enabled);
  const activeNav = enabledNav.find((n) => n.path === location.pathname) || enabledNav[0];

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    let mounted = true;
    const poll = async () => {
      try {
        const res = await apiClient.fetchHealth();
        if (mounted) {
          setHealth(res);
          setBackendOffline(false);
        }
      } catch {
        if (mounted) setBackendOffline(true);
      }
    };
    poll();
    const timer = window.setInterval(poll, 30000);
    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, []);

  const primary = ["analyze", "ghost", "research"];
  const sidebarLinks = (main:boolean) => enabledNav.filter(item=>primary.includes(item.key)===main).map((item) => {
      const Icon = PAGE_ICONS[item.key];
      return (
        <NavLink key={item.key} to={item.path} end={item.path === "/"}
          title={collapsed ? item.label : item.description}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-xl px-3 py-2.5 text-xs font-medium transition-colors ${
              isActive ? "bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/35"
                : "text-slate-300 hover:bg-[#16241e] hover:text-slate-100"
            }`
          }>
          <Icon className="h-4 w-4 shrink-0 text-emerald-400/90" />
          {!collapsed && <span className="truncate">{item.label}</span>}
        </NavLink>
      );
    });

  const SidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-[#203029] px-4 py-4">
        {!collapsed && (
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-600/20 text-emerald-400 ring-1 ring-emerald-500/30">
                <Trees className="h-4 w-4" />
              </span>
              <span className="truncate text-sm font-bold tracking-tight text-slate-50">
                {appConfig.appName}
              </span>
            </div>
            <p className="mt-1 truncate text-[10px] text-emerald-300/70">
              {appConfig.versionLabel}
            </p>
          </div>
        )}
        <button
          type="button"
          onClick={() => setCollapsed((c) => !c)}
          className="hidden rounded-lg border border-[#24362e] bg-[#14221c] p-1.5 text-slate-300 hover:text-white lg:inline-flex"
          aria-label="Toggle sidebar"
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
        </button>
        <button
          type="button"
          onClick={() => setMobileOpen(false)}
          className="rounded-lg p-1 text-slate-400 hover:text-white lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-2.5 py-3">
        {sidebarLinks(true)}
        <details open={!primary.includes(activeNav.key) && activeNav.key !== "overview"}>
          <summary className="cursor-pointer p-3 text-xs text-slate-300">{collapsed ? "..." : "More pages"}</summary>
          {sidebarLinks(false)}
        </details>
      </nav>

      {!collapsed && (
        <div className="border-t border-[#203029] p-3 text-[11px] text-slate-400">
          <p className="font-medium text-slate-300">Profile: {appConfig.defaultMonitoringProfile}</p>
          <p className="mt-0.5 leading-snug text-slate-500">{appConfig.tagline}</p>
        </div>
      )}
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#0b1310] text-slate-100">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-[#203029] bg-[#0e1713] transition-all duration-200 lg:block ${
          collapsed ? "w-[70px]" : "w-64"
        }`}
      >
        <div className="sticky top-0 h-screen">{SidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-50 h-full w-64 border-r border-[#203029] bg-[#0e1713]">
            {SidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-[#203029] bg-[#0b1310]/90 px-4 py-3 backdrop-blur sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-[#24362e] bg-[#111c17] p-1.5 text-slate-200 lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold text-slate-100 sm:text-base">
                {activeNav?.label}
              </h1>
              <p className="hidden truncate text-xs text-slate-400 sm:block">
                {activeNav?.description}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
                backendOffline
                  ? "border-red-500/40 bg-red-950/50 text-red-200"
                  : health
                    ? "border-emerald-500/35 bg-emerald-950/45 text-emerald-300"
                    : "border-slate-600/50 bg-slate-800/50 text-slate-300"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              {backendOffline
                ? "API Disconnected"
                : health
                  ? `API ${health.status} • SQLite ${health.database.status}`
                  : "Checking API..."}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
