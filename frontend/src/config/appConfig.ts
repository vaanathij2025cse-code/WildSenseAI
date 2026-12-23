export type AnalysisMode = "fast" | "wildlife_discovery" | "deep_analysis";

export type PageKey =
  | "overview"
  | "datasets"
  | "analyze"
  | "wildlife"
  | "acoustic"
  | "biodiversity"
  | "anomalies"
  | "observations"
  | "alerts"
  | "research"
  | "ghost"
  | "settings";

export interface NavItemConfig {
  key: PageKey;
  path: string;
  label: string;
  shortLabel: string;
  description: string;
  enabled: boolean;
}

export interface AppConfig {
  appName: string;
  fullTitle: string;
  tagline: string;
  versionLabel: string;
  defaultAnalysisMode: AnalysisMode;
  defaultMonitoringProfile: string;
  defaultSensorZone: string;
  defaultConfidenceThreshold: number;
  defaultRequestTimeoutMs: number;
  terms: {
    observationSingular: string;
    observationPlural: string;
    zoneLabel: string;
    reviewerLabel: string;
  };
  features: {
    enableSampleMediaPicker: boolean;
    enableAutoSaveOption: boolean;
    enableAcousticClustering: boolean;
    enableBaselineTraining: boolean;
    enableHumanVerification: boolean;
    enableRuleEditing: boolean;
    enableExport: boolean;
  };
  dashboardMetrics: Array<
    | "total_observations"
    | "unique_observed_species"
    | "verified_species_count"
    | "uncertain_observations"
    | "open_alerts"
  >;
  navigation: NavItemConfig[];
}

export const appConfig: AppConfig = {
  appName: "EchoSpoor",
  fullTitle: "EchoSpoor – Multimodal Biodiversity Discovery, Open-Set Species Recognition & Ecological Intelligence",
  tagline: "Every Echo. Every Trace. A Discovery.",
  versionLabel: "Offline Field Stack v1.0",
  defaultAnalysisMode: "wildlife_discovery",
  defaultMonitoringProfile: "biodiversity_monitoring",
  defaultSensorZone: "",
  defaultConfidenceThreshold: 0.25,
  defaultRequestTimeoutMs: 180000, // Generous CPU inference timeout (3 min for SpeciesNet/video)
  terms: {
    observationSingular: "Observation",
    observationPlural: "Observations",
    zoneLabel: "Sensor Zone",
    reviewerLabel: "Local Reviewer ID (non-auth session tag)",
  },
  features: {
    enableSampleMediaPicker: true,
    enableAutoSaveOption: true,
    enableAcousticClustering: true,
    enableBaselineTraining: true,
    enableHumanVerification: true,
    enableRuleEditing: true,
    enableExport: true,
  },
  dashboardMetrics: [
    "total_observations",
    "unique_observed_species",
    "verified_species_count",
    "uncertain_observations",
    "open_alerts",
  ],
  navigation: [
    {
      key: "overview",
      path: "/",
      label: "Overview",
      shortLabel: "Overview",
      description: "Live database counts, alerts & system readiness",
      enabled: true,
    },
    {
      key: "datasets",
      path: "/datasets",
      label: "Dataset Intelligence",
      shortLabel: "Datasets",
      description: "Local sources, sample quality and evaluation splits",
      enabled: true,
    },
    {
      key: "analyze",
      path: "/analyze",
      label: "Multimodal Analyzer",
      shortLabel: "Analyze",
      description: "Image, video & audio inference + cross-modal fusion",
      enabled: true,
    },
    {
      key: "wildlife",
      path: "/wildlife",
      label: "Wildlife Discovery",
      shortLabel: "Wildlife",
      description: "MegaDetector + SpeciesNet taxonomy & YOLO comparison",
      enabled: true,
    },
    {
      key: "acoustic",
      path: "/acoustic",
      label: "Acoustic Laboratory",
      shortLabel: "Acoustic",
      description: "Waveform playback, YAMNet & BirdNET + similarity search",
      enabled: true,
    },
    {
      key: "biodiversity",
      path: "/biodiversity",
      label: "Biodiversity Intelligence",
      shortLabel: "Biodiversity",
      description: "Richness, Shannon H', Simpson (1-D) & activity trends",
      enabled: true,
    },
    {
      key: "anomalies",
      path: "/anomalies",
      label: "Anomaly Explorer",
      shortLabel: "Anomalies",
      description: "Isolation Forest baselines, DBSCAN & 2D PCA embeddings",
      enabled: true,
    },
    {
      key: "observations",
      path: "/observations",
      label: "Observation History",
      shortLabel: "History",
      description: "Search, inspect, delete & export stored records",
      enabled: true,
    },
    {
      key: "alerts",
      path: "/alerts",
      label: "Alerts & Verification",
      shortLabel: "Alerts",
      description: "Decision rule alerts & human-in-the-loop review",
      enabled: true,
    },
    {
      key: "research",
      path: "/research",
      label: "AI Research Assistant",
      shortLabel: "Research",
      description: "Investigation guidance, evidence and retrieval evaluation",
      enabled: true,
    },
    {
      key: "ghost",
      path: "/ghost",
      label: "Ghost Population",
      shortLabel: "Ghost",
      description: "Occupancy, local loss, sampling bias and field verification",
      enabled: true,
    },
    {
      key: "settings",
      path: "/settings",
      label: "Models & Rules",
      shortLabel: "Settings",
      description: "Offline model availability & configurable decision rules",
      enabled: true,
    },
  ],
};
