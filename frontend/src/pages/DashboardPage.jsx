import { useCallback, useEffect, useState } from "react";
import { HealthBadge } from "../components/HealthBadge.jsx";
import { fetchHealth } from "../services/apiClient.js";

/**
 * Foundation landing view showing live backend connectivity and active modules.
 */
export function DashboardPage() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadHealth = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const payload = await fetchHealth();
      setHealth(payload);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : "Failed to reach /api/health");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
  }, [loadHealth]);

  return (
    <main className="page-container">
      <header className="page-header">
        <div>
          <h1>WildSense AI</h1>
          <p className="subtitle">
            Modular multimodal wildlife intelligence platform — foundation phase
          </p>
        </div>
        <HealthBadge health={health} loading={loading} error={error} onRefresh={loadHealth} />
      </header>

      <section className="card">
        <h2>Backend Status</h2>
        {error && <p className="error-text">{error}</p>}
        {!error && health && (
          <dl className="status-grid">
            <div>
              <dt>Application</dt>
              <dd>
                {health.app_name} v{health.version}
              </dd>
            </div>
            <div>
              <dt>Environment</dt>
              <dd>{health.environment}</dd>
            </div>
            <div>
              <dt>Database</dt>
              <dd>
                {health.database?.engine} ({health.database?.status})
              </dd>
            </div>
            <div>
              <dt>Checked At (UTC)</dt>
              <dd>{health.timestamp}</dd>
            </div>
          </dl>
        )}
        {!error && !health && loading && <p>Contacting /api/health...</p>}
      </section>

      <section className="card">
        <h2>Pipeline Readiness</h2>
        <p className="muted">
          Core API, configuration, SQLite persistence, and canonical detection schemas are ready.
          Modality engines and decision pipelines are intentionally unimplemented in this phase.
        </p>
      </section>
    </main>
  );
}
