/**
 * Displays the live health status reported by GET /api/health.
 */
export function HealthBadge({ health, loading, error, onRefresh }) {
  let badgeClass = "badge badge-neutral";
  let label = "Checking backend...";

  if (!loading && error) {
    badgeClass = "badge badge-error";
    label = "Backend unreachable";
  } else if (!loading && health) {
    badgeClass = health.status === "ok" ? "badge badge-ok" : "badge badge-warn";
    label = `Backend: ${health.status.toUpperCase()} (${health.database?.engine || "sqlite"}: ${
      health.database?.status || "unknown"
    })`;
  }

  return (
    <div className="health-bar">
      <span className={badgeClass}>{label}</span>
      <button type="button" className="refresh-btn" onClick={onRefresh} disabled={loading}>
        {loading ? "Refreshing..." : "Refresh"}
      </button>
    </div>
  );
}
