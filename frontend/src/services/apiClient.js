const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || "";
const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

/**
 * Perform a JSON HTTP request against the WildSense AI backend.
 * @param {string} path
 * @param {RequestInit} [options]
 * @returns {Promise<any>}
 */
export async function apiRequest(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    throw new Error(`API request failed (${response.status} ${response.statusText})`);
  }

  return response.json();
}

/**
 * Query backend health and SQLite connectivity status.
 * @returns {Promise<object>}
 */
export function fetchHealth() {
  return apiRequest("/api/health");
}
