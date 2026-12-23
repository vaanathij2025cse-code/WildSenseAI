import {useEffect, useState} from "react";
import {API_BASE_URL} from "../services/apiClient";

export function usePilot() {
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch(API_BASE_URL + "/api/v1/discovery/representation-status", {signal:controller.signal})
      .then(response => response.ok ? response.json() : null)
      .then(status => setReady(status?.ready === true))
      .catch(() => {});
    return () => controller.abort();
  }, []);
  return ready;
}
