/**
 * Centralized API client for AirFare Intelligence.
 * Communicates with the Phase 6 FastAPI backend using Fetch API.
 */

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

function resolveApiBaseUrl() {
  const params = new URLSearchParams(window.location.search);
  const queryOverride = params.get("api");
  if (queryOverride) {
    return queryOverride.replace(/\/+$/, "");
  }
  if (typeof window.AIRFARE_API_BASE_URL === "string" && window.AIRFARE_API_BASE_URL.trim()) {
    return window.AIRFARE_API_BASE_URL.trim().replace(/\/+$/, "");
  }
  if (
    window.location.protocol.startsWith("http") &&
    window.location.port !== "5500" &&
    window.location.origin
  ) {
    return window.location.origin.replace(/\/+$/, "");
  }
  return DEFAULT_API_BASE_URL;
}

export const API_BASE_URL = resolveApiBaseUrl();

/**
 * Perform a JSON Fetch request with clean HTTP & network error normalization.
 */
async function requestJson(path, options = {}) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs ?? 15000;
  const timerId = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method: options.method || "GET",
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
      },
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });

    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await response.json().catch(() => null)
      : null;

    if (!response.ok) {
      let detail = `Request failed with HTTP ${response.status}.`;
      if (payload && typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (payload && Array.isArray(payload.detail)) {
        detail = payload.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "input";
            return `${loc || "field"}: ${item.msg || "invalid value"}`;
          })
          .join("; ");
      }
      const err = new Error(detail);
      err.status = response.status;
      throw err;
    }

    if (!payload || typeof payload !== "object") {
      throw new Error("Unexpected non-JSON response received from API.");
    }
    return payload;
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("Request timed out while waiting for the API server.");
    }
    if (error instanceof TypeError) {
      throw new Error(
        `Unable to reach the backend API at ${API_BASE_URL}. Confirm FastAPI is running.`
      );
    }
    throw error;
  } finally {
    window.clearTimeout(timerId);
  }
}

export function fetchHealth() {
  return requestJson("/health", { timeoutMs: 5000 });
}

export function fetchMetadata() {
  return requestJson("/metadata", { timeoutMs: 8000 });
}

export function predictSingleFare(itinerary) {
  return requestJson("/predict", {
    method: "POST",
    body: itinerary,
    timeoutMs: 12000,
  });
}

export function predictBatchFares(records) {
  return requestJson("/predict/batch", {
    method: "POST",
    body: { records },
    timeoutMs: 20000,
  });
}

export function fetchInsights() {
  return requestJson("/insights", { timeoutMs: 10000 });
}
