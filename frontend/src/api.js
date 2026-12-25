const AUTH_KEY = "smart-cctv-basic-auth";

export function getStoredAuth() {
  return sessionStorage.getItem(AUTH_KEY) || "";
}

export function clearStoredAuth() {
  sessionStorage.removeItem(AUTH_KEY);
}

async function parseResponse(response) {
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const detail = payload && typeof payload === "object"
      ? (payload.detail || payload.message || JSON.stringify(payload))
      : payload;
    throw new Error("HTTP " + response.status + ": " + (detail || response.statusText));
  }

  return payload;
}

export async function signIn(username, password) {
  const authorization = "Basic " + window.btoa(username + ":" + password);
  const response = await fetch("/api/alerts/", {
    headers: { Accept: "application/json", Authorization: authorization }
  });

  if (response.status === 401 || response.status === 403) {
    throw new Error("Login failed. Check your Django username and password, and confirm the user is active.");
  }
  if (!response.ok) {
    throw new Error("Django API returned HTTP " + response.status + ". Check that Django is running on port 8001.");
  }

  sessionStorage.setItem(AUTH_KEY, authorization);
  return true;
}

export async function apiRequest(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("Accept", "application/json");

  const authorization = getStoredAuth();
  if (authorization) headers.set("Authorization", authorization);

  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  if (options.body && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(path, { ...options, headers });
  return parseResponse(response);
}

export async function loadDashboardData() {
  const [cameras, incidents, alerts] = await Promise.all([
    apiRequest("/api/cameras/"),
    apiRequest("/api/incidents/"),
    apiRequest("/api/alerts/")
  ]);

  return {
    cameras: Array.isArray(cameras) ? cameras : (cameras.results || []),
    incidents: Array.isArray(incidents) ? incidents : (incidents.results || []),
    alerts: Array.isArray(alerts) ? alerts : (alerts.results || [])
  };
}

async function readHealth(path) {
  try {
    const response = await fetch(path, {
      headers: { Accept: "application/json" }
    });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}

export async function loadServiceHealth() {
  const [django, ai] = await Promise.all([
    readHealth("/api/health/"),
    readHealth("/health/")
  ]);

  return {
    django: { status: django ? "online" : "offline" },
    ai: { status: ai ? "online" : "offline" },
    database: {
      status: django?.database?.status || "unknown",
      engine: django?.database?.engine || ""
    }
  };
}

export function createCamera(camera) {
  return apiRequest("/api/cameras/", {
    method: "POST",
    body: JSON.stringify(camera)
  });
}

export function updateAlert(alertId, status) {
  return apiRequest("/api/alerts/" + alertId + "/", {
    method: "PATCH",
    body: JSON.stringify({ status })
  });
}

export async function uploadVideo(file) {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch("/process-video/", {
    method: "POST",
    body: form
  });

  return parseResponse(response);
}