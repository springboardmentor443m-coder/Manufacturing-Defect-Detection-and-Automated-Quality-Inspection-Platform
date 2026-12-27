import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

api.interceptors.request.use((config) => {
  try {
    const saved = localStorage.getItem("visioninspect_user");
    if (saved) {
      const parsed = JSON.parse(saved);
      if (parsed?.access_token) {
        config.headers.Authorization = `Bearer ${parsed.access_token}`;
      }
    }
  } catch {
    // Ignore malformed localStorage entries
  }
  return config;
});

export async function checkBackendHealth() {
  const { data } = await api.get("/health");
  return data;
}

export function getArtifactUrl(relativePath) {
  if (!relativePath) return "";
  if (relativePath.startsWith("http")) return relativePath;
  return `${API_BASE_URL}${relativePath}`;
}

export async function loginInspector(email, password) {
  const { data } = await api.post("/auth/login", { email, password });
  return data;
}

export async function fetchAnalyticsOverview(params = {}) {
  const { data } = await api.get("/analytics/overview", { params });
  return data;
}

export async function fetchModelsInfo() {
  const { data } = await api.get("/models");
  return data;
}

export async function runInspection({ file, category, modelName }) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("category", category);
  formData.append("model_name", modelName);
  const { data } = await api.post("/inspections", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function fetchInspectionById(id) {
  const { data } = await api.get(`/inspections/${id}`);
  return data;
}

export async function fetchInspections(params = {}) {
  const { data } = await api.get("/inspections", { params });
  return data;
}

export async function deleteInspection(id) {
  const { data } = await api.delete(`/inspections/${id}`);
  return data;
}

export async function fetchQualityRules() {
  const { data } = await api.get("/settings/rules");
  return data;
}

export async function updateQualityRules(rules) {
  const { data } = await api.put("/settings/rules", rules);
  return data;
}
