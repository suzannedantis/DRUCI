import axios from "axios";
import useStore from "../store";

const isLocalReactDev =
  typeof window !== "undefined" &&
  window.location.hostname === "localhost" &&
  window.location.port === "3000";

const rawApiBase =
  process.env.REACT_APP_API_URL || (isLocalReactDev ? "http://localhost:8000" : "");

export const API_BASE = rawApiBase.replace(/\/+$/, "");

/** Resolve relative backend asset paths against API_BASE while leaving samples and data/blob URLs untouched. */
export function resolveImgUrl(url) {
  if (!url) return "";
  if (
    url.startsWith("http") ||
    url.startsWith("blob:") ||
    url.startsWith("data:") ||
    url.startsWith("/samples/")
  ) {
    return url;
  }
  const normalizedPath = url.startsWith("/") ? url : `/${url}`;
  return `${API_BASE}${normalizedPath}`;
}

const client = axios.create({ baseURL: API_BASE, timeout: 45000 });

// Attach JWT token to every request if present
client.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

client.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response && error.response.status === 401) {
      useStore.getState().logout();
    }
    return Promise.reject(error);
  }
);

export const login = (username, password) =>
  client.post(
    "/api/auth/login",
    new URLSearchParams({ username, password }),
    { headers: { "Content-Type": "application/x-www-form-urlencoded" } }
  );

export const processImage = (file, onProgress) => {
  const form = new FormData();
  form.append("file", file);
  return client.post("/api/process", form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (e) => {
      if (e.total) onProgress?.(Math.round((e.loaded / e.total) * 100));
    },
  });
};

export const processSample = (sampleFilename) =>
  client.post(`/api/process-sample/${encodeURIComponent(sampleFilename)}`);

export const checkHealth = () => client.get("/health", { timeout: 3000 });

export const getResults = () => client.get("/api/results/");
export const getResult = (resultId) => client.get(`/api/results/${resultId}`);
export const deleteResult = (id) => client.delete(`/api/results/${id}`);

export default client;
