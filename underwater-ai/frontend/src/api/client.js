import axios from "axios";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

const client = axios.create({ baseURL: API_BASE });

// Attach JWT token to every request
client.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

// Auth
export const login = (username, password) =>
  client.post("/api/auth/login",
    new URLSearchParams({ username, password }),
    { headers: { "Content-Type": "application/x-www-form-urlencoded" } }
  );

export const register = (data) => client.post("/api/auth/register", data);

// Inference
export const processImage = (file, onProgress) => {
  const form = new FormData();
  form.append("file", file);
  return client.post("/api/process", form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (e) => onProgress?.(Math.round((e.loaded / e.total) * 100)),
  });
};

// Results history
export const getResults = () => client.get("/api/results/");
export const getResult = (resultId) =>
  client.get(`/api/results/${resultId}`);
export const deleteResult = (id) => client.delete(`/api/results/${id}`);

export default client;