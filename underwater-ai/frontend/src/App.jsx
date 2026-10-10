import { useState } from "react";
import UploadZone from "./components/UploadZone/UploadZone";
import SplitView from "./components/SplitView/SplitView";
import DetectionOverlay from "./components/DetectionOverlay/DetectionOverlay";
import MetricsDashboard from "./components/MetricsDashboard/MetricsDashboard";
import CoralAnalysisReport from "./components/CoralAnalysisReport/CoralAnalysisReport";
import useStore from "./store";
import { login } from "./api/client";

const API = process.env.REACT_APP_API_URL || "http://localhost:8000";

function LoginScreen() {
  const { setAuth } = useStore();
  const [form, setForm] = useState({ username: "", password: "" });
  const [err, setErr] = useState("");

  const handleLogin = async (e) => {
    e.preventDefault();
    try {
      const { data } = await login(form.username, form.password);
      setAuth(data.access_token, form.username);
    } catch {
      setErr("Invalid credentials");
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-900 to-cyan-800 flex items-center justify-center">
      <div className="bg-white rounded-2xl shadow-2xl p-8 w-full max-w-sm">
        <h1 className="text-2xl font-black text-gray-800 mb-1">🌊 Underwater AI</h1>
        <p className="text-gray-400 text-sm mb-6">Sign in to continue</p>
        {err && <p className="text-red-500 text-sm mb-4">{err}</p>}
        <input className="w-full border rounded-lg px-3 py-2 mb-3 text-sm"
          placeholder="Username"
          value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} />
        <input type="password" className="w-full border rounded-lg px-3 py-2 mb-4 text-sm"
          placeholder="Password"
          value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} />
        <button onClick={handleLogin}
          className="w-full bg-blue-600 text-white py-2 rounded-lg font-semibold hover:bg-blue-700">
          Sign In
        </button>
        <p className="text-xs text-center text-gray-400 mt-3">
          Default dev credentials: admin / admin123
        </p>
      </div>
    </div>
  );
}

function Dashboard() {
  const { logout, user } = useStore();
  const [result, setResult] = useState(null);
  const [view, setView] = useState("split"); // "split" | "detection"

  return (
    <div className="min-h-screen bg-gray-50">
      <nav className="bg-white shadow-sm border-b px-6 py-3 flex justify-between items-center">
        <div>
          <span className="font-black text-xl text-blue-700">🌊 Underwater AI</span>
          <span className="text-gray-400 text-xs ml-2">Restoration & Detection System</span>
        </div>
        <div className="flex items-center gap-4">
          <span className="text-sm text-gray-600">👤 {user}</span>
          <button onClick={logout} className="text-sm text-red-500 hover:underline">Logout</button>
        </div>
      </nav>

      <main className="max-w-6xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left column */}
        <div className="lg:col-span-2 space-y-6">
          <div className="bg-white rounded-2xl shadow p-5 border border-gray-100">
            <h2 className="font-bold text-gray-800 mb-3">Upload Underwater Image</h2>
            <UploadZone onResult={setResult} />
          </div>

          {result && (
            <div className="bg-white rounded-2xl shadow p-5 border border-gray-100">
              <div className="flex gap-2 mb-4">
                {["split", "detection"].map(v => (
                  <button key={v} onClick={() => setView(v)}
                    className={`px-4 py-1.5 rounded-full text-sm font-medium transition
                      ${view === v ? "bg-blue-600 text-white" : "bg-gray-100 text-gray-600 hover:bg-gray-200"}`}>
                    {v === "split" ? "🔍 Before / After" : "🎯 Detection"}
                  </button>
                ))}
              </div>

              {view === "split" ? (
                <SplitView
                  originalUrl={`${API}${result.original_url || result.restored_url}`}
                  restoredUrl={`${API}${result.restored_url}`}
                  annotatedUrl={`${API}${result.annotated_url}`}
                />
              ) : (
                <DetectionOverlay
                  imageUrl={`${API}${result.annotated_url}`}
                  detections={result.detections}
                />
              )}

              {/* Detection table */}
              {result.detections?.length > 0 && (
                <div className="mt-4">
                  <h4 className="text-sm font-semibold text-gray-700 mb-2">
                    Detected Objects ({result.detections.length})
                  </h4>
                  <div className="overflow-auto max-h-40 text-xs border rounded-lg">
                    <table className="w-full">
                      <thead className="bg-gray-50 sticky top-0">
                        <tr>
                          {["Class", "Confidence"].map(h => (
                            <th key={h} className="px-3 py-2 text-left text-gray-600">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.detections.map((d, i) => (
                          <tr key={i} className="border-t">
                            <td className="px-3 py-1.5 capitalize">{d.class}</td>
                            <td className="px-3 py-1.5">{(d.confidence * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right column */}
        <div className="space-y-4">
          {result ? (
            <MetricsDashboard metrics={result.metrics} health={result.health} />
          ) : (
            <div className="bg-white rounded-2xl shadow p-5 border border-gray-100 text-center text-gray-400">
              <p className="text-3xl mb-2">📈</p>
              <p className="text-sm">Metrics will appear after processing</p>
            </div>
          )}
        </div>

        {/* Detailed Coral Health Diagnostic & Action Plan */}
        {result?.health && (
          <div className="lg:col-span-3">
            <CoralAnalysisReport health={result.health} />
          </div>
        )}
      </main>
    </div>
  );
}

export default function App() {
  const { token } = useStore();
  return token ? <Dashboard /> : <LoginScreen />;
}