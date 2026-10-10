const METRIC_INFO = {
  PSNR: { unit: "dB", target: 22, max: 40, desc: "Peak Signal-to-Noise Ratio · higher = better clarity" },
  SSIM: { unit: "",   target: 0.78, max: 1, desc: "Structural Similarity · range 0–1" },
  UIQM: { unit: "",   target: 2.5, max: 5, desc: "Underwater Image Quality Measure · no reference needed" },
};

function MetricBar({ name, value, info }) {
  const pct = Math.min(100, (value / info.max) * 100);
  const passed = value >= info.target;
  return (
    <div className="mb-4">
      <div className="flex justify-between text-sm mb-1">
        <span className="font-semibold text-gray-700">{name}{info.unit && ` (${info.unit})`}</span>
        <span className={`font-bold ${passed ? "text-green-600" : "text-orange-500"}`}>
          {value?.toFixed(3)} {passed ? "✓" : `(target: ${info.target})`}
        </span>
      </div>
      <div className="w-full bg-gray-100 rounded-full h-3">
        <div className={`h-3 rounded-full transition-all duration-500 ${passed ? "bg-green-500" : "bg-orange-400"}`}
          style={{ width: `${pct}%` }} />
      </div>
      <p className="text-xs text-gray-400 mt-0.5">{info.desc}</p>
    </div>
  );
}

export default function MetricsDashboard({ metrics, health }) {
  if (!metrics) return null;
  return (
    <div className="bg-white rounded-2xl shadow p-5 border border-gray-100">
      <h3 className="font-bold text-gray-800 mb-4">📊 Image Quality Metrics</h3>
      {Object.entries(METRIC_INFO).map(([name, info]) => (
        <MetricBar key={name} name={name} value={metrics[name]} info={info} />
      ))}

      {health && (
        <div className="mt-5 p-4 rounded-xl border"
          style={{ borderColor: health.color === "green" ? "#22c55e" : health.color === "yellow" ? "#eab308" : health.color === "orange" ? "#f97316" : "#ef4444" }}>
          <div className="flex items-center justify-between mb-2">
            <span className="font-bold text-gray-700">🪸 Reef Health Score</span>
            <span className="text-2xl font-black" style={{ color: health.color }}>
              {health.health_score}/100
            </span>
          </div>
          <p className="text-sm font-semibold text-gray-600 mb-1">{health.category}</p>
          <p className="text-sm text-gray-500 mb-2">{health.recommendation}</p>
          {health.risk_flags?.map((flag, i) => (
            <p key={i} className="text-xs text-orange-600">{flag}</p>
          ))}
        </div>
      )}
    </div>
  );
}