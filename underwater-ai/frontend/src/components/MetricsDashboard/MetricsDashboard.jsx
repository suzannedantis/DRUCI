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
      <div className="w-full bg-gray-100 rounded-full h-2.5">
        <div className={`h-2.5 rounded-full transition-all duration-500 ${passed ? "bg-green-500" : "bg-orange-400"}`}
          style={{ width: `${pct}%` }} />
      </div>
      <p className="text-2xs text-gray-400 mt-0.5">{info.desc}</p>
    </div>
  );
}

export default function MetricsDashboard({ metrics, health }) {
  if (!metrics) return null;

  // Extract metrics with backward-compatible fallbacks
  const hCover = health?.cover_percentages?.healthy_coral_pct ?? (health?.healthy_ratio ? +(health.healthy_ratio * 100).toFixed(1) : 0);
  const bCover = health?.cover_percentages?.bleached_coral_pct ?? (health?.bleached_ratio ? +(health.bleached_ratio * 100).toFixed(1) : 0);
  const dCover = health?.cover_percentages?.dead_coral_pct ?? (health?.dead_ratio ? +(health.dead_ratio * 100).toFixed(1) : 0);
  const totCover = health?.cover_percentages?.total_coral_cover_pct ?? +(hCover + bCover + dCover).toFixed(1);

  const hCount = health?.species_count?.healthy_coral ?? 0;
  const bCount = health?.species_count?.bleached_coral ?? 0;
  const dCount = health?.species_count?.dead_coral ?? 0;
  const totCount = hCount + bCount + dCount;

  // 1. Bleaching Prevalence B / (H + B + D)
  const bleachPrev = health?.bleaching_prevalence_pct ?? (
    totCount > 0 ? +((bCount / totCount) * 100).toFixed(1) : 0
  );

  // 2. Dead-to-Live Ratio D / (D + H)
  const deadToLive = health?.dead_to_live_ratio_pct ?? (
    (dCount + hCount) > 0 ? +((dCount / (dCount + hCount)) * 100).toFixed(1) : 0
  );

  // 3. Stress Fraction (B + D) / (H + B + D)
  const stressFrac = health?.stress_fraction_pct ?? (
    totCount > 0 ? +(((bCount + dCount) / totCount) * 100).toFixed(1) : 0
  );

  return (
    <div className="bg-white rounded-2xl shadow p-5 border border-gray-100 space-y-5">
      {/* Optical Restoration Quality Metrics */}
      <div>
        <h3 className="font-bold text-gray-800 mb-3 text-sm flex items-center justify-between">
          <span>📊 Image Quality Metrics</span>
          <span className="text-2xs font-normal text-gray-400">LCS-Net Restored</span>
        </h3>
        {Object.entries(METRIC_INFO).map(([name, info]) => (
          <MetricBar key={name} name={name} value={metrics[name]} info={info} />
        ))}
      </div>

      {health && (
        <div className="pt-3 border-t border-gray-100 space-y-4">
          {/* Continuous Reef Health Score Badge */}
          <div className="p-4 rounded-xl border"
            style={{ borderColor: health.color === "green" ? "#22c55e" : health.color === "yellow" ? "#eab308" : health.color === "orange" ? "#f97316" : "#ef4444" }}>
            <div className="flex items-center justify-between mb-1.5">
              <div>
                <span className="font-bold text-gray-800 text-sm">🪸 Reef Health Index</span>
                <p className="text-2xs text-gray-400">Area-weighted condition</p>
              </div>
              <span className="text-3xl font-black" style={{ color: health.color }}>
                {health.health_score}<span className="text-xs font-bold text-gray-400">/100</span>
              </span>
            </div>
            <p className="text-xs font-bold text-gray-700 mb-0.5">{health.category}</p>
            <p className="text-xs text-gray-500 leading-snug mb-2">{health.recommendation}</p>
            {health.risk_flags?.slice(0, 2).map((flag, i) => (
              <p key={i} className="text-2xs text-orange-600 font-medium">{flag}</p>
            ))}
          </div>

          {/* Area-Weighted Cover vs Detection Counts */}
          <div>
            <div className="flex justify-between items-center mb-2">
              <span className="text-xs font-bold text-gray-700">Area-Weighted Cover %</span>
              <span className="text-2xs font-semibold text-gray-400">Total Cover: {totCover}%</span>
            </div>
            <div className="space-y-2 text-xs">
              {/* Healthy */}
              <div className="bg-emerald-50/70 p-2.5 rounded-lg border border-emerald-100">
                <div className="flex justify-between items-center font-medium text-emerald-900 mb-1">
                  <span>🌿 Healthy Coral</span>
                  <span className="font-bold">{hCover}% cover</span>
                </div>
                <div className="w-full bg-emerald-200 rounded-full h-1.5">
                  <div className="bg-emerald-600 h-1.5 rounded-full" style={{ width: `${Math.min(100, hCover)}%` }} />
                </div>
                <span className="text-2xs text-emerald-700 block mt-1">
                  Supporting: {hCount} {hCount === 1 ? "colony" : "colonies"} detected
                </span>
              </div>

              {/* Bleached */}
              <div className="bg-amber-50/70 p-2.5 rounded-lg border border-amber-100">
                <div className="flex justify-between items-center font-medium text-amber-900 mb-1">
                  <span>⚠️ Bleached Coral</span>
                  <span className="font-bold">{bCover}% cover</span>
                </div>
                <div className="w-full bg-amber-200 rounded-full h-1.5">
                  <div className="bg-amber-500 h-1.5 rounded-full" style={{ width: `${Math.min(100, bCover)}%` }} />
                </div>
                <span className="text-2xs text-amber-700 block mt-1">
                  Supporting: {bCount} {bCount === 1 ? "lesion" : "lesions"} detected
                </span>
              </div>

              {/* Dead */}
              <div className="bg-rose-50/70 p-2.5 rounded-lg border border-rose-100">
                <div className="flex justify-between items-center font-medium text-rose-900 mb-1">
                  <span>🪨 Dead / Rubble</span>
                  <span className="font-bold">{dCover}% cover</span>
                </div>
                <div className="w-full bg-rose-200 rounded-full h-1.5">
                  <div className="bg-rose-600 h-1.5 rounded-full" style={{ width: `${Math.min(100, dCover)}%` }} />
                </div>
                <span className="text-2xs text-rose-700 block mt-1">
                  Supporting: {dCount} {dCount === 1 ? "patch" : "patches"} detected
                </span>
              </div>
            </div>
          </div>

          {/* Core Pathology Ratios Chips */}
          <div className="space-y-2 pt-2 border-t border-gray-100">
            <span className="text-xs font-bold text-gray-700 block">Core Pathology Ratios</span>
            
            {/* Stress Fraction */}
            <div className="flex items-center justify-between p-2 rounded-lg bg-orange-50/80 border border-orange-100">
              <div>
                <span className="text-xs font-bold text-orange-900 block">Stress Fraction</span>
                <span className="text-2xs text-orange-700 font-mono">(B + D) / (H + B + D)</span>
              </div>
              <span className="text-base font-black text-orange-700">{stressFrac}%</span>
            </div>

            {/* Bleaching Prevalence */}
            <div className="flex items-center justify-between p-2 rounded-lg bg-amber-50/80 border border-amber-100">
              <div>
                <span className="text-xs font-bold text-amber-900 block">Bleaching Prevalence</span>
                <span className="text-2xs text-amber-700 font-mono">B / (H + B + D)</span>
              </div>
              <span className="text-base font-black text-amber-700">{bleachPrev}%</span>
            </div>

            {/* Dead-to-Live Ratio */}
            <div className="flex items-center justify-between p-2 rounded-lg bg-rose-50/80 border border-rose-100">
              <div>
                <span className="text-xs font-bold text-rose-900 block">Dead-to-Live Ratio</span>
                <span className="text-2xs text-rose-700 font-mono">D / (D + H)</span>
                <span className="text-3xs text-rose-500 block leading-tight mt-0.5">
                  *Cannot distinguish recent vs old mortality
                </span>
              </div>
              <span className="text-base font-black text-rose-700">{deadToLive}%</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
