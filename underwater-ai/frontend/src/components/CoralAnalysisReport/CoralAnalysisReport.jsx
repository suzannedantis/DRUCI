// frontend/src/components/CoralAnalysisReport/CoralAnalysisReport.jsx
import { useState } from "react";

export default function CoralAnalysisReport({ health }) {
  const [activeTab, setActiveTab] = useState("immediate");

  if (!health) return null;

  const {
    health_score = 0,
    category = "Unknown",
    color = "blue",
    priority_level = "Monitoring",
    cover_percentages = {},
    relative_cover = {},
    species_count = { healthy_coral: 0, bleached_coral: 0, dead_coral: 0 },
    healthy_ratio = 0,
    bleached_ratio = 0,
    dead_ratio = 0,
    benthic_mortality_index = 0,
    bleaching_prevalence_index = 0,
    risk_flags = [],
    primary_diagnosis = "",
    action_plan = { immediate_actions: [], medium_term_interventions: [], long_term_resilience: [] }
  } = health;

  // Extract metrics with backward-compatibility fallbacks
  const healthyCover = cover_percentages?.healthy_coral_pct ?? +(healthy_ratio * 100).toFixed(1);
  const bleachedCover = cover_percentages?.bleached_coral_pct ?? +(bleached_ratio * 100).toFixed(1);
  const deadCover = cover_percentages?.dead_coral_pct ?? +(dead_ratio * 100).toFixed(1);
  const totalCover = cover_percentages?.total_coral_cover_pct ?? +(healthyCover + bleachedCover + deadCover).toFixed(1);
  const substrateCover = cover_percentages?.substrate_cover_pct ?? Math.max(0, +(100 - totalCover).toFixed(1));

  const hCount = species_count?.healthy_coral ?? 0;
  const bCount = species_count?.bleached_coral ?? 0;
  const dCount = species_count?.dead_coral ?? 0;
  const totalCorals = hCount + bCount + dCount;

  // 1. Bleaching prevalence: B / (H + B + D)
  const bleachPrev = health.bleaching_prevalence_pct ?? (
    totalCorals > 0 ? +((bCount / totalCorals) * 100).toFixed(1) : 0
  );

  // 2. Dead-to-live ratio: D / (D + H) (formerly BMI)
  const deadToLive = health.dead_to_live_ratio_pct ?? (
    (dCount + hCount) > 0 ? +((dCount / (dCount + hCount)) * 100).toFixed(1) : 0
  );

  // 3. Stress fraction: (B + D) / (H + B + D)
  const stressFrac = health.stress_fraction_pct ?? (
    totalCorals > 0 ? +(((bCount + dCount) / totalCorals) * 100).toFixed(1) : 0
  );
  const stressArea = health.stress_fraction_area_pct ?? (
    totalCover > 0 ? +(((bleachedCover + deadCover) / totalCover) * 100).toFixed(1) : 0
  );

  const colorStyles = {
    green: {
      border: "border-emerald-500",
      bg: "bg-emerald-50",
      text: "text-emerald-700",
      badge: "bg-emerald-100 text-emerald-800 border-emerald-300",
      scoreText: "text-emerald-600",
      tabActive: "bg-emerald-600 text-white shadow-md",
    },
    yellow: {
      border: "border-amber-400",
      bg: "bg-amber-50",
      text: "text-amber-800",
      badge: "bg-amber-100 text-amber-900 border-amber-300",
      scoreText: "text-amber-600",
      tabActive: "bg-amber-500 text-white shadow-md",
    },
    orange: {
      border: "border-orange-500",
      bg: "bg-orange-50",
      text: "text-orange-800",
      badge: "bg-orange-100 text-orange-900 border-orange-300",
      scoreText: "text-orange-600",
      tabActive: "bg-orange-600 text-white shadow-md",
    },
    red: {
      border: "border-rose-500",
      bg: "bg-rose-50",
      text: "text-rose-800",
      badge: "bg-rose-100 text-rose-900 border-rose-300",
      scoreText: "text-rose-600",
      tabActive: "bg-rose-600 text-white shadow-md",
    },
    gray: {
      border: "border-slate-300",
      bg: "bg-slate-50",
      text: "text-slate-700",
      badge: "bg-slate-100 text-slate-800 border-slate-300",
      scoreText: "text-slate-600",
      tabActive: "bg-slate-600 text-white shadow-md",
    }
  }[color] || {
    border: "border-blue-500",
    bg: "bg-blue-50",
    text: "text-blue-800",
    badge: "bg-blue-100 text-blue-800 border-blue-300",
    scoreText: "text-blue-600",
    tabActive: "bg-blue-600 text-white shadow-md",
  };

  return (
    <div className="bg-white rounded-2xl shadow-xl border border-slate-200 overflow-hidden transition-all duration-300">
      {/* Top Banner Header */}
      <div className={`p-6 border-b ${colorStyles.bg} flex flex-col md:flex-row md:items-center justify-between gap-4`}>
        <div>
          <div className="flex items-center gap-3 mb-2 flex-wrap">
            <span className="text-2xl">🪸</span>
            <h2 className="text-xl font-black text-slate-900 tracking-tight">
              Benthic Pathology & Ecological Diagnostic Report
            </h2>
            <span className={`text-xs font-bold uppercase tracking-wider px-3 py-1 rounded-full border ${colorStyles.badge}`}>
              {priority_level}
            </span>
          </div>
          <p className="text-sm font-semibold text-slate-700">
            Diagnosis: <span className="font-extrabold">{category}</span>
          </p>
        </div>

        {/* Continuous Area-Weighted Health Score Badge */}
        <div className="flex items-center gap-4 bg-white/95 backdrop-blur-sm px-5 py-3 rounded-2xl border border-slate-200 shadow-sm self-start md:self-auto">
          <div className="text-right">
            <p className="text-xs uppercase font-extrabold text-slate-400 tracking-wider">Reef Health Index</p>
            <p className="text-xs font-semibold text-slate-500">Area-weighted condition (0–100)</p>
          </div>
          <div className="flex items-baseline gap-1">
            <span className={`text-4xl font-black ${colorStyles.scoreText}`}>
              {health_score}
            </span>
            <span className="text-sm font-bold text-slate-400">/100</span>
          </div>
        </div>
      </div>

      <div className="p-6 space-y-6">
        {/* Section 1: Area-Weighted Cover % per Class (with detection counts as supporting info) */}
        <div>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between mb-3 gap-1">
            <div>
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-500">
                Area-Weighted Benthic Cover (Box Area ÷ Image Area, Overlap-Corrected)
              </h3>
              <p className="text-xs text-slate-400">
                Accounts for colony size discrepancies (median bleached patch &lt;5% vs ~47% for healthy). Detection counts provided as supporting context.
              </p>
            </div>
            <span className="text-xs font-bold bg-slate-100 text-slate-700 px-2.5 py-1 rounded-md self-start sm:self-auto">
              Total Coral Cover: {totalCover}%
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Healthy Card */}
            <div className="bg-emerald-50/70 border border-emerald-200 rounded-xl p-4 flex flex-col justify-between">
              <div>
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-bold uppercase text-emerald-800">Healthy Coral Cover</span>
                  <span className="text-lg">🌿</span>
                </div>
                <div className="flex items-baseline gap-1.5">
                  <p className="text-3xl font-black text-emerald-700">{healthyCover}%</p>
                  <span className="text-xs font-medium text-emerald-600">of image</span>
                </div>
                <p className="text-xs text-emerald-700 font-semibold mt-1">
                  Supporting: <span className="underline">{hCount}</span> {hCount === 1 ? "colony" : "colonies"} detected
                </p>
                {relative_cover?.healthy_pct !== undefined && (
                  <p className="text-xs text-emerald-600/80 mt-0.5">
                    {relative_cover.healthy_pct}% of living coral
                  </p>
                )}
              </div>
              <div className="w-full bg-emerald-200 rounded-full h-2 mt-3">
                <div
                  className="bg-emerald-600 h-2 rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(100, healthyCover)}%` }}
                />
              </div>
            </div>

            {/* Bleached Card */}
            <div className="bg-amber-50/70 border border-amber-200 rounded-xl p-4 flex flex-col justify-between">
              <div>
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-bold uppercase text-amber-800">Bleached Coral Cover</span>
                  <span className="text-lg">⚠️</span>
                </div>
                <div className="flex items-baseline gap-1.5">
                  <p className="text-3xl font-black text-amber-700">{bleachedCover}%</p>
                  <span className="text-xs font-medium text-amber-600">of image</span>
                </div>
                <p className="text-xs text-amber-700 font-semibold mt-1">
                  Supporting: <span className="underline">{bCount}</span> {bCount === 1 ? "lesion" : "lesions"} detected
                </p>
                {relative_cover?.bleached_pct !== undefined && (
                  <p className="text-xs text-amber-600/80 mt-0.5">
                    {relative_cover.bleached_pct}% of living coral
                  </p>
                )}
              </div>
              <div className="w-full bg-amber-200 rounded-full h-2 mt-3">
                <div
                  className="bg-amber-500 h-2 rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(100, bleachedCover)}%` }}
                />
              </div>
            </div>

            {/* Dead Card */}
            <div className="bg-rose-50/70 border border-rose-200 rounded-xl p-4 flex flex-col justify-between">
              <div>
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-bold uppercase text-rose-800">Dead / Rubble Cover</span>
                  <span className="text-lg">🪨</span>
                </div>
                <div className="flex items-baseline gap-1.5">
                  <p className="text-3xl font-black text-rose-700">{deadCover}%</p>
                  <span className="text-xs font-medium text-rose-600">of image</span>
                </div>
                <p className="text-xs text-rose-700 font-semibold mt-1">
                  Supporting: <span className="underline">{dCount}</span> {dCount === 1 ? "patch" : "patches"} detected
                </p>
                {relative_cover?.dead_pct !== undefined && (
                  <p className="text-xs text-rose-600/80 mt-0.5">
                    {relative_cover.dead_pct}% of coral community
                  </p>
                )}
              </div>
              <div className="w-full bg-rose-200 rounded-full h-2 mt-3">
                <div
                  className="bg-rose-600 h-2 rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(100, deadCover)}%` }}
                />
              </div>
            </div>

            {/* Substrate / Non-Coral Card */}
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 flex flex-col justify-between">
              <div>
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-bold uppercase text-slate-700">Open Substrate / Water</span>
                  <span className="text-lg">🌊</span>
                </div>
                <div className="flex items-baseline gap-1.5">
                  <p className="text-3xl font-black text-slate-800">{substrateCover}%</p>
                  <span className="text-xs font-medium text-slate-500">of image</span>
                </div>
                <p className="text-xs text-slate-600 font-semibold mt-1">
                  Sand, rubble & open benthic area
                </p>
                <p className="text-xs text-slate-400 mt-0.5">
                  Rugosity buffer & non-coral matrix
                </p>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-2 mt-3">
                <div
                  className="bg-slate-500 h-2 rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(100, substrateCover)}%` }}
                />
              </div>
            </div>
          </div>

          {/* Continuous Benthic Floor Breakdown Segmented Bar */}
          <div className="mt-4 bg-slate-50 p-3.5 rounded-xl border border-slate-200">
            <div className="flex justify-between text-xs font-bold text-slate-600 mb-2">
              <span>Benthic Floor Area Allocation (100% of FOV)</span>
              <span>Total Coral Biostructure: {totalCover}%</span>
            </div>
            <div className="w-full h-3 rounded-full flex overflow-hidden bg-slate-200">
              {healthyCover > 0 && (
                <div
                  style={{ width: `${healthyCover}%` }}
                  className="bg-emerald-500 h-full"
                  title={`Healthy Coral: ${healthyCover}%`}
                />
              )}
              {bleachedCover > 0 && (
                <div
                  style={{ width: `${bleachedCover}%` }}
                  className="bg-amber-400 h-full"
                  title={`Bleached Coral: ${bleachedCover}%`}
                />
              )}
              {deadCover > 0 && (
                <div
                  style={{ width: `${deadCover}%` }}
                  className="bg-rose-500 h-full"
                  title={`Dead / Rubble: ${deadCover}%`}
                />
              )}
              {substrateCover > 0 && (
                <div
                  style={{ width: `${substrateCover}%` }}
                  className="bg-slate-300 h-full"
                  title={`Open Substrate: ${substrateCover}%`}
                />
              )}
            </div>
            <div className="flex flex-wrap items-center gap-4 mt-2 text-xs text-slate-600 font-medium">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block" />
                Healthy ({healthyCover}%)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-amber-400 inline-block" />
                Bleached ({bleachedCover}%)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500 inline-block" />
                Dead Rubble ({deadCover}%)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-slate-300 inline-block" />
                Substrate / Water ({substrateCover}%)
              </span>
            </div>
          </div>
        </div>

        {/* Section 2: Core Ecological Indices (Bleaching Prevalence, Dead-to-Live Ratio, Stress Fraction) */}
        <div>
          <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 mb-3">
            Core Ecological Pathology Indices
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {/* Stress Fraction: (B+D)/(H+B+D) */}
            <div className="bg-gradient-to-br from-amber-50 to-orange-50 border border-orange-200 rounded-xl p-4 flex flex-col justify-between shadow-2xs">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-orange-900">
                    Stress Fraction
                  </span>
                  <span className="text-xs font-black bg-orange-200 text-orange-900 px-2 py-0.5 rounded">
                    (B + D) / (H + B + D)
                  </span>
                </div>
                <div className="flex items-baseline gap-2 mt-1">
                  <p className="text-3xl font-black text-orange-700">{stressFrac}%</p>
                  <span className="text-xs font-semibold text-orange-600">of colonies</span>
                </div>
                <p className="text-xs text-orange-800 font-medium mt-1">
                  Total non-healthy proportion: {bCount + dCount} of {totalCorals} colonies exhibiting stress or mortality.
                </p>
                <div className="mt-2 text-2xs text-orange-700/90 bg-white/70 rounded-md p-1.5 border border-orange-100">
                  Area-weighted stress: <strong>{stressArea}%</strong> of coral cover
                </div>
              </div>
              <div className="w-full bg-orange-200 rounded-full h-1.5 mt-3">
                <div
                  className="bg-orange-600 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, stressFrac)}%` }}
                />
              </div>
            </div>

            {/* Bleaching Prevalence: B/(H+B+D) */}
            <div className="bg-gradient-to-br from-amber-50 to-yellow-50 border border-amber-200 rounded-xl p-4 flex flex-col justify-between shadow-2xs">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-amber-900">
                    Bleaching Prevalence
                  </span>
                  <span className="text-xs font-black bg-amber-200 text-amber-900 px-2 py-0.5 rounded">
                    B / (H + B + D)
                  </span>
                </div>
                <div className="flex items-baseline gap-2 mt-1">
                  <p className="text-3xl font-black text-amber-700">{bleachPrev}%</p>
                  <span className="text-xs font-semibold text-amber-600">of colonies</span>
                </div>
                <p className="text-xs text-amber-800 font-medium mt-1">
                  Standard ecological % of colonies bleached (incorporates dead coral into denominator).
                </p>
                <div className="mt-2 text-2xs text-amber-700/90 bg-white/70 rounded-md p-1.5 border border-amber-100">
                  {bCount} bleached / {totalCorals} total colonies detected
                </div>
              </div>
              <div className="w-full bg-amber-200 rounded-full h-1.5 mt-3">
                <div
                  className="bg-amber-500 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, bleachPrev)}%` }}
                />
              </div>
            </div>

            {/* Dead-to-Live Ratio: D/(D+H) */}
            <div className="bg-gradient-to-br from-rose-50 to-slate-50 border border-rose-200 rounded-xl p-4 flex flex-col justify-between shadow-2xs">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-rose-900">
                    Dead-to-Live Ratio
                  </span>
                  <span className="text-xs font-black bg-rose-200 text-rose-900 px-2 py-0.5 rounded">
                    D / (D + H)
                  </span>
                </div>
                <div className="flex items-baseline gap-2 mt-1">
                  <p className="text-3xl font-black text-rose-700">{deadToLive}%</p>
                  <span className="text-xs font-semibold text-rose-600">proportion</span>
                </div>
                <p className="text-xs text-rose-800 font-medium mt-1">
                  {dCount} dead patches vs {hCount} live colonies.
                </p>
                <div className="mt-2 text-2xs text-rose-700/90 bg-white/70 rounded-md p-1.5 border border-rose-100">
                  ⚠️ Note: Not true mortality rate (model cannot distinguish recent vs old mortality).
                </div>
              </div>
              <div className="w-full bg-rose-200 rounded-full h-1.5 mt-3">
                <div
                  className="bg-rose-600 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, deadToLive)}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Section 3: Primary Diagnosis Callout */}
        <div className="bg-slate-50 border border-slate-200 rounded-xl p-5">
          <h4 className="text-sm font-bold text-slate-800 mb-1.5 flex items-center gap-2">
            <span>🔬</span> Scientific Assessment & Clinical Diagnosis
          </h4>
          <p className="text-sm text-slate-600 leading-relaxed">
            {primary_diagnosis}
          </p>

          {/* Risk Flags List */}
          {risk_flags.length > 0 && (
            <div className="mt-3.5 pt-3 border-t border-slate-200 flex flex-wrap gap-2">
              {risk_flags.map((flag, idx) => (
                <span
                  key={idx}
                  className="text-xs font-semibold px-3 py-1 bg-white border border-slate-200 rounded-lg text-slate-700 shadow-2xs"
                >
                  {flag}
                </span>
              ))}
            </div>
          )}
        </div>

        {/* Section 4: Actionable Conservation Steps Tabs */}
        <div>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
                <span>📋</span> Recommended Conservation & Intervention Protocol
              </h3>
              <p className="text-xs text-slate-500">
                Targeted ecological steps tailored to current coral health status
              </p>
            </div>

            {/* Timeframe Tabs */}
            <div className="inline-flex p-1 bg-slate-100 rounded-xl border border-slate-200">
              <button
                type="button"
                onClick={() => setActiveTab("immediate")}
                className={`text-xs font-bold px-3.5 py-1.5 rounded-lg transition-all ${
                  activeTab === "immediate"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                ⚡ Immediate (0–48h)
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("medium")}
                className={`text-xs font-bold px-3.5 py-1.5 rounded-lg transition-all ${
                  activeTab === "medium"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                🔬 Medium-Term (1–4w)
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("long")}
                className={`text-xs font-bold px-3.5 py-1.5 rounded-lg transition-all ${
                  activeTab === "long"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                🌱 Resilience (3–12m)
              </button>
            </div>
          </div>

          {/* Tab Contents */}
          <div className="bg-slate-50/70 border border-slate-200 rounded-2xl p-5">
            {activeTab === "immediate" && (
              <div className="space-y-3">
                <div className="flex items-center gap-2 text-xs font-extrabold uppercase tracking-wider text-rose-600 mb-1">
                  <span>🚨</span> Phase 1: Rapid Emergency & Field Actions (Next 48 Hours)
                </div>
                {action_plan.immediate_actions?.map((step, i) => (
                  <div key={i} className="flex items-start gap-3 bg-white p-3.5 rounded-xl border border-slate-200/80 shadow-2xs">
                    <span className="flex-shrink-0 w-6 h-6 rounded-full bg-rose-100 text-rose-700 font-black text-xs flex items-center justify-center">
                      {i + 1}
                    </span>
                    <p className="text-sm font-medium text-slate-700 leading-snug pt-0.5">
                      {step}
                    </p>
                  </div>
                ))}
              </div>
            )}

            {activeTab === "medium" && (
              <div className="space-y-3">
                <div className="flex items-center gap-2 text-xs font-extrabold uppercase tracking-wider text-amber-600 mb-1">
                  <span>🔬</span> Phase 2: Scientific Monitoring & Ecosystem Stabilization (Weeks 1 to 4)
                </div>
                {action_plan.medium_term_interventions?.map((step, i) => (
                  <div key={i} className="flex items-start gap-3 bg-white p-3.5 rounded-xl border border-slate-200/80 shadow-2xs">
                    <span className="flex-shrink-0 w-6 h-6 rounded-full bg-amber-100 text-amber-700 font-black text-xs flex items-center justify-center">
                      {i + 1}
                    </span>
                    <p className="text-sm font-medium text-slate-700 leading-snug pt-0.5">
                      {step}
                    </p>
                  </div>
                ))}
              </div>
            )}

            {activeTab === "long" && (
              <div className="space-y-3">
                <div className="flex items-center gap-2 text-xs font-extrabold uppercase tracking-wider text-emerald-600 mb-1">
                  <span>🌱</span> Phase 3: Long-Term Coral Propagation & Resilience Policy (Months 3 to 12)
                </div>
                {action_plan.long_term_resilience?.map((step, i) => (
                  <div key={i} className="flex items-start gap-3 bg-white p-3.5 rounded-xl border border-slate-200/80 shadow-2xs">
                    <span className="flex-shrink-0 w-6 h-6 rounded-full bg-emerald-100 text-emerald-700 font-black text-xs flex items-center justify-center">
                      {i + 1}
                    </span>
                    <p className="text-sm font-medium text-slate-700 leading-snug pt-0.5">
                      {step}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
