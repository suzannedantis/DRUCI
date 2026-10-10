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
          <div className="flex items-center gap-3 mb-2">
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

        {/* Big Health Score Badge */}
        <div className="flex items-center gap-4 bg-white/90 backdrop-blur-sm px-5 py-3 rounded-2xl border border-slate-200 shadow-sm self-start md:self-auto">
          <div className="text-right">
            <p className="text-xs uppercase font-extrabold text-slate-400 tracking-wider">Reef Health Index</p>
            <p className="text-xs font-semibold text-slate-500">Scale: 0 (Dead) — 100 (Thriving)</p>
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
        {/* 4 Quantitative Biomarker Cards */}
        <div>
          <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-400 mb-3">
            Benthic Composition & Biomarkers
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Healthy Card */}
            <div className="bg-emerald-50/70 border border-emerald-200 rounded-xl p-4">
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold uppercase text-emerald-800">Healthy Coral</span>
                <span className="text-lg">🌿</span>
              </div>
              <p className="text-2xl font-black text-emerald-700">
                {(healthy_ratio * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-emerald-600 font-medium mt-1">
                {species_count.healthy_coral} colonies detected
              </p>
              <div className="w-full bg-emerald-200 rounded-full h-1.5 mt-2">
                <div
                  className="bg-emerald-600 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, healthy_ratio * 100)}%` }}
                />
              </div>
            </div>

            {/* Bleached Card */}
            <div className="bg-amber-50/70 border border-amber-200 rounded-xl p-4">
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold uppercase text-amber-800">Bleached Coral</span>
                <span className="text-lg">⚠️</span>
              </div>
              <p className="text-2xl font-black text-amber-700">
                {(bleached_ratio * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-amber-600 font-medium mt-1">
                {species_count.bleached_coral} thermal lesions
              </p>
              <div className="w-full bg-amber-200 rounded-full h-1.5 mt-2">
                <div
                  className="bg-amber-500 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, bleached_ratio * 100)}%` }}
                />
              </div>
            </div>

            {/* Dead Card */}
            <div className="bg-rose-50/70 border border-rose-200 rounded-xl p-4">
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold uppercase text-rose-800">Dead / Rubble</span>
                <span className="text-lg">🪨</span>
              </div>
              <p className="text-2xl font-black text-rose-700">
                {(dead_ratio * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-rose-600 font-medium mt-1">
                {species_count.dead_coral} skeleton patches
              </p>
              <div className="w-full bg-rose-200 rounded-full h-1.5 mt-2">
                <div
                  className="bg-rose-600 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, dead_ratio * 100)}%` }}
                />
              </div>
            </div>

            {/* Benthic Mortality Index */}
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-4">
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold uppercase text-slate-700">Mortality Index</span>
                <span className="text-lg">📉</span>
              </div>
              <p className="text-2xl font-black text-slate-800">
                {(benthic_mortality_index * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-slate-500 font-medium mt-1">
                Ratio: Dead / (Dead + Healthy)
              </p>
              <div className="w-full bg-slate-200 rounded-full h-1.5 mt-2">
                <div
                  className="bg-slate-700 h-1.5 rounded-full"
                  style={{ width: `${Math.min(100, benthic_mortality_index * 100)}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Primary Diagnosis Callout */}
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

        {/* Actionable Conservation Steps Tabs */}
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
