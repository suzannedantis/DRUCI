import { useState, useRef, useMemo } from "react";
import {
  Play,
  Upload,
  Eye,
  Layers,
  Sliders,
  Activity,
  Sparkles,
  RotateCcw,
  ArrowRight,
  ChevronRight,
} from "lucide-react";
import { CLASS_META, computeLiveHealth } from "../../data/diveData";
import { resolveImgUrl } from "../../api/client";

// Clear horizontal dial row: rotary gauge + slider + live kept count
function ThresholdDial({ label, value, color, defaultVal, keptCount, totalCount, onChange }) {
  const pct = Math.min(1, Math.max(0, (value - 0.05) / 0.85));
  const r = 16;
  const circ = 2 * Math.PI * r;
  const dashOffset = circ * (1 - pct * 0.75);

  return (
    <div className="flex items-center gap-3 bg-[#031019]/85 border border-white/10 rounded-xl px-3 py-2">
      {/* Mini rotary dial */}
      <div className="relative w-11 h-11 flex-shrink-0 flex items-center justify-center">
        <svg viewBox="0 0 44 44" className="w-11 h-11 -rotate-[225deg]">
          <circle
            cx="22"
            cy="22"
            r={r}
            fill="none"
            stroke="rgba(148,163,184,0.18)"
            strokeWidth="4"
            strokeDasharray={`${circ * 0.75} ${circ}`}
            strokeLinecap="round"
          />
          <circle
            cx="22"
            cy="22"
            r={r}
            fill="none"
            stroke={color}
            strokeWidth="4"
            strokeDasharray={circ}
            strokeDashoffset={dashOffset}
            strokeLinecap="round"
            style={{ transition: "stroke-dashoffset 80ms ease-out" }}
          />
        </svg>
        <span className="absolute font-mono text-[11px] font-bold text-white">
          {value.toFixed(2)}
        </span>
      </div>

      {/* Label + Range Slider + Live Count */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center justify-between text-[11px] mb-1">
          <span className="font-semibold flex items-center gap-1.5" style={{ color }}>
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }} />
            {label}
          </span>
          <span className="font-mono text-[10px] text-slate-300 tabular-nums">
            {keptCount}/{totalCount} kept
          </span>
        </div>
        <input
          type="range"
          min="0.05"
          max="0.90"
          step="0.01"
          value={value}
          aria-label={`${label} confidence threshold`}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          className="w-full h-1.5 rounded-lg appearance-none cursor-pointer bg-slate-700/80 block"
          style={{ accentColor: color }}
        />
        <div className="flex justify-between font-mono text-[9px] text-slate-500 mt-0.5">
          <span>0.05</span>
          <span>optimal {defaultVal.toFixed(2)}</span>
          <span>0.90</span>
        </div>
      </div>
    </div>
  );
}

// Interactive SVG Bounding Box Overlay with scan-line sweep & label pop
function DetectionCanvasFrame({ imageUrl, detections, imageShape, scanKey, badgeLabel, badgeStyle }) {
  const [H, W] = imageShape || [640, 640];

  return (
    <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#020B12] border border-cyan-500/25 shadow-inner">
      {imageUrl ? (
        <img
          src={resolveImgUrl(imageUrl)}
          alt={badgeLabel}
          className="w-full h-full object-cover select-none"
          draggable={false}
        />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-xs text-slate-500">
          Awaiting frame...
        </div>
      )}

      {/* Animated scan-line sweep */}
      {scanKey > 0 && (
        <div
          key={scanKey}
          className="animate-scan-sweep pointer-events-none absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-cyan-300 to-transparent shadow-[0_0_16px_rgba(56,189,248,0.95)] z-20"
        />
      )}

      {/* Vector Bounding Boxes */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="absolute inset-0 w-full h-full pointer-events-none z-10"
      >
        {detections.map((det, idx) => {
          const [x1, y1, x2, y2] = det.bbox || [0, 0, 0, 0];
          const meta = CLASS_META[det.class] || CLASS_META.healthy_coral;
          const bw = Math.max(2, x2 - x1);
          const bh = Math.max(2, y2 - y1);
          const fontSize = Math.max(13, Math.round(W * 0.023));
          const label = `${meta.short} ${Math.round(det.confidence * 100)}%`;
          const tagW = label.length * fontSize * 0.62 + 10;
          const tagH = fontSize + 8;
          const tagY = Math.max(0, y1 - tagH);

          return (
            <g key={`${det.class}-${idx}-${Math.round(x1)}-${Math.round(y1)}`}>
              <rect
                x={x1}
                y={y1}
                width={bw}
                height={bh}
                fill={meta.bgTint}
                stroke={meta.color}
                strokeWidth={Math.max(2.5, W * 0.0045)}
                rx="3"
              />
              <rect x={x1} y={tagY} width={tagW} height={tagH} fill={meta.color} rx="3" />
              <text
                x={x1 + 5}
                y={tagY + fontSize}
                fill="#04141F"
                fontSize={fontSize}
                fontWeight="700"
                fontFamily="JetBrains Mono, monospace"
              >
                {label}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Top badge */}
      <div
        className={`absolute top-2 left-2 px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold backdrop-blur-md z-20 ${
          badgeStyle || "bg-[#04141F]/85 text-cyan-200 border border-cyan-400/35"
        }`}
      >
        {badgeLabel}
      </div>

      {/* Count badge */}
      <div className="absolute bottom-2 right-2 px-2 py-0.5 rounded-md text-[10px] font-mono bg-[#04141F]/85 text-slate-200 border border-white/15 backdrop-blur-md z-20 tabular-nums">
        {detections.length} box{detections.length === 1 ? "" : "es"}
      </div>
    </div>
  );
}

// Directional connector arrow between cards on desktop
function FlowArrow({ active, pulsing, bypassed }) {
  return (
    <div className="hidden xl:flex flex-col items-center justify-center relative self-center py-4">
      <div
        className={`w-7 h-7 rounded-full border flex items-center justify-center transition-all duration-300 ${
          bypassed
            ? "bg-orange-950/60 border-orange-400/60 text-orange-300"
            : pulsing
            ? "bg-cyan-400 text-[#04141F] border-white scale-115 shadow-[0_0_20px_rgba(56,189,248,0.95)]"
            : active
            ? "bg-[#0E7C86]/40 border-cyan-300/60 text-cyan-200"
            : "bg-[#04141F]/80 border-white/15 text-slate-500"
        }`}
      >
        <ArrowRight className="w-3.5 h-3.5" />
      </div>
    </div>
  );
}

const STEP_PILLS = [
  { idx: 0, num: "01", name: "Capture", sub: "Raw underwater frame", target: "why-raw-fails" },
  { idx: 1, num: "02", name: "LCS-Net", sub: "+5.37 dB PSNR", target: "stage-lcsnet" },
  { idx: 2, num: "03", name: "YOLO11-P2", sub: "46.4% mAP@50", target: "stage-yolo" },
  { idx: 3, num: "04", name: "Calibration", sub: "+19.7% Dead F1", target: "stage-calibration" },
  { idx: 4, num: "05", name: "Reef Report", sub: "Cover & verdict", target: "results" },
];

export default function LivePipelineHero({
  samples,
  activeSampleId,
  pipelineData,
  thresholds,
  setThresholds,
  skipRestoration,
  setSkipRestoration,
  activeStep,
  isRunning,
  backendOnline,
  scanKey,
  onSelectSample,
  onUploadFile,
  onRunPipeline,
  onJumpStage,
}) {
  const fileInputRef = useRef(null);
  const [lcsSubView, setLcsSubView] = useState("restored");

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) onUploadFile(file);
  };

  const restoredHealth = useMemo(
    () =>
      computeLiveHealth(
        pipelineData?.candidates_restored || [],
        thresholds,
        pipelineData?.image_shape
      ),
    [pipelineData, thresholds]
  );

  const rawHealth = useMemo(
    () =>
      computeLiveHealth(
        pipelineData?.candidates_raw || [],
        thresholds,
        pipelineData?.image_shape
      ),
    [pipelineData, thresholds]
  );

  // Total candidate counts per class (before threshold dial filtering)
  const candidateTotals = useMemo(() => {
    const cands = (skipRestoration ? pipelineData?.candidates_raw : pipelineData?.candidates_restored) || [];
    const totals = { healthy_coral: 0, bleached_coral: 0, dead_coral: 0 };
    for (const c of cands) {
      if (totals[c.class] !== undefined) totals[c.class] += 1;
    }
    return totals;
  }, [pipelineData, skipRestoration]);

  const nodeActive = (idx) => activeStep >= idx;
  const nodePulse = (idx) => isRunning && activeStep === idx;

  const lcsPreviewUrl = useMemo(() => {
    if (!pipelineData) return "";
    if (lcsSubView === "physics") return pipelineData.physics_url;
    if (lcsSubView === "learned") return pipelineData.learned_url;
    if (lcsSubView === "gating") return pipelineData.gating_url;
    return pipelineData.restored_url;
  }, [pipelineData, lcsSubView]);

  return (
    <section id="hero" className="relative z-10 pt-8 pb-12 px-4 sm:px-6 lg:px-8 max-w-[1520px] mx-auto">
      {/* Documentary Hero Headline + Controls */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-5 mb-6">
        <div className="max-w-2xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#0E7C86]/25 border border-cyan-400/30 text-cyan-200 text-xs font-mono mb-3">
            <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
            2 m · LIVE END-TO-END PIPELINE
            <span className="text-slate-400 ml-1">
              ({backendOnline ? "GPU Inference Online" : "Precomputed Reef Cache"})
            </span>
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-white tracking-tight leading-[1.12]">
            Seeing clearly beneath the scatter.
          </h2>
          <p className="text-slate-300 text-sm sm:text-base mt-2.5 leading-relaxed">
            Follow a single reef frame left-to-right: <span className="text-cyan-300 font-medium">LCS-Net</span> strips underwater haze,{" "}
            <span className="text-cyan-300 font-medium">YOLO11-P2-CBAM</span> detects coral pathology at 4 scales, and calibrated dials produce an ecological reef verdict.
          </p>
        </div>

        {/* Hero Controls */}
        <div className="flex flex-wrap items-center gap-3 self-start lg:self-end">
          <button
            type="button"
            onClick={onRunPipeline}
            disabled={isRunning}
            className="inline-flex items-center gap-2.5 px-5 py-3 rounded-xl font-semibold text-sm text-[#04141F] bg-gradient-to-r from-cyan-300 via-teal-300 to-emerald-300 hover:brightness-110 active:scale-[0.98] transition-all shadow-[0_0_24px_rgba(56,189,248,0.35)] disabled:opacity-60"
          >
            <Play className="w-4 h-4 fill-current" />
            <span>{isRunning ? "Tracing Pipeline..." : "Run pipeline"}</span>
          </button>

          <button
            type="button"
            onClick={() => setSkipRestoration((v) => !v)}
            className={`inline-flex items-center gap-2.5 px-4 py-3 rounded-xl text-sm font-medium border transition-all ${
              skipRestoration
                ? "bg-orange-500/20 border-orange-400/70 text-orange-200 shadow-[0_0_18px_rgba(249,115,22,0.28)]"
                : "bg-[#04141F]/70 border-cyan-500/30 text-slate-200 hover:border-cyan-400/60"
            }`}
          >
            <span
              className={`w-8 h-4 rounded-full relative transition-colors ${
                skipRestoration ? "bg-orange-500" : "bg-slate-600"
              }`}
            >
              <span
                className={`absolute top-0.5 w-3 h-3 rounded-full bg-white transition-all ${
                  skipRestoration ? "right-0.5" : "left-0.5"
                }`}
              />
            </span>
            <span>Skip restoration</span>
          </button>
        </div>
      </div>

      {/* Clear Visual Flow Stepper Bar (Left -> Right with Traveling Light Pulse) */}
      <div className="mb-5 rounded-2xl bg-[#04141F]/85 border border-cyan-500/20 backdrop-blur-md p-3 relative overflow-hidden">
        {/* Progress beam */}
        <div className="hidden md:block absolute bottom-0 left-0 right-0 h-[3px] bg-slate-800/80">
          <div
            className="h-full bg-gradient-to-r from-cyan-400 via-[#0E7C86] to-emerald-400 transition-all duration-500 relative"
            style={{ width: `${((activeStep + 1) / 5) * 100}%` }}
          >
            {isRunning && (
              <span className="absolute right-0 top-1/2 -translate-y-1/2 w-5 h-3 rounded-full bg-white blur-[2px] shadow-[0_0_14px_#38BDF8]" />
            )}
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 items-center">
          {STEP_PILLS.map((st, idx) => {
            const isCurr = nodePulse(st.idx);
            const isDone = nodeActive(st.idx);
            const isBypassed = st.idx === 1 && skipRestoration;
            return (
              <button
                key={st.num}
                type="button"
                onClick={() => onJumpStage(st.target)}
                className={`flex items-center justify-between gap-2 px-3 py-2 rounded-xl border text-left transition-all ${
                  isBypassed
                    ? "bg-orange-950/30 border-orange-400/40 text-orange-200"
                    : isCurr
                    ? "bg-cyan-400/20 border-cyan-300 text-white shadow-[0_0_18px_rgba(56,189,248,0.28)]"
                    : isDone
                    ? "bg-[#062233]/80 border-cyan-500/30 text-slate-100 hover:border-cyan-300/60"
                    : "bg-white/5 border-white/10 text-slate-400"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[10px] font-bold px-1.5 py-0.5 rounded bg-[#04141F] text-cyan-300">
                      {st.num}
                    </span>
                    <span className="text-xs font-semibold truncate">{st.name}</span>
                  </div>
                  <div className="font-mono text-[10px] text-slate-400 truncate mt-0.5">
                    {isBypassed ? "Bypassed (raw)" : st.sub}
                  </div>
                </div>
                {idx < 4 && <ChevronRight className="w-3.5 h-3.5 text-cyan-400/60 flex-shrink-0 hidden sm:block" />}
              </button>
            );
          })}
        </div>
      </div>

      {/* 5-Stage Left-to-Right Pipeline with Explicit Directional Arrows */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_28px_minmax(0,1.08fr)_28px_minmax(0,1.32fr)_28px_minmax(0,0.94fr)_28px_minmax(0,1.06fr)] gap-3 xl:gap-1.5 items-stretch">
        {/* ============================================================ */}
        {/* STAGE 1: CAPTURE                                             */}
        {/* ============================================================ */}
        <div
          className={`rounded-2xl border backdrop-blur-md p-3.5 flex flex-col justify-between transition-all duration-500 ${
            nodePulse(0)
              ? "bg-[#072638]/95 border-cyan-300 shadow-[0_0_28px_rgba(56,189,248,0.3)]"
              : nodeActive(0)
              ? "bg-[#061D2C]/90 border-cyan-500/35"
              : "bg-[#04141F]/80 border-white/10"
          }`}
        >
          <div>
            <button
              type="button"
              onClick={() => onJumpStage("why-raw-fails")}
              className="w-full flex items-center justify-between text-left group mb-2.5"
              title="Click to jump to Why Raw Images Fail"
            >
              <div>
                <span className="font-mono text-[10px] uppercase tracking-widest text-cyan-400 block">
                  Step 1 · Input
                </span>
                <h2 className="font-serif text-base font-semibold text-white group-hover:text-cyan-300 transition-colors">
                  Diver / ROV / drone frame
                </h2>
              </div>
              <Eye className="w-4 h-4 text-cyan-400/70 group-hover:text-cyan-300 flex-shrink-0" />
            </button>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#020B12] border border-white/10 mb-2.5">
              {pipelineData?.original_url ? (
                <img
                  src={resolveImgUrl(pipelineData.original_url)}
                  alt="Captured reef frame"
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-xs text-slate-500">
                  Select a reef frame
                </div>
              )}
              <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-[#04141F]/85 border border-white/15 font-mono text-[10px] text-slate-200">
                RAW INPUT
              </span>
              <span className="absolute bottom-2 left-2 px-2 py-0.5 rounded bg-[#04141F]/85 border border-white/10 font-mono text-[10px] text-cyan-200">
                {pipelineData?.tag || "Uploaded Frame"}
              </span>
            </div>

            {/* 4 Sample Reef Thumbnails */}
            <div className="text-[10px] font-mono text-slate-400 mb-1">Sample reef frames:</div>
            <div className="grid grid-cols-4 gap-1.5 mb-2.5">
              {samples.map((s, i) => {
                const selected = activeSampleId === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => onSelectSample(s)}
                    title={s.title}
                    className={`relative aspect-square rounded-lg overflow-hidden border transition-all ${
                      selected
                        ? "border-cyan-300 ring-2 ring-cyan-400/40 scale-[1.03]"
                        : "border-white/15 opacity-75 hover:opacity-100"
                    }`}
                  >
                    <img src={s.original_url} alt={s.title} className="w-full h-full object-cover" />
                    <span className="absolute bottom-0.5 right-0.5 px-1 rounded bg-[#04141F]/80 font-mono text-[8px] text-white">
                      #{i + 1}
                    </span>
                  </button>
                );
              })}
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={handleFileChange}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full inline-flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-xl text-xs font-medium bg-white/5 hover:bg-cyan-500/15 border border-white/15 hover:border-cyan-400/40 text-slate-200 transition-colors"
            >
              <Upload className="w-3.5 h-3.5 text-cyan-300" />
              Upload diver / ROV / drone frame
            </button>
          </div>

          <div className="mt-2.5 pt-2 border-t border-white/10 flex items-center justify-between font-mono text-[10px] text-slate-400">
            <span>{pipelineData?.image_shape ? `${pipelineData.image_shape[1]}×${pipelineData.image_shape[0]} px` : "640×640 px"}</span>
            <span className="text-cyan-300">Degraded RGB</span>
          </div>
        </div>

        <FlowArrow active={nodeActive(1)} pulsing={nodePulse(1)} bypassed={skipRestoration} />

        {/* ============================================================ */}
        {/* STAGE 2: LCS-NET                                             */}
        {/* ============================================================ */}
        <div
          className={`rounded-2xl border backdrop-blur-md p-3.5 flex flex-col justify-between transition-all duration-500 ${
            skipRestoration
              ? "bg-[#04141F]/55 border-dashed border-orange-400/50 opacity-80"
              : nodePulse(1)
              ? "bg-[#072638]/95 border-cyan-300 shadow-[0_0_28px_rgba(56,189,248,0.35)]"
              : nodeActive(1)
              ? "bg-[#061D2C]/90 border-teal-400/40"
              : "bg-[#04141F]/70 border-white/10 opacity-80"
          }`}
        >
          <div>
            <button
              type="button"
              onClick={() => onJumpStage("stage-lcsnet")}
              className="w-full flex items-center justify-between text-left group mb-2.5"
              title="Click to jump to Stage 1: LCS-Net"
            >
              <div>
                <span className="font-mono text-[10px] uppercase tracking-widest text-teal-300 block">
                  Step 2 · Optical Restore
                </span>
                <h2 className="font-serif text-base font-semibold text-white group-hover:text-cyan-300 transition-colors">
                  LCS-Net Fusion
                </h2>
              </div>
              <Sparkles className="w-4 h-4 text-teal-300/80 flex-shrink-0" />
            </button>

            {/* Explicit Branch Merge Row: Physics + Learned + Gating */}
            <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-1 mb-2.5">
              {[
                { key: "physics", label: "Physics DCP", url: pipelineData?.physics_url },
                { sep: "+" },
                { key: "learned", label: "Learned CNN", url: pipelineData?.learned_url },
                { sep: "×" },
                { key: "gating", label: "Gate α", url: pipelineData?.gating_url },
              ].map((b, i) =>
                b.sep ? (
                  <span key={i} className="font-mono text-xs font-bold text-cyan-300 text-center">
                    {b.sep}
                  </span>
                ) : (
                  <button
                    key={b.key}
                    type="button"
                    onClick={() => setLcsSubView(b.key)}
                    className={`rounded-lg overflow-hidden border text-left transition-all ${
                      lcsSubView === b.key
                        ? "border-cyan-300 ring-1 ring-cyan-400/50"
                        : "border-white/15 opacity-85 hover:opacity-100"
                    }`}
                  >
                    <div className="aspect-square bg-[#020B12]">
                      {nodeActive(1) && b.url && (
                        <img src={resolveImgUrl(b.url)} alt={b.label} className="w-full h-full object-cover" />
                      )}
                    </div>
                    <div className="px-1 py-0.5 text-[8px] font-mono text-center text-slate-200 bg-[#031019] truncate">
                      {b.label}
                    </div>
                  </button>
                )
              )}
            </div>

            {/* Equals Restored Output */}
            <div className="flex items-center justify-center gap-1.5 font-mono text-[10px] text-teal-300 mb-1.5">
              <span>↓</span>
              <span>α·J<sub>phys</sub> + (1−α)·J<sub>cnn</sub></span>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#020B12] border border-teal-400/30">
              {skipRestoration ? (
                <div className="w-full h-full flex flex-col items-center justify-center p-4 text-center bg-orange-950/25">
                  <span className="font-mono text-xs text-orange-300 font-bold">
                    RESTORATION BYPASSED
                  </span>
                  <span className="text-[11px] text-slate-300 mt-1">
                    Raw hazy frame sent straight to YOLO11 to expose detection failure.
                  </span>
                </div>
              ) : nodeActive(1) && lcsPreviewUrl ? (
                <img
                  src={resolveImgUrl(lcsPreviewUrl)}
                  alt="LCS-Net restored output"
                  className="w-full h-full object-cover transition-opacity duration-500"
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-xs text-slate-500">
                  Awaiting LCS-Net...
                </div>
              )}

              {!skipRestoration && (
                <button
                  type="button"
                  onClick={() => setLcsSubView("restored")}
                  className="absolute top-2 left-2 px-2 py-0.5 rounded bg-[#0E7C86]/90 border border-cyan-300/30 font-mono text-[10px] text-white"
                >
                  {lcsSubView === "restored" ? "RESTORED OUTPUT" : `${lcsSubView.toUpperCase()} (tap to fuse)`}
                </button>
              )}
            </div>
          </div>

          <div className="mt-2.5 pt-2 border-t border-white/10 flex items-center justify-between font-mono text-[10px]">
            <span className="text-emerald-300 font-semibold">+5.37 dB PSNR</span>
            <span className="text-slate-400">
              {pipelineData?.metrics?.PSNR ? `Frame: ${pipelineData.metrics.PSNR.toFixed(1)} dB` : "SSIM 0.922"}
            </span>
          </div>
        </div>

        <FlowArrow active={nodeActive(2)} pulsing={nodePulse(2)} bypassed={skipRestoration} />

        {/* ============================================================ */}
        {/* STAGE 3: YOLO11-P2-CBAM                                      */}
        {/* ============================================================ */}
        <div
          className={`rounded-2xl border backdrop-blur-md p-3.5 flex flex-col justify-between transition-all duration-500 ${
            nodePulse(2)
              ? "bg-[#072638]/95 border-cyan-300 shadow-[0_0_28px_rgba(56,189,248,0.35)]"
              : nodeActive(2)
              ? "bg-[#061D2C]/90 border-cyan-500/35"
              : "bg-[#04141F]/70 border-white/10 opacity-80"
          }`}
        >
          <div>
            <button
              type="button"
              onClick={() => onJumpStage("stage-yolo")}
              className="w-full flex items-center justify-between text-left group mb-2.5"
              title="Click to jump to Stage 2: YOLO11-P2-CBAM"
            >
              <div>
                <span className="font-mono text-[10px] uppercase tracking-widest text-cyan-400 block">
                  Step 3 · Multi-Scale Detection
                </span>
                <h2 className="font-serif text-base font-semibold text-white group-hover:text-cyan-300 transition-colors">
                  YOLO11-P2-CBAM
                </h2>
              </div>
              <Layers className="w-4 h-4 text-cyan-300/80 flex-shrink-0" />
            </button>

            {/* 4 Detection Scales pulsing */}
            <div className="grid grid-cols-4 gap-1.5 mb-2.5">
              {[
                { scale: "P2 /4", desc: "160² tiny" },
                { scale: "P3 /8", desc: "80² small" },
                { scale: "P4 /16", desc: "40² med" },
                { scale: "P5 /32", desc: "20² reef" },
              ].map((s, idx) => (
                <div
                  key={s.scale}
                  className={`rounded-lg py-1 px-1 text-center border font-mono transition-all ${
                    nodePulse(2)
                      ? "bg-cyan-400/25 border-cyan-300 text-white animate-pulse"
                      : nodeActive(2)
                      ? "bg-[#0E7C86]/25 border-teal-400/40 text-cyan-100"
                      : "bg-white/5 border-white/10 text-slate-500"
                  }`}
                  style={{ animationDelay: `${idx * 110}ms` }}
                >
                  <div className="text-[10px] font-bold">{s.scale}</div>
                  <div className="text-[8px] text-slate-400">{s.desc}</div>
                </div>
              ))}
            </div>

            {skipRestoration ? (
              <div className="space-y-2">
                <div className="px-2.5 py-1.5 rounded-lg bg-orange-950/40 border border-orange-400/40 font-mono text-[10px] text-orange-200 flex justify-between">
                  <span>Raw: {rawHealth.totalCount} boxes ({rawHealth.counts.bleached_coral} bleached)</span>
                  <span className="text-emerald-300">Restored: {restoredHealth.totalCount} ({restoredHealth.counts.bleached_coral} bleached)</span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <DetectionCanvasFrame
                    imageUrl={pipelineData?.original_url}
                    detections={nodeActive(2) ? rawHealth.filtered : []}
                    imageShape={pipelineData?.image_shape}
                    scanKey={scanKey}
                    badgeLabel="RAW (NO LCS-NET)"
                    badgeStyle="bg-orange-950/90 text-orange-200 border border-orange-400/50"
                  />
                  <DetectionCanvasFrame
                    imageUrl={pipelineData?.restored_url}
                    detections={nodeActive(2) ? restoredHealth.filtered : []}
                    imageShape={pipelineData?.image_shape}
                    scanKey={scanKey}
                    badgeLabel="WITH LCS-NET"
                    badgeStyle="bg-emerald-950/90 text-emerald-200 border border-emerald-400/50"
                  />
                </div>
              </div>
            ) : (
              <DetectionCanvasFrame
                imageUrl={pipelineData?.restored_url}
                detections={nodeActive(2) ? restoredHealth.filtered : []}
                imageShape={pipelineData?.image_shape}
                scanKey={scanKey}
                badgeLabel="DETECTED BOXES ON RESTORED"
              />
            )}

            {/* Compact color legend right under image */}
            <div className="flex items-center justify-center gap-3 mt-2 font-mono text-[10px]">
              <span className="flex items-center gap-1 text-emerald-300">
                <span className="w-2 h-2 rounded-sm bg-[#10B981]" /> Healthy
              </span>
              <span className="flex items-center gap-1 text-[#F5EFE6]">
                <span className="w-2 h-2 rounded-sm bg-[#F5EFE6]" /> Bleached
              </span>
              <span className="flex items-center gap-1 text-[#C4B29D]">
                <span className="w-2 h-2 rounded-sm bg-[#8D7B68]" /> Dead
              </span>
            </div>
          </div>

          <div className="mt-2.5 pt-2 border-t border-white/10 flex items-center justify-between font-mono text-[10px]">
            <span className="text-cyan-300 font-semibold">46.4% mAP@50</span>
            <span className="text-slate-400 tabular-nums">
              {pipelineData?.candidates_restored?.length || 0} candidate proposals
            </span>
          </div>
        </div>

        <FlowArrow active={nodeActive(3)} pulsing={nodePulse(3)} />

        {/* ============================================================ */}
        {/* STAGE 4: CALIBRATED DECISION                                 */}
        {/* ============================================================ */}
        <div
          className={`rounded-2xl border backdrop-blur-md p-3.5 flex flex-col justify-between transition-all duration-500 ${
            nodePulse(3)
              ? "bg-[#072638]/95 border-cyan-300 shadow-[0_0_28px_rgba(56,189,248,0.35)]"
              : nodeActive(3)
              ? "bg-[#061D2C]/90 border-cyan-500/35"
              : "bg-[#04141F]/70 border-white/10 opacity-80"
          }`}
        >
          <div>
            <div className="flex items-center justify-between mb-2">
              <button
                type="button"
                onClick={() => onJumpStage("stage-calibration")}
                className="text-left group"
                title="Click to jump to Stage 3: Calibration"
              >
                <span className="font-mono text-[10px] uppercase tracking-widest text-orange-300 block">
                  Step 4 · Threshold Filter
                </span>
                <h2 className="font-serif text-base font-semibold text-white group-hover:text-cyan-300 transition-colors">
                  Calibrated Decision
                </h2>
              </button>
              <button
                type="button"
                onClick={() =>
                  setThresholds({
                    healthy_coral: 0.22,
                    bleached_coral: 0.26,
                    dead_coral: 0.56,
                  })
                }
                className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 hover:text-white transition-colors"
                title="Reset to optimal thresholds (0.22 / 0.26 / 0.56)"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>

            <p className="text-[11px] text-slate-400 leading-snug mb-2.5">
              Drag any threshold dial to add or suppress detections on the image in real time:
            </p>

            <div className="space-y-2">
              <ThresholdDial
                label="Healthy"
                color={CLASS_META.healthy_coral.color}
                value={thresholds.healthy_coral}
                defaultVal={0.22}
                keptCount={(skipRestoration ? rawHealth : restoredHealth).counts.healthy_coral}
                totalCount={candidateTotals.healthy_coral}
                onChange={(v) => setThresholds((prev) => ({ ...prev, healthy_coral: v }))}
              />
              <ThresholdDial
                label="Bleached"
                color={CLASS_META.bleached_coral.color}
                value={thresholds.bleached_coral}
                defaultVal={0.26}
                keptCount={(skipRestoration ? rawHealth : restoredHealth).counts.bleached_coral}
                totalCount={candidateTotals.bleached_coral}
                onChange={(v) => setThresholds((prev) => ({ ...prev, bleached_coral: v }))}
              />
              <ThresholdDial
                label="Dead"
                color={CLASS_META.dead_coral.color}
                value={thresholds.dead_coral}
                defaultVal={0.56}
                keptCount={(skipRestoration ? rawHealth : restoredHealth).counts.dead_coral}
                totalCount={candidateTotals.dead_coral}
                onChange={(v) => setThresholds((prev) => ({ ...prev, dead_coral: v }))}
              />
            </div>
          </div>

          <div className="mt-2.5 pt-2 border-t border-white/10 flex items-center justify-between font-mono text-[10px]">
            <span className="text-orange-300 font-semibold">+19.7% Dead F1</span>
            <span className="text-slate-400 flex items-center gap-1">
              <Sliders className="w-3 h-3" /> Live Filter
            </span>
          </div>
        </div>

        <FlowArrow active={nodeActive(4)} pulsing={nodePulse(4)} />

        {/* ============================================================ */}
        {/* STAGE 5: REEF HEALTH REPORT (Farm-Style Summary Card)        */}
        {/* ============================================================ */}
        <div
          className={`rounded-2xl border backdrop-blur-md p-3.5 flex flex-col justify-between transition-all duration-500 md:col-span-2 xl:col-span-1 ${
            nodePulse(4)
              ? "bg-[#072638]/95 border-cyan-300 shadow-[0_0_28px_rgba(56,189,248,0.35)]"
              : nodeActive(4)
              ? "bg-[#061D2C]/90 border-emerald-400/35"
              : "bg-[#04141F]/70 border-white/10 opacity-80"
          }`}
        >
          {(() => {
            const activeHealth = skipRestoration ? rawHealth : restoredHealth;
            return (
              <>
                <div>
                  <button
                    type="button"
                    onClick={() => onJumpStage("results")}
                    className="w-full flex items-center justify-between text-left group mb-2.5"
                    title="Click to jump to Results & Confusion Matrix"
                  >
                    <div>
                      <span className="font-mono text-[10px] uppercase tracking-widest text-emerald-300 block">
                        Step 5 · Summary Card
                      </span>
                      <h2 className="font-serif text-base font-semibold text-white group-hover:text-cyan-300 transition-colors">
                        Reef Health Report
                      </h2>
                    </div>
                    <Activity className="w-4 h-4 text-emerald-300/80 flex-shrink-0" />
                  </button>

                  {/* Big Score Banner */}
                  <div className="flex items-center justify-between bg-[#031019]/90 border border-white/10 rounded-xl px-3 py-2.5 mb-2.5">
                    <div>
                      <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400 block">
                        Health Score
                      </span>
                      <span className="text-[11px] text-slate-300">Area-weighted</span>
                    </div>
                    <div className="text-right tabular-nums">
                      <span
                        className="font-mono text-2xl font-bold"
                        style={{ color: activeHealth.statusColor }}
                      >
                        {activeHealth.healthScore}
                      </span>
                      <span className="font-mono text-xs text-slate-500">/100</span>
                    </div>
                  </div>

                  {/* Class Cover Breakdown */}
                  <div className="space-y-2 mb-2.5">
                    {[
                      {
                        label: "Healthy",
                        pct: activeHealth.cover.healthy,
                        cnt: activeHealth.counts.healthy_coral,
                        color: CLASS_META.healthy_coral.color,
                      },
                      {
                        label: "Bleached",
                        pct: activeHealth.cover.bleached,
                        cnt: activeHealth.counts.bleached_coral,
                        color: CLASS_META.bleached_coral.color,
                      },
                      {
                        label: "Dead",
                        pct: activeHealth.cover.dead,
                        cnt: activeHealth.counts.dead_coral,
                        color: CLASS_META.dead_coral.color,
                      },
                    ].map((row) => (
                      <div key={row.label} className="text-[11px]">
                        <div className="flex justify-between font-mono mb-0.5 tabular-nums">
                          <span style={{ color: row.color }}>{row.label}</span>
                          <span className="text-slate-200">
                            {row.pct}% cover <span className="text-slate-500">({row.cnt})</span>
                          </span>
                        </div>
                        <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.min(100, Math.max(row.cnt > 0 ? 5 : 0, row.pct))}%`,
                              backgroundColor: row.color,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Plain-language Verdict */}
                  <div className="p-2.5 rounded-xl bg-[#04141F]/95 border border-cyan-500/25">
                    <span className="font-mono text-[9px] uppercase tracking-wider text-cyan-400 block mb-0.5">
                      Plain-Language Verdict
                    </span>
                    <p className="text-xs text-slate-100 leading-snug">“{activeHealth.verdict}”</p>
                  </div>
                </div>

                <div className="mt-2.5 pt-2 border-t border-white/10 grid grid-cols-3 gap-1 text-center font-mono text-[10px] tabular-nums">
                  <div>
                    <span className="text-slate-500 block">Bleach</span>
                    <span className="text-[#F5EFE6]">{activeHealth.bleachingPrevalence}%</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">D/(D+H)</span>
                    <span className="text-[#C4B29D]">{activeHealth.deadToLive}%</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Stress</span>
                    <span className="text-orange-300">{activeHealth.stressFraction}%</span>
                  </div>
                </div>
              </>
            );
          })()}
        </div>
      </div>

      {/* Spine Continuation Connector */}
      <div className="flex flex-col items-center mt-8">
        <span className="font-mono text-[10px] tracking-widest uppercase text-cyan-400/75 mb-2">
          Descend the pipeline spine
        </span>
        <div className="w-px h-12 bg-gradient-to-b from-cyan-400/20 via-[#0E7C86]/12 to-transparent" />
      </div>
    </section>
  );
}
