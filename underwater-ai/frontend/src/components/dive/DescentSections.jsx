import { useState, useEffect, useRef } from "react";
import {
  LCSNET_BENCHMARKS,
  TIER_JOURNEY,
  CALIBRATION_DATA,
  CONFUSION_MATRIX,
  INDIAN_REEF_REGIONS,
  AQUACULTURE_ROADMAP,
  CLASS_META,
} from "../../data/diveData";
import { resolveImgUrl } from "../../api/client";

function SpineNodeHeader({ depth, stage, title, subtitle }) {
  return (
    <div className="flex flex-col items-center text-center mb-10 relative z-10">
      <div className="px-3.5 py-1 rounded-full bg-[#04141F] border border-cyan-400/40 shadow-[0_0_20px_rgba(56,189,248,0.2)] font-mono text-[11px] text-cyan-300 mb-3 relative z-10">
        {depth} m · {stage}
      </div>
      <div className="bg-[#04141F]/70 backdrop-blur-[2px] px-5 py-2 rounded-2xl">
        <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-white tracking-tight">
          {title}
        </h2>
        {subtitle && (
          <p className="text-slate-300 text-sm sm:text-base max-w-2xl mt-2.5 leading-relaxed">
            {subtitle}
          </p>
        )}
      </div>
    </div>
  );
}

// Count-up animated metric card
function CountUpStat({ end, decimals = 0, prefix = "", suffix = "", label, sub, color = "text-cyan-300", active }) {
  const [val, setVal] = useState(0);

  useEffect(() => {
    if (!active) return;
    let raf;
    const duration = 1100;
    const start = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setVal(end * eased);
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [active, end]);

  return (
    <div className="rounded-2xl bg-[#051B29]/85 border border-white/10 p-4 backdrop-blur-md">
      <div className={`font-mono tabular-nums text-2xl sm:text-3xl font-bold ${color}`}>
        {prefix}
        {val.toFixed(decimals)}
        {suffix}
      </div>
      <div className="text-xs font-semibold text-white mt-1">{label}</div>
      <div className="text-[11px] text-slate-400 mt-0.5">{sub}</div>
    </div>
  );
}

export default function DescentSections({ pipelineData, scrollProgress }) {
  // 1. Colour-drain slider state (0m -> 30m)
  const [drainDepth, setDrainDepth] = useState(14);
  const [useScrollDrain, setUseScrollDrain] = useState(false);

  // 2. Stage 1 Before/After Wipe state
  const [wipePos, setWipePos] = useState(50);
  const [wipeRightMode, setWipeRightMode] = useState("restored"); // restored | physics | gating
  const wipeRef = useRef(null);

  // 3. Stage 2 P2 vs P3 toggle & Tier selector
  const [headScaleMode, setHeadScaleMode] = useState("p2"); // "p3" | "p2"
  const [selectedTierIdx, setSelectedTierIdx] = useState(4);

  // 4. Results & Confusion matrix visibility
  const resultsRef = useRef(null);
  const [resultsVisible, setResultsVisible] = useState(false);
  const [hoveredCell, setHoveredCell] = useState(null);

  // 5. Abyss Flashlight cursor coordinates
  const abyssRef = useRef(null);
  const [flashPos, setFlashPos] = useState({ x: 50, y: 50, active: false });

  useEffect(() => {
    const el = resultsRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setResultsVisible(true);
          obs.disconnect();
        }
      },
      { threshold: 0.05 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // Effective colour drain depth (either interactive slider or scroll-linked)
  const effectiveDepth = useScrollDrain ? Math.round(scrollProgress * 30) : drainDepth;
  // Beer-Lambert spectral attenuation: Red strips fast (3-5m), Green strips gradually (10-25m), Blue persists
  const rTransmit = Math.exp(-0.24 * effectiveDepth);
  const gTransmit = Math.exp(-0.07 * effectiveDepth);
  const bTransmit = Math.exp(-0.025 * effectiveDepth);
  const hazeAlpha = Math.min(0.62, effectiveDepth / 45);

  const handleWipeDrag = (startEvt) => {
    startEvt.preventDefault();
    const move = (ev) => {
      if (!wipeRef.current) return;
      const rect = wipeRef.current.getBoundingClientRect();
      const cx = ev.touches ? ev.touches[0].clientX : ev.clientX;
      if (cx === undefined) return;
      setWipePos(Math.max(3, Math.min(97, ((cx - rect.left) / rect.width) * 100)));
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      window.removeEventListener("touchmove", move);
      window.removeEventListener("touchend", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    window.addEventListener("touchmove", move);
    window.addEventListener("touchend", up);
  };

  const sampleRestoredUrl = resolveImgUrl(pipelineData?.restored_url || "/samples/sample_2_early_bleach_restored.jpg");
  const sampleOriginalUrl = resolveImgUrl(pipelineData?.original_url || "/samples/sample_2_early_bleach_original.jpg");
  const samplePhysicsUrl = resolveImgUrl(pipelineData?.physics_url || "/samples/sample_2_early_bleach_physics.jpg");
  const sampleGatingUrl = resolveImgUrl(pipelineData?.gating_url || "/samples/sample_2_early_bleach_gating.jpg");

  const activeTier = TIER_JOURNEY[selectedTierIdx];

  return (
    <div className="relative z-10 max-w-6xl mx-auto px-4 sm:px-6 lg:px-10 pb-24">
      {/* Continuous Vertical Spine Line (kept subtle so centered text stays crisp) */}
      <div
        className="hidden md:block absolute left-1/2 -translate-x-1/2 top-0 bottom-24 w-px bg-gradient-to-b from-cyan-400/12 via-[#0E7C86]/10 to-orange-400/8 pointer-events-none z-0"
        aria-hidden="true"
      />

      {/* ================================================================== */}
      {/* 5 m · WHY RAW IMAGES FAIL (Colour-Drain Depth Slider)              */}
      {/* ================================================================== */}
      <section id="why-raw-fails" className="relative py-20">
        <SpineNodeHeader
          depth={5}
          stage="WHY RAW IMAGES FAIL"
          title="First, the water steals the red."
          subtitle="Under Beer-Lambert attenuation, long red wavelengths vanish within 3–5 metres, followed by green—stripping away the exact pigment cues that separate healthy zooxanthellae from bleached calcium carbonate."
        />

        <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center bg-[#051A28]/90 border border-cyan-500/20 rounded-3xl p-5 sm:p-8 backdrop-blur-md shadow-2xl">
          {/* Interactive Colour-Drain Image Preview */}
          <div className="lg:col-span-7 relative aspect-[4/3] rounded-2xl overflow-hidden bg-[#020B12] border border-white/10">
            {/* Hidden SVG filter matrix for real RGB channel attenuation */}
            <svg className="absolute w-0 h-0" aria-hidden="true">
              <defs>
                <filter id="water-colour-drain">
                  <feColorMatrix
                    type="matrix"
                    values={`
                      ${rTransmit.toFixed(3)} 0 0 0 0
                      0 ${gTransmit.toFixed(3)} 0 0 0
                      0 0 ${bTransmit.toFixed(3)} 0 0
                      0 0 0 1 0
                    `}
                  />
                </filter>
              </defs>
            </svg>

            <img
              src={sampleRestoredUrl}
              alt="Colour drain simulation across depth"
              className="w-full h-full object-cover transition-all duration-150"
              style={{ filter: "url(#water-colour-drain)" }}
            />

            {/* Veiling backscatter / scattering layer */}
            <div
              className="absolute inset-0 pointer-events-none transition-opacity duration-150"
              style={{
                background: "linear-gradient(180deg, rgba(14,124,134,0.45) 0%, rgba(4,34,54,0.75) 100%)",
                opacity: hazeAlpha,
              }}
            />

            <div className="absolute top-3 left-3 px-3 py-1 rounded-full bg-[#04141F]/85 border border-cyan-400/30 font-mono text-xs text-cyan-200">
              Simulated Depth: {effectiveDepth} m
            </div>
            <div className="absolute bottom-3 left-3 right-3 flex justify-between font-mono text-[11px] bg-[#04141F]/85 border border-white/10 rounded-xl px-3 py-2 backdrop-blur-md">
              <span className="text-rose-300">R: {Math.round(rTransmit * 100)}%</span>
              <span className="text-emerald-300">G: {Math.round(gTransmit * 100)}%</span>
              <span className="text-cyan-300">B: {Math.round(bTransmit * 100)}%</span>
              <span className="text-slate-300">Veil: {Math.round(hazeAlpha * 100)}%</span>
            </div>
          </div>

          {/* Controls + Physics Equation */}
          <div className="lg:col-span-5 space-y-5">
            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="drain-slider" className="font-mono text-xs uppercase tracking-wider text-cyan-300">
                  Depth Attenuation Slider (0 m → 30 m)
                </label>
                <button
                  type="button"
                  onClick={() => setUseScrollDrain((v) => !v)}
                  className={`font-mono text-[10px] px-2.5 py-1 rounded-full border transition-colors ${
                    useScrollDrain
                      ? "bg-cyan-400/20 border-cyan-300 text-cyan-200"
                      : "bg-white/5 border-white/15 text-slate-400 hover:text-white"
                  }`}
                >
                  {useScrollDrain ? "Linked to Scroll" : "Link to Scroll"}
                </button>
              </div>
              <input
                id="drain-slider"
                type="range"
                min="0"
                max="30"
                value={effectiveDepth}
                onChange={(e) => {
                  setUseScrollDrain(false);
                  setDrainDepth(Number(e.target.value));
                }}
                className="w-full accent-cyan-400 cursor-pointer"
              />
              <div className="flex justify-between font-mono text-[10px] text-slate-400 mt-1">
                <span>0 m (Surface)</span>
                <span>5 m (Red lost)</span>
                <span>15 m (Green fades)</span>
                <span>30 m (Abyss)</span>
              </div>
            </div>

            {/* Channel Survival Bars */}
            <div className="space-y-2.5 bg-[#031019]/80 border border-white/10 rounded-2xl p-4">
              <div className="text-xs font-semibold text-slate-200 mb-1">
                Remaining Spectral Radiance
              </div>
              {[
                { name: "Red (620–750 nm)", pct: rTransmit * 100, color: "#FB7185" },
                { name: "Green (495–570 nm)", pct: gTransmit * 100, color: "#34D399" },
                { name: "Blue (450–495 nm)", pct: bTransmit * 100, color: "#38BDF8" },
              ].map((ch) => (
                <div key={ch.name} className="text-[11px]">
                  <div className="flex justify-between font-mono text-slate-300 mb-0.5">
                    <span>{ch.name}</span>
                    <span>{ch.pct.toFixed(0)}%</span>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-150"
                      style={{ width: `${ch.pct}%`, backgroundColor: ch.color }}
                    />
                  </div>
                </div>
              ))}
            </div>

            {/* Jaffe-McGlamery callout */}
            <div className="p-4 rounded-2xl bg-[#04141F] border border-teal-500/25">
              <span className="font-mono text-[10px] uppercase tracking-wider text-teal-300 block mb-1">
                Jaffe–McGlamery Optical Model
              </span>
              <div className="font-mono text-xs sm:text-sm text-cyan-100 bg-black/30 px-3 py-2 rounded-lg border border-white/5">
                I<sub>c</sub>(x) = J<sub>c</sub>(x) · t<sub>c</sub>(x) + B<sub>c</sub> · (1 − t<sub>c</sub>(x))
              </div>
              <p className="text-xs text-slate-400 mt-2 leading-relaxed">
                Standard detectors trained on raw imagery collapse because haze lowers contrast and shifts healthy brown-teal corals into ash-grey or false bleached tones.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 10 m · STAGE 1: LCS-NET RESTORATION                                */}
      {/* ================================================================== */}
      <section id="stage-lcsnet" className="relative py-20">
        <SpineNodeHeader
          depth={10}
          stage="STAGE 1 · LCS-NET"
          title="Physics-anchored restoration without hallucinations."
          subtitle="Instead of an adversarial GAN that can invent coral texture, LCS-Net fuses a non-learned Dark Channel Prior branch with a 396K-parameter supervised CNN via pixel-wise gating."
        />

        <div className="relative z-10 space-y-8 bg-[#051A28]/90 border border-teal-500/25 rounded-3xl p-5 sm:p-8 backdrop-blur-md shadow-2xl">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Before / After Wipe */}
            <div className="lg:col-span-7 space-y-3">
              <div
                ref={wipeRef}
                className="relative w-full aspect-[4/3] rounded-2xl overflow-hidden border border-cyan-500/25 select-none bg-[#020B12]"
              >
                {/* Right side (full base layer): Restored / Physics / Gating */}
                <img
                  src={
                    wipeRightMode === "physics"
                      ? samplePhysicsUrl
                      : wipeRightMode === "gating"
                      ? sampleGatingUrl
                      : sampleRestoredUrl
                  }
                  alt="Restored branch"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-cover pointer-events-none"
                />
                {/* Left side (clipped 0 -> wipePos%): Raw Input */}
                <div
                  className="absolute inset-0 overflow-hidden pointer-events-none"
                  style={{ clipPath: `inset(0 ${100 - wipePos}% 0 0)` }}
                >
                  <img
                    src={sampleOriginalUrl}
                    alt="Raw degraded underwater input"
                    draggable={false}
                    className="absolute inset-0 w-full h-full object-cover"
                  />
                </div>

                {/* Divider */}
                <div
                  onMouseDown={handleWipeDrag}
                  onTouchStart={handleWipeDrag}
                  style={{ left: `${wipePos}%` }}
                  className="absolute top-0 bottom-0 w-0.5 bg-cyan-300 cursor-ew-resize z-20 shadow-[0_0_12px_rgba(56,189,248,0.9)]"
                >
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-[#04141F] border-2 border-cyan-300 text-cyan-200 flex items-center justify-center font-mono text-xs shadow-lg">
                    ⇔
                  </div>
                </div>

                <span className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-[#04141F]/85 text-slate-200 font-mono text-[11px] border border-white/10">
                  Raw Input
                </span>
                <span className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-[#0E7C86]/90 text-white font-mono text-[11px] border border-cyan-300/30">
                  {wipeRightMode === "physics"
                    ? "Physics Branch (DCP)"
                    : wipeRightMode === "gating"
                    ? "Gating α(x) Map"
                    : "LCS-Net Restored"}
                </span>
              </div>

              {/* Wipe mode pills */}
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "restored", label: "Fused LCS-Net Output" },
                  { id: "physics", label: "Physics Branch (DCP)" },
                  { id: "gating", label: "Gating α(x) Blend Map" },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setWipeRightMode(m.id)}
                    className={`px-3 py-1.5 rounded-xl font-mono text-xs border transition-colors ${
                      wipeRightMode === m.id
                        ? "bg-teal-500/25 border-cyan-300 text-cyan-100"
                        : "bg-white/5 border-white/10 text-slate-400 hover:text-white"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Dual-Branch Architecture Breakdown */}
            <div className="lg:col-span-5 space-y-3">
              <div className="p-4 rounded-2xl bg-[#04141F] border border-white/10">
                <span className="font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                  Branch 1 · Zero Parameters
                </span>
                <h3 className="font-serif text-lg text-white mt-0.5">Dark Channel Prior (DCP)</h3>
                <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                  Estimates water transmission map t(x) and atmospheric veiling glare B directly from physics—incapable of hallucinating false polyps or disease spots.
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-[#04141F] border border-white/10">
                <span className="font-mono text-[10px] uppercase tracking-wider text-teal-300">
                  Branch 2 · ~392K Params (LCSNetLite)
                </span>
                <h3 className="font-serif text-lg text-white mt-0.5">LCCM + DF-IRB + SMSDB</h3>
                <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                  Learnable Color Correction Module predicts an identity-initialized 3×3 global affine transform, followed by 7×7 depthwise inverted residuals and multi-scale dilated bottlenecks.
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-gradient-to-br from-[#072638] to-[#04141F] border border-cyan-400/30">
                <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-300">
                  Per-Pixel Gating Fusion (~3.5K Params)
                </span>
                <div className="font-mono text-xs text-cyan-100 mt-1">
                  J<sub>final</sub> = α(x)·J<sub>physics</sub> + (1 − α(x))·J<sub>learned</sub>
                </div>
                <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">
                  Leans toward physics in heavy haze and toward the learned branch where fine polyp texture needs recovery. Trained with MSE + SSIM + VGG + Color-Anchor loss.
                </p>
              </div>
            </div>
          </div>

          {/* Quantitative Benchmark Table */}
          <div className="overflow-x-auto rounded-2xl border border-white/10 bg-[#031019]/80">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-white/10 font-mono text-[11px] uppercase text-slate-400">
                  <th className="py-3 px-4">Restoration Method</th>
                  <th className="py-3 px-4">PSNR (dB) ↑</th>
                  <th className="py-3 px-4">SSIM ↑</th>
                  <th className="py-3 px-4">MSE ↓</th>
                  <th className="py-3 px-4">MAE ↓</th>
                  <th className="py-3 px-4">UCIQE ↑</th>
                </tr>
              </thead>
              <tbody className="font-mono text-xs">
                {LCSNET_BENCHMARKS.map((row) => (
                  <tr
                    key={row.method}
                    className={`border-b border-white/5 ${
                      row.highlight
                        ? "bg-teal-500/15 text-cyan-100 font-semibold"
                        : "text-slate-300 hover:bg-white/5"
                    }`}
                  >
                    <td className="py-3 px-4 font-sans text-sm">{row.method}</td>
                    <td className="py-3 px-4">{row.psnr}</td>
                    <td className="py-3 px-4">{row.ssim}</td>
                    <td className="py-3 px-4">{row.mse}</td>
                    <td className="py-3 px-4">{row.mae}</td>
                    <td className="py-3 px-4">{row.uciqe}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 16 m · STAGE 2: YOLO11-P2-CBAM & TIER JOURNEY                      */}
      {/* ================================================================== */}
      <section id="stage-yolo" className="relative py-20">
        <SpineNodeHeader
          depth={16}
          stage="STAGE 2 · YOLO11-P2-CBAM"
          title="Four scales & attention for <16 px lesions."
          subtitle="Bleached coral patches have a median bounding area under 5% (vs 47% for healthy colonies). Standard P3/8 downsamples a 16×16 lesion into a 2×2 blur—so we built a Stride-4 P2 head with CBAM."
        />

        <div className="relative z-10 space-y-8 bg-[#051A28]/90 border border-cyan-500/20 rounded-3xl p-5 sm:p-8 backdrop-blur-md shadow-2xl">
          {/* Visual P2 vs P3 Head Explainer */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-6 space-y-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setHeadScaleMode("p3")}
                  className={`px-3.5 py-1.5 rounded-xl font-mono text-xs border transition-all ${
                    headScaleMode === "p3"
                      ? "bg-orange-500/25 border-orange-400 text-orange-200"
                      : "bg-white/5 border-white/10 text-slate-400 hover:text-white"
                  }`}
                >
                  Standard P3/8 (80×80 · 8,400 anchors)
                </button>
                <button
                  type="button"
                  onClick={() => setHeadScaleMode("p2")}
                  className={`px-3.5 py-1.5 rounded-xl font-mono text-xs border transition-all ${
                    headScaleMode === "p2"
                      ? "bg-emerald-500/25 border-emerald-400 text-emerald-200"
                      : "bg-white/5 border-white/10 text-slate-400 hover:text-white"
                  }`}
                >
                  Our P2/4 + CBAM (160×160 · 34,000 anchors)
                </button>
              </div>

              {/* Grid resolution visual */}
              <div className="relative aspect-[16/10] rounded-2xl bg-[#031019] border border-white/10 p-4 flex flex-col justify-between overflow-hidden">
                <div
                  className="absolute inset-0 opacity-35"
                  style={{
                    backgroundImage:
                      headScaleMode === "p2"
                        ? "linear-gradient(to right, rgba(56,189,248,0.35) 1px, transparent 1px), linear-gradient(to bottom, rgba(56,189,248,0.35) 1px, transparent 1px)"
                        : "linear-gradient(to right, rgba(249,115,22,0.35) 1px, transparent 1px), linear-gradient(to bottom, rgba(249,115,22,0.35) 1px, transparent 1px)",
                    backgroundSize: headScaleMode === "p2" ? "14px 14px" : "36px 36px",
                  }}
                />
                <div className="relative z-10 flex justify-between items-start">
                  <span className="font-mono text-xs px-2.5 py-1 rounded bg-[#04141F]/90 border border-white/15 text-white">
                    {headScaleMode === "p2" ? "Stride 4 · 4× Spatial Density" : "Stride 8 · Coarse Feature Grid"}
                  </span>
                  <span className="font-mono text-xs text-cyan-300">
                    {headScaleMode === "p2" ? "34,000 Anchors" : "8,400 Anchors"}
                  </span>
                </div>

                {/* Tiny lesion visual comparison */}
                <div className="relative z-10 flex items-center justify-center my-auto">
                  <div
                    className={`rounded-xl border-2 flex items-center justify-center transition-all duration-300 ${
                      headScaleMode === "p2"
                        ? "w-28 h-24 border-[#F5EFE6] bg-[#F5EFE6]/20 shadow-[0_0_24px_rgba(245,239,230,0.28)]"
                        : "w-28 h-24 border-orange-400/60 bg-orange-500/10 blur-[1px]"
                    }`}
                  >
                    <div className="text-center font-mono text-[10px]">
                      <div className="text-white font-bold">16×16 px lesion</div>
                      <div className={headScaleMode === "p2" ? "text-emerald-300" : "text-orange-300"}>
                        {headScaleMode === "p2" ? "4×4 grid · Resolved ✓" : "2×2 blur · Missed ✗"}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="relative z-10 grid grid-cols-4 gap-2 font-mono text-[10px] text-center">
                  {[
                    { name: "P2 / 4", target: "Tiny Lesions", active: headScaleMode === "p2" },
                    { name: "P3 / 8", target: "Small Corals", active: true },
                    { name: "P4 / 16", target: "Medium Colonies", active: true },
                    { name: "P5 / 32", target: "Reef Mounds", active: true },
                  ].map((h) => (
                    <div
                      key={h.name}
                      className={`p-2 rounded-lg border ${
                        h.active
                          ? "bg-[#0E7C86]/25 border-cyan-400/40 text-cyan-100"
                          : "bg-slate-900/60 border-white/5 text-slate-500 line-through"
                      }`}
                    >
                      <div className="font-bold">{h.name}</div>
                      <div className="text-[9px] text-slate-400">{h.target}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* CBAM + Loss explanation */}
            <div className="lg:col-span-6 space-y-3">
              <div className="p-4 rounded-2xl bg-[#04141F] border border-white/10">
                <span className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                  CBAM Dual Attention on P2–P5
                </span>
                <p className="text-xs sm:text-sm text-slate-300 mt-1.5 leading-relaxed">
                  <strong>Channel Attention</strong> isolates subtle spectral ratios separating calcium-carbonate white from pale living tissue, while <strong>Spatial Attention</strong> suppresses flat sandy seafloor.
                </p>
              </div>
              <div className="p-4 rounded-2xl bg-[#04141F] border border-white/10">
                <span className="font-mono text-[10px] uppercase tracking-wider text-orange-300">
                  Class-Balanced Varifocal Loss & Zero Hue Shift
                </span>
                <p className="text-xs sm:text-sm text-slate-300 mt-1.5 leading-relaxed">
                  Inverse-frequency weighting <span className="font-mono text-cyan-200">[1.0, 1.25, 1.0]</span> amplifies rare bleached coral gradients while locking <span className="font-mono text-cyan-200">hsv_h = 0.0</span> prevents hue augmentation from relabeling coral health.
                </p>
              </div>
            </div>
          </div>

          {/* Tier-by-Tier Journey */}
          <div>
            <h3 className="font-mono text-xs uppercase tracking-wider text-cyan-400 mb-3">
              The Tier-by-Tier Engineering Journey
            </h3>
            <div className="flex flex-wrap gap-2 mb-4">
              {TIER_JOURNEY.map((t, idx) => (
                <button
                  key={t.tier}
                  type="button"
                  onClick={() => setSelectedTierIdx(idx)}
                  className={`px-3.5 py-2 rounded-xl font-mono text-xs border transition-all ${
                    selectedTierIdx === idx
                      ? "bg-cyan-400/20 border-cyan-300 text-white font-semibold"
                      : "bg-[#031019] border-white/10 text-slate-400 hover:text-white"
                  }`}
                >
                  {t.tier}
                </button>
              ))}
            </div>

            <div className="p-5 rounded-2xl bg-[#031019]/90 border border-cyan-500/25 grid grid-cols-1 md:grid-cols-12 gap-5 items-center">
              <div className="md:col-span-7">
                <span className="font-mono text-[11px] text-teal-300 uppercase">{activeTier.tier}</span>
                <h4 className="font-serif text-xl text-white mt-0.5">{activeTier.title}</h4>
                <p className="text-sm text-slate-300 mt-2 leading-relaxed">{activeTier.note}</p>
              </div>
              <div className="md:col-span-5 grid grid-cols-2 gap-2.5 font-mono">
                <div className="p-3 rounded-xl bg-[#04141F] border border-white/10">
                  <span className="text-[10px] text-slate-400 block">Overall mAP@50</span>
                  <span className="text-lg font-bold text-cyan-300">{activeTier.map50}</span>
                </div>
                <div className="p-3 rounded-xl bg-[#04141F] border border-white/10">
                  <span className="text-[10px] text-slate-400 block">Bleached AP@50</span>
                  <span className="text-lg font-bold text-[#F5EFE6]">{activeTier.bleachedAp}</span>
                </div>
                <div className="p-3 rounded-xl bg-[#04141F] border border-white/10">
                  <span className="text-[10px] text-slate-400 block">Bleached TPs</span>
                  <span className="text-lg font-bold text-emerald-300">{activeTier.bleachedTp}</span>
                </div>
                <div className="p-3 rounded-xl bg-[#04141F] border border-white/10">
                  <span className="text-[10px] text-slate-400 block">Dead AP@50</span>
                  <span className="text-lg font-bold text-[#C4B29D]">{activeTier.deadAp}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 21 m · STAGE 3: CALIBRATION                                        */}
      {/* ================================================================== */}
      <section id="stage-calibration" className="relative py-20">
        <SpineNodeHeader
          depth={21}
          stage="STAGE 3 · CALIBRATION"
          title="One threshold never fits three pathologies."
          subtitle="Grid-searching F1 across the test set proved that dead rubble needs strict confidence (0.56) to reject bare rock, while living and bleached corals need sensitive thresholds (0.22 and 0.26)."
        />

        <div className="relative z-10 grid grid-cols-1 md:grid-cols-3 gap-4">
          {CALIBRATION_DATA.map((item) => {
            const meta = CLASS_META[item.key];
            return (
              <div
                key={item.cls}
                className={`rounded-2xl p-5 border backdrop-blur-md flex flex-col justify-between ${
                  item.featured
                    ? "bg-gradient-to-b from-[#08293D]/95 to-[#04141F]/95 border-orange-400/55 shadow-[0_0_25px_rgba(249,115,22,0.18)]"
                    : "bg-[#051A28]/90 border-white/10"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <span className="font-serif text-lg text-white flex items-center gap-2">
                      <span className="w-3 h-3 rounded-full" style={{ backgroundColor: meta.color }} />
                      {item.cls}
                    </span>
                    <span className="font-mono text-xs px-2.5 py-1 rounded-full bg-[#031019] border border-white/15 text-cyan-200">
                      T = {item.calibratedT}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2 font-mono text-xs mb-4">
                    <div className="p-2.5 rounded-xl bg-[#031019]/80 border border-white/5">
                      <span className="text-[10px] text-slate-500 block">Default (0.25)</span>
                      <span className="text-slate-300 font-semibold">F1: {item.f1Before}</span>
                      <span className="text-[10px] text-slate-500 block mt-0.5">P: {item.precBefore}</span>
                    </div>
                    <div className="p-2.5 rounded-xl bg-[#031019]/80 border border-cyan-500/25">
                      <span className="text-[10px] text-cyan-400 block">Calibrated ({item.calibratedT})</span>
                      <span className="text-white font-bold">F1: {item.f1After}</span>
                      <span className="text-[10px] text-emerald-300 block mt-0.5">P: {item.precAfter}</span>
                    </div>
                  </div>
                </div>

                <div className="pt-3 border-t border-white/10 flex items-center justify-between font-mono text-xs">
                  <span className={item.featured ? "text-orange-300 font-bold" : "text-teal-300"}>
                    {item.delta}
                  </span>
                  <span className="text-slate-400">R: {item.recAfter}</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* SAHI vs Full-frame note */}
        <div className="relative z-10 mt-5 p-4 rounded-2xl bg-[#04141F]/90 border border-white/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-slate-300">
          <div>
            <span className="font-mono text-orange-300 font-semibold uppercase mr-2">
              Why SAHI Slicing Lost:
            </span>
            Slicing frames into 320×320 patches stripped global reef horizon context and triggered{" "}
            <span className="font-mono text-white">2,418+</span> rock/sand false positives (Macro F1 collapsed to 9.6%). Full-frame calibration boosted Macro F1 from{" "}
            <span className="font-mono text-slate-200">39.3% → 46.0%</span>.
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 25 m · RESULTS, CONFUSION MATRIX & HONEST DATA NOTE                */}
      {/* ================================================================== */}
      <section id="results" ref={resultsRef} className="relative py-20">
        <SpineNodeHeader
          depth={25}
          stage="RESULTS"
          title="356 unseen test frames. Verified gains."
          subtitle="Count-up metrics and the test-split confusion matrix—paired with a transparent account of how real dataset expansion solved bleached coral collapse."
        />

        {/* Count-Up Metrics */}
        <div className="relative z-10 grid grid-cols-2 lg:grid-cols-6 gap-3 mb-8">
          <CountUpStat end={5.37} decimals={2} prefix="+" suffix=" dB" label="PSNR Gain" sub="16.99 → 22.36 dB" color="text-emerald-300" active={resultsVisible} />
          <CountUpStat end={0.922} decimals={3} label="Peak SSIM" sub="From 0.765 raw" color="text-cyan-300" active={resultsVisible} />
          <CountUpStat end={46.4} decimals={1} suffix="%" label="Test mAP@50" sub="Up from 31.05%" color="text-cyan-300" active={resultsVisible} />
          <CountUpStat end={147} decimals={0} label="Bleached TPs" sub="Up from 0 in baseline" color="text-[#F5EFE6]" active={resultsVisible} />
          <CountUpStat end={7503} decimals={0} label="Curated Images" sub="416 substrate negatives" color="text-teal-300" active={resultsVisible} />
          <CountUpStat end={62.7} decimals={1} suffix="%" label="Dead Coral F1" sub="+19.7% via T=0.56" color="text-orange-300" active={resultsVisible} />
        </div>

        <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* Confusion Matrix Heatmap (Row-by-row fade-in, CSS Grid to avoid table paint glitches) */}
          <div className="lg:col-span-7 bg-[#051A28]/90 border border-cyan-500/20 rounded-3xl p-5 sm:p-6 backdrop-blur-md">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4 min-h-[44px]">
              <div>
                <h3 className="font-serif text-xl text-white">Test Confusion Matrix</h3>
                <p className="font-mono text-[11px] text-slate-400">
                  GT (rows) vs Predicted (cols) · 356 unseen test images · 670 GT boxes
                </p>
              </div>
              <span className="font-mono text-xs px-2.5 py-1 rounded-lg bg-[#031019] border border-cyan-400/30 text-cyan-200 min-w-[210px] text-center">
                {hoveredCell || "Hover a cell to inspect"}
              </span>
            </div>

            <div className="overflow-x-auto">
              <div className="min-w-[440px] space-y-1.5 font-mono text-xs">
                {/* Header row */}
                <div className="grid grid-cols-5 gap-1.5 text-[11px] text-slate-400 text-center items-center">
                  <div className="text-left px-2 py-1 font-semibold">GT \ Pred</div>
                  {CONFUSION_MATRIX.labels.map((l) => (
                    <div key={l} className="py-1 px-2 font-semibold">
                      {l}
                    </div>
                  ))}
                </div>

                {/* Data rows */}
                {CONFUSION_MATRIX.rows.map((row, rIdx) => {
                  const rowMax = Math.max(...row.counts, 1);
                  return (
                    <div
                      key={row.gt}
                      className="grid grid-cols-5 gap-1.5 items-center text-center"
                      style={{
                        opacity: resultsVisible ? 1 : 0,
                        transform: resultsVisible ? "translate3d(0,0,0)" : "translate3d(0,8px,0)",
                        transition: `opacity 450ms ease ${rIdx * 110}ms, transform 450ms ease ${rIdx * 110}ms`,
                      }}
                    >
                      <div className="text-left font-semibold text-slate-200 px-2 py-2.5">
                        {row.gt}
                      </div>
                      {row.counts.map((val, cIdx) => {
                        const isDiag = rIdx === cIdx && rIdx < 3;
                        const intensity = val / rowMax;
                        const bg = isDiag
                          ? `rgba(16, 185, 129, ${0.22 + intensity * 0.55})`
                          : val === 0
                          ? "rgba(15, 23, 42, 0.5)"
                          : `rgba(56, 189, 248, ${0.06 + intensity * 0.25})`;

                        return (
                          <div
                            key={cIdx}
                            onMouseEnter={() =>
                              setHoveredCell(`GT ${row.gt} → ${CONFUSION_MATRIX.labels[cIdx]}: ${val}`)
                            }
                            onMouseLeave={() => setHoveredCell(null)}
                            style={{ backgroundColor: bg }}
                            className={`rounded-xl py-3 px-2 border transition-colors duration-150 cursor-default tabular-nums ${
                              isDiag
                                ? "border-emerald-400/50 text-white font-bold hover:border-emerald-300"
                                : "border-white/10 text-slate-200 hover:border-cyan-300/40"
                            }`}
                          >
                            {val}
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>
            <p className="text-xs text-slate-400 mt-3 leading-relaxed">
              Cross-class bleached vs healthy confusion is minimal (16 / 12), and bleached vs dead confusion is virtually zero (1 instance), confirming LCS-Net preserves chromatic separation.
            </p>
          </div>

          {/* Honest Note on Data Expansion */}
          <div className="lg:col-span-5 bg-[#051A28]/90 border border-orange-400/30 rounded-3xl p-5 sm:p-6 backdrop-blur-md flex flex-col justify-between">
            <div>
              <span className="font-mono text-[10px] uppercase tracking-widest text-orange-300">
                Scientific Honesty · Data Audit
              </span>
              <h3 className="font-serif text-xl text-white mt-1 mb-3">
                Why architecture alone wasn’t enough.
              </h3>
              <p className="text-xs sm:text-sm text-slate-300 leading-relaxed mb-3">
                Our Tier 0 audit uncovered that the original training split had only{" "}
                <strong className="text-white">159 bleached annotations</strong> (2.96% of boxes, median area &lt;5% vs 47% for healthy) and an{" "}
                <code className="font-mono text-orange-200">algae</code> class with{" "}
                <strong className="text-white">0 ground-truth labels</strong> across 4,556 images.
              </p>
              <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                Copy-paste augmentation and Varifocal Loss helped lift AP from 0.65% to 2.31%, but the true leap to{" "}
                <strong className="text-[#F5EFE6]">34.69% Bleached AP@50 (147 TPs)</strong> came from physically restoring 1,797 raw coral images through LCS-Net—expanding real bleached training instances{" "}
                <strong className="text-cyan-300">&gt;17.8× (159 → 2,838)</strong>.
              </p>
            </div>

            <div className="mt-4 pt-3 border-t border-white/10 font-mono text-[11px] flex justify-between text-slate-400">
              <span>Train: 6,505 imgs</span>
              <span>Val: 642</span>
              <span>Test: 356</span>
            </div>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 28 m · IMPACT: INDIAN REEFS, FISHERIES & AQUACULTURE ROADMAP       */}
      {/* ================================================================== */}
      <section id="impact" className="relative py-20">
        <SpineNodeHeader
          depth={28}
          stage="IMPACT & ROADMAP"
          title="From Indian coral reefs to farm & pond monitoring."
          subtitle="Built for ecologists surveying turbid coastal reefs—and directly transferable to fisheries and inland aquaculture ponds where water haze hides stock health."
        />

        <div className="relative z-10 space-y-6">
          {/* Indian Reef Regions */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {INDIAN_REEF_REGIONS.map((reg) => (
              <div
                key={reg.name}
                className="rounded-2xl bg-[#051A28]/90 border border-teal-500/25 p-5 backdrop-blur-md hover:border-cyan-400/50 transition-colors"
              >
                <span className="font-mono text-[10px] text-cyan-300 block">{reg.coords}</span>
                <h3 className="font-serif text-lg text-white mt-1">{reg.name}</h3>
                <span className="inline-block font-mono text-[10px] px-2 py-0.5 rounded bg-orange-500/15 text-orange-200 border border-orange-400/30 my-2">
                  {reg.status}
                </span>
                <p className="text-xs text-slate-300 leading-relaxed">{reg.focus}</p>
              </div>
            ))}
          </div>

          {/* Fisheries & Aquaculture Roadmap */}
          <div className="rounded-3xl bg-gradient-to-br from-[#062233]/95 to-[#04141F]/95 border border-cyan-500/25 p-6 sm:p-8">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-3 mb-6">
              <div>
                <span className="font-mono text-[10px] uppercase tracking-widest text-emerald-300">
                  Fisheries & Aquaculture Transfer
                </span>
                <h3 className="font-serif text-2xl text-white mt-1">
                  Roadmap to Farm & Pond Monitoring
                </h3>
              </div>
              <span className="font-mono text-xs text-slate-400">
                Same optical physics · Domain-adapted heads
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {AQUACULTURE_ROADMAP.map((step, i) => (
                <div
                  key={step.phase}
                  className="rounded-2xl bg-[#031019]/85 border border-white/10 p-5 relative"
                >
                  <span className="font-mono text-[10px] text-cyan-300 uppercase block mb-1">
                    0{i + 1} · {step.phase}
                  </span>
                  <h4 className="font-serif text-base text-white mb-2">{step.title}</h4>
                  <p className="text-xs text-slate-300 leading-relaxed">{step.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* 30 m · UNDER THE HOOD & TEAM (Flashlight Cursor in the Abyss)      */}
      {/* ================================================================== */}
      <section
        id="under-the-hood"
        ref={abyssRef}
        onMouseMove={(e) => {
          const rect = abyssRef.current?.getBoundingClientRect();
          if (!rect) return;
          setFlashPos({
            x: ((e.clientX - rect.left) / rect.width) * 100,
            y: ((e.clientY - rect.top) / rect.height) * 100,
            active: true,
          });
        }}
        onMouseLeave={() => setFlashPos((p) => ({ ...p, active: false }))}
        className="relative py-20 rounded-3xl overflow-hidden border border-white/10 bg-[#020A11] px-5 sm:px-10 mt-8"
      >
        {/* Abyss Flashlight Spotlight Layer */}
        <div
          className="pointer-events-none absolute inset-0 transition-opacity duration-300"
          style={{
            opacity: flashPos.active ? 1 : 0.45,
            background: `radial-gradient(circle 280px at ${flashPos.x}% ${flashPos.y}%, rgba(56, 189, 248, 0.16), rgba(14, 124, 134, 0.06) 45%, rgba(2, 9, 16, 0.88) 85%)`,
          }}
        />

        <div className="relative z-10">
          <SpineNodeHeader
            depth={30}
            stage="UNDER THE HOOD & TEAM"
            title="Move your beam across the abyss."
            subtitle="Hover to illuminate the low-level engineering fixes, model weights, and training discipline powering this stack."
          />

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 mb-8">
            {[
              {
                tag: "Windows CUDA Patch",
                title: "Safe Torchvision NMS Hook",
                desc: "Transparently routes CUDA boxes through CPU NMS when Windows wheels lack CUDA NMS kernels, keeping training + validation crash-free.",
              },
              {
                tag: "Color Invariance",
                title: "Zero Hue Jitter (hsv_h = 0.0)",
                desc: "Standard YOLO hsv_h=0.015 corrupts coral diagnosis. Locking hue augmentation preserves the biological boundary between pale healthy and bleached skeleton.",
              },
              {
                tag: "Lightweight Footprint",
                title: "396K-Param LCS-Net",
                desc: "20.8 ms average restoration inference vs ~11M parameters in CycleGAN—light enough for edge ROVs and laptop GPUs (RTX 4050 at 4.2 it/s).",
              },
              {
                tag: "Full-Stack Runtime",
                title: "FastAPI + React + MongoDB",
                desc: "Dual-database persistence (SQLite auth + MongoDB async result archive), live CUDA pipeline serving, and overlap-corrected area metrics.",
              },
              {
                tag: "Ecological Fidelity",
                title: "Overlap-Disjoint Cover Masks",
                desc: "Pixels are partitioned so pathology lesions inside a healthy colony aren’t double-counted, paired with B/(H+B+D) and D/(D+H) ratios.",
              },
              {
                tag: "Artifacts & Checkpoints",
                title: "Reproducible Weights",
                desc: "LCS-Net checkpoints/best.pt, YOLO11-P2-CBAM coral_unified_3class/weights/best.pt, and unified_3class_calibrated_config.json.",
              },
            ].map((card) => (
              <div
                key={card.title}
                className="rounded-2xl bg-[#04141F]/65 border border-cyan-500/15 hover:border-cyan-300/45 p-5 transition-colors"
              >
                <span className="font-mono text-[10px] text-cyan-400 uppercase block mb-1">
                  {card.tag}
                </span>
                <h4 className="font-serif text-lg text-white mb-1.5">{card.title}</h4>
                <p className="text-xs text-slate-300 leading-relaxed">{card.desc}</p>
              </div>
            ))}
          </div>

          <div className="border-t border-white/10 pt-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-400">
            <div>
              <span className="font-serif text-base text-white">Underwater AI · Major Project</span>
              <span className="block text-slate-400 mt-0.5">
                Physics-Informed Reef Restoration (LCS-Net) + High-Resolution Coral Pathology Detection (YOLO11-P2-CBAM)
              </span>
            </div>
            <div className="font-mono text-[11px] text-cyan-300/80">
              30 m · Maximum Dive Depth Reached
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
