import { AlertTriangle, EyeOff, Database, ArrowDown } from "lucide-react";

const EXISTING_STATS = [
  {
    value: "0.65%",
    label: "Baseline Bleached AP@50",
    detail: "0 / 24 true positives detected in standard YOLOv11n",
    accent: "text-orange-300",
    border: "border-orange-400/30",
  },
  {
    value: "145",
    label: "Background False Alarms",
    detail: "Bare rock, sand & murky water misclassified as coral",
    accent: "text-rose-300",
    border: "border-rose-400/30",
  },
  {
    value: "16.99 dB",
    label: "Raw Underwater PSNR",
    detail: "SSIM 0.765 · UCIQE 21.28 due to red-light loss",
    accent: "text-cyan-300",
    border: "border-cyan-400/30",
  },
  {
    value: "< 5%",
    label: "Bleached Median Box Area",
    detail: "vs 47% for healthy colonies · only 159 (2.96%) raw labels",
    accent: "text-[#F5EFE6]",
    border: "border-[#F5EFE6]/30",
  },
];

const EVIDENCE_CARDS = [
  {
    img: "/samples/sample_1_bleach_reveal_original.jpg",
    badge: "Failure 01 · Haze Blindness",
    stat: "Raw: 1 box → Restored: 5 boxes",
    title: "Bleached colonies hidden inside backscatter",
    caption:
      "Blue-green veiling glare washes out white calcium-carbonate lesions. Without optical dehazing, standard detectors miss active bleaching events.",
  },
  {
    img: "/samples/sample_3_healthy_recover_original.jpg",
    badge: "Failure 02 · Colour Shift",
    stat: "Healthy coral mislabeled as Dead",
    title: "Red attenuation mimics dead skeleton",
    caption:
      "With red wavelengths absorbed in the first 3–5 metres, living coral pigment shifts toward dull ash-brown, triggering false mortality alerts.",
  },
  {
    img: "/samples/sample_2_early_bleach_restored.jpg",
    badge: "Failure 03 · Scale & Imbalance",
    stat: "Median lesion < 5% of frame",
    title: "Tiny early-bleaching patches vanish in P3",
    caption:
      "Early thermal bleaching starts as sub-16 px edge lesions on large healthy mounds—blurred out by standard stride-8 YOLO heads.",
  },
];

export default function ProblemStatementSection({ onEnterPipeline }) {
  return (
    <section
      id="problem-statement"
      className="relative z-10 pt-24 pb-10 px-4 sm:px-6 lg:px-8 max-w-[1520px] mx-auto"
    >
      {/* Opening Documentary Header */}
      <div className="max-w-4xl mb-8">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-500/15 border border-orange-400/35 text-orange-200 text-xs font-mono mb-3">
          <AlertTriangle className="w-3.5 h-3.5 text-orange-300" />
          0 m · THE PROBLEM STATEMENT & BASELINE EVIDENCE
        </div>
        <h1 className="font-serif text-3xl sm:text-5xl lg:text-[52px] font-semibold text-white tracking-tight leading-[1.1]">
          Underwater vision fails right where coral diagnosis begins.
        </h1>
        <p className="text-slate-300 text-sm sm:text-base mt-3.5 leading-relaxed max-w-3xl">
          Marine ecologists rely on diver and ROV imagery to track reef bleaching and mortality, but water steals red wavelengths within{" "}
          <span className="text-cyan-300 font-medium">3–5 metres</span> and scatters light into blue-green haze.
          Existing object detectors trained on degraded images either hallucinate coral on bare rock or completely miss small bleaching lesions—while popular GAN enhancers fabricate fake colour and texture where{" "}
          <span className="text-[#F5EFE6] font-medium">true colour is the biological diagnostic signal</span>.
        </p>
      </div>

      {/* Main Split: Existing Baseline Problem Statistics + Core Gaps | Supporting Visual Evidence */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left: Existing Statistics & 3 Core Bottlenecks */}
        <div className="lg:col-span-5 flex flex-col justify-between gap-4">
          {/* 2x2 Baseline Statistics */}
          <div className="grid grid-cols-2 gap-3">
            {EXISTING_STATS.map((st) => (
              <div
                key={st.label}
                className={`rounded-2xl bg-[#051A28]/85 border ${st.border} p-4 backdrop-blur-md`}
              >
                <div className={`font-mono text-2xl sm:text-3xl font-bold ${st.accent}`}>
                  {st.value}
                </div>
                <div className="text-xs font-semibold text-white mt-1">{st.label}</div>
                <div className="text-[11px] text-slate-400 mt-1 leading-snug">{st.detail}</div>
              </div>
            ))}
          </div>

          {/* 3 Technical Gaps Summary */}
          <div className="rounded-2xl bg-[#051A28]/85 border border-white/10 p-5 backdrop-blur-md space-y-3.5 flex-1">
            <span className="font-mono text-[10px] uppercase tracking-widest text-cyan-400 block">
              Why Existing Pipelines Collapse
            </span>

            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-400/30 flex items-center justify-center flex-shrink-0 text-cyan-300 mt-0.5">
                <EyeOff className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-white">1. Optical Distortion & GAN Artifacts</h2>
                <p className="text-xs text-slate-300 leading-relaxed mt-0.5">
                  CycleGAN/adversarial enhancers (~11M params) risk inventing vivid hues on bleached coral, corrupting health metrics. Pure classical DCP drops PSNR to 15.51 dB.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-orange-500/15 border border-orange-400/30 flex items-center justify-center flex-shrink-0 text-orange-300 mt-0.5">
                <Database className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-white">2. Severe Class & Scale Imbalance</h2>
                <p className="text-xs text-slate-300 leading-relaxed mt-0.5">
                  Original training data held 3,312 healthy and 2,856 dead boxes vs only 159 bleached boxes (plus a phantom <code className="font-mono text-orange-200">algae</code> class with 0 labels).
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-emerald-500/15 border border-emerald-400/30 flex items-center justify-center flex-shrink-0 text-emerald-300 mt-0.5">
                <AlertTriangle className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-white">3. Count-Based Scoring Distorts Ecology</h2>
                <p className="text-xs text-slate-300 leading-relaxed mt-0.5">
                  Counting 1 large healthy colony and 1 tiny bleached patch equally (50% vs 50%) misrepresents actual benthic coral cover.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Right: 3 Supporting Evidence Images from Real Dataset */}
        <div className="lg:col-span-7 flex flex-col justify-between bg-[#051A28]/80 border border-cyan-500/20 rounded-3xl p-4 sm:p-5 backdrop-blur-md">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <span className="font-mono text-[10px] uppercase tracking-widest text-cyan-300 block">
                Visual Evidence from Project Dataset
              </span>
              <h2 className="font-serif text-xl text-white">
                Real failure modes observed before LCS-Net & Calibration
              </h2>
            </div>
            <button
              type="button"
              onClick={onEnterPipeline}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-400/15 hover:bg-cyan-400/25 border border-cyan-300/40 font-mono text-xs text-cyan-200 transition-colors"
            >
              <span>See Live Solution</span>
              <ArrowDown className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 flex-1">
            {EVIDENCE_CARDS.map((card) => (
              <div
                key={card.badge}
                className="rounded-2xl bg-[#031019]/90 border border-white/10 overflow-hidden flex flex-col"
              >
                <div className="relative aspect-[4/3] bg-[#020B12] overflow-hidden">
                  <img
                    src={card.img}
                    alt={card.title}
                    className="w-full h-full object-cover"
                  />
                  <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-[#04141F]/90 border border-orange-400/40 font-mono text-[10px] text-orange-200">
                    {card.badge}
                  </span>
                  <span className="absolute bottom-2 left-2 right-2 px-2 py-1 rounded bg-[#04141F]/85 border border-white/10 font-mono text-[10px] text-cyan-200 text-center">
                    {card.stat}
                  </span>
                </div>
                <div className="p-3.5 flex-1 flex flex-col justify-between">
                  <div>
                    <h3 className="font-serif text-base text-white leading-snug mb-1.5">
                      {card.title}
                    </h3>
                    <p className="text-xs text-slate-300 leading-relaxed">{card.caption}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Transition connector into the Live Pipeline */}
      <div className="flex flex-col items-center mt-8">
        <span className="font-mono text-[10px] tracking-widest uppercase text-cyan-400/75 mb-1.5">
          Our End-to-End Pipeline
        </span>
        <div className="w-px h-10 bg-gradient-to-b from-cyan-400/35 to-transparent" />
      </div>
    </section>
  );
}
