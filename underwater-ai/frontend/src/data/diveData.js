// Frontend data & real-time ecological calculator for "The Dive"

export const CLASS_META = {
  healthy_coral: {
    id: 0,
    label: "Healthy Coral",
    short: "Healthy",
    color: "#10B981", // living teal-green
    bgTint: "rgba(16, 185, 129, 0.14)",
    borderTint: "rgba(16, 185, 129, 0.45)",
    textClass: "text-emerald-300",
    defaultThreshold: 0.22,
  },
  bleached_coral: {
    id: 1,
    label: "Bleached Coral",
    short: "Bleached",
    color: "#F5EFE6", // bone-cream
    bgTint: "rgba(245, 239, 230, 0.13)",
    borderTint: "rgba(245, 239, 230, 0.55)",
    textClass: "text-[#F5EFE6]",
    defaultThreshold: 0.26,
  },
  dead_coral: {
    id: 2,
    label: "Dead Coral",
    short: "Dead",
    color: "#8D7B68", // ash-brown
    bgTint: "rgba(141, 123, 104, 0.18)",
    borderTint: "rgba(141, 123, 104, 0.55)",
    textClass: "text-[#C4B29D]",
    defaultThreshold: 0.56,
  },
};

export const DIVE_STAGES = [
  { id: "problem-statement", depth: 0, label: "Problem & Stats", short: "Surface · Problem" },
  { id: "hero", depth: 2, label: "Live Pipeline", short: "2m · Pipeline" },
  { id: "why-raw-fails", depth: 5, label: "Why Raw Fails", short: "5m · Colour Drain" },
  { id: "stage-lcsnet", depth: 10, label: "Stage 1 · LCS-Net", short: "10m · Restoration" },
  { id: "stage-yolo", depth: 16, label: "Stage 2 · YOLO11-P2", short: "16m · Detection" },
  { id: "stage-calibration", depth: 21, label: "Stage 3 · Calibration", short: "21m · Thresholds" },
  { id: "results", depth: 25, label: "Results & Matrix", short: "25m · Benchmarks" },
  { id: "impact", depth: 28, label: "Impact & Roadmap", short: "28m · Reef to Farm" },
  { id: "under-the-hood", depth: 30, label: "Under the Hood", short: "30m · Abyss & Team" },
];

export const LCSNET_BENCHMARKS = [
  { method: "Raw Degraded Input", psnr: "16.99", ssim: "0.7646", mse: "0.0296", mae: "0.1258", uciqe: "21.28", highlight: false },
  { method: "Traditional DCP (Physics Only)", psnr: "15.51", ssim: "0.7644", mse: "0.0399", mae: "0.1473", uciqe: "24.72", highlight: false },
  { method: "LCS-Net (Epoch 100)", psnr: "22.36", ssim: "0.9200", mse: "0.0079", mae: "0.0670", uciqe: "27.98", highlight: true },
  { method: "LCS-Net (Epoch 150)", psnr: "22.29", ssim: "0.9218", mse: "0.0081", mae: "0.0675", uciqe: "27.97", highlight: false },
  { method: "Ground Truth Reference", psnr: "∞", ssim: "1.0000", mse: "0.0000", mae: "0.0000", uciqe: "29.11", highlight: false },
];

export const TIER_JOURNEY = [
  {
    tier: "Baseline",
    title: "YOLOv11n on Restored Reefs",
    map50: "31.05%",
    bleachedAp: "0.65%",
    bleachedTp: "0 / 24",
    deadAp: "47.60%",
    healthyAp: "44.90%",
    note: "Severe support deficit: bleached coral had only 159 instances (2.96%) and median box area <5% vs 47% for healthy. 145 background false positives on bare rock.",
  },
  {
    tier: "Tier 1",
    title: "Edge-Feathered Copy-Paste & Zero Hue Shift",
    map50: "37.66%",
    bleachedAp: "0.66%",
    bleachedTp: "0 / 24",
    deadAp: "59.76%",
    healthyAp: "52.56%",
    note: "Removed phantom 'algae' class (0 GT annotations), locked hsv_h=0.0 to preserve diagnostic pigment, and synthesized 750 feathered crops (159 → 1,661 bleached instances). Peak mAP reached 38.85%.",
  },
  {
    tier: "Tier 2",
    title: "415 Substrate Negatives & Varifocal Loss",
    map50: "34.89%",
    bleachedAp: "1.59%",
    bleachedTp: "2 / 24",
    deadAp: "55.85%",
    healthyAp: "47.20%",
    note: "Mined 415 bare-substrate empty images, slashing background false positives by 41.4% (145 → 85). Inverse-frequency Varifocal Loss unlocked the first verified bleached TPs.",
  },
  {
    tier: "Tier 3 & 4",
    title: "YOLO11-P2-CBAM (Stride 4 + Attention)",
    map50: "32.80%",
    bleachedAp: "2.31%",
    bleachedTp: "4 / 24",
    deadAp: "52.10%",
    healthyAp: "43.40%",
    note: "Extended the pyramid to P2/4 (160×160, 34,000 anchors vs 8,400) with CBAM channel + spatial attention so tiny <16px bleached lesions are no longer blurred before detection.",
  },
  {
    tier: "Unified Final",
    title: "Real Data Expansion + Calibrated Thresholds",
    map50: "46.37%",
    bleachedAp: "34.69%",
    bleachedTp: "147 / 308",
    deadAp: "59.40%",
    healthyAp: "45.02%",
    note: "Physically normalized 1,797 raw images via LCS-Net (2,838 real bleached train boxes, >17.8× expansion) and calibrated per-class thresholds [0.22, 0.26, 0.56].",
  },
];

export const CALIBRATION_DATA = [
  {
    cls: "Healthy Coral",
    key: "healthy_coral",
    defaultT: "0.25",
    calibratedT: "0.22",
    precBefore: "43.2%",
    precAfter: "38.7%",
    recBefore: "35.5%",
    recAfter: "40.5%",
    f1Before: "39.0%",
    f1After: "39.6%",
    delta: "+15 True Positives",
  },
  {
    cls: "Bleached Coral",
    key: "bleached_coral",
    defaultT: "0.25",
    calibratedT: "0.26",
    precBefore: "30.8%",
    precAfter: "32.0%",
    recBefore: "42.5%",
    recAfter: "40.6%",
    f1Before: "35.7%",
    f1After: "35.8%",
    delta: "Balanced Sensitivity",
  },
  {
    cls: "Dead Coral",
    key: "dead_coral",
    defaultT: "0.25",
    calibratedT: "0.56",
    precBefore: "30.6%",
    precAfter: "61.8%",
    recBefore: "72.7%",
    recAfter: "63.6%",
    f1Before: "43.0%",
    f1After: "62.7%",
    delta: "+19.7% F1 Boost",
    featured: true,
  },
];

// Official test split confusion matrix (356 unseen images, 670 GT boxes)
export const CONFUSION_MATRIX = {
  labels: ["Healthy", "Bleached", "Dead", "Background"],
  rows: [
    { gt: "Healthy", counts: [102, 12, 15, 199] },
    { gt: "Bleached", counts: [16, 147, 1, 312] },
    { gt: "Dead", counts: [31, 2, 41, 100] },
    { gt: "Background", counts: [147, 147, 9, 0] },
  ],
};

export const INDIAN_REEF_REGIONS = [
  {
    name: "Gulf of Mannar",
    coords: "8.8° N, 78.2° E · Tamil Nadu",
    status: "High Thermal Vulnerability",
    focus: "21 coral islands near coastal runoff & shallow sea-surface temperature spikes; continuous turbidity + bleaching surveillance.",
  },
  {
    name: "Lakshadweep Atolls",
    coords: "10.5° N, 72.6° E · Arabian Sea",
    status: "El Niño Bleaching Corridor",
    focus: "Clear-to-lagoon reefs experiencing recurrent mass bleaching; early detection of <5% white lesions preserves reef resilience.",
  },
  {
    name: "Andaman & Nicobar",
    coords: "11.7° N, 92.7° E · Bay of Bengal",
    status: "High Biodiversity Sanctuary",
    focus: "Multi-depth fringing reefs from 2 m to 25 m where red-channel attenuation obscures coral pathology without physics restoration.",
  },
  {
    name: "Gulf of Kutch",
    coords: "22.6° N, 69.5° E · Gujarat",
    status: "Extreme Sediment & Turbidity",
    focus: "High suspended particulate load makes raw frames unusable; DCP + LCS-Net strips veiling backscatter for automated transect scoring.",
  },
];

export const AQUACULTURE_ROADMAP = [
  {
    phase: "Now · Coral Reefs",
    title: "Diver / ROV Benthic Diagnostics",
    detail: "Physics-guided restoration + 3-class pathology cover scoring across shallow and deep reef transects.",
  },
  {
    phase: "Next · Mariculture Cages",
    title: "Offshore Finfish & Seaweed Monitoring",
    detail: "Same DCP + LCCM turbidity removal enables automated net-fouling inspection and biomass sizing in coastal waters.",
  },
  {
    phase: "Target · Inland Farms & Ponds",
    title: "Shrimp & Freshwater Pond Health",
    detail: "Plain-language farm-style summary cards translate turbidity, algal bloom colour shift, and benthic substrate stress into daily pond actions.",
  },
];

/**
 * Filter candidate detections by live thresholds and compute real-time area-weighted
 * cover %, ecological ratios, health score, and spatial plain-language verdict.
 */
export function computeLiveHealth(candidates = [], thresholds = { healthy_coral: 0.22, bleached_coral: 0.26, dead_coral: 0.56 }, imageShape = [640, 640]) {
  const filtered = (candidates || []).filter((d) => {
    const th = thresholds[d.class] ?? 0.25;
    return d.confidence >= th;
  });

  const H = Math.max(1, Math.round(imageShape?.[0] || 640));
  const W = Math.max(1, Math.round(imageShape?.[1] || 640));

  // Downsample mask computation to max 160x160 grid for instant 60fps drag responsiveness
  const scale = Math.min(1, 160 / Math.max(H, W));
  const gH = Math.max(16, Math.round(H * scale));
  const gW = Math.max(16, Math.round(W * scale));
  const totalGridPx = gH * gW;

  // 0 = none, 1 = healthy, 2 = bleached, 3 = dead (pathology priority: dead > bleached > healthy)
  const grid = new Uint8Array(totalGridPx);
  const counts = { healthy_coral: 0, bleached_coral: 0, dead_coral: 0 };

  const bleachedCenters = [];
  const deadCenters = [];

  for (const d of filtered) {
    const cls = d.class;
    if (counts[cls] !== undefined) counts[cls] += 1;
    const priority = cls === "dead_coral" ? 3 : cls === "bleached_coral" ? 2 : 1;

    const [bx1, by1, bx2, by2] = d.bbox || [0, 0, 0, 0];
    const x1 = Math.max(0, Math.min(gW, Math.floor(bx1 * scale)));
    const y1 = Math.max(0, Math.min(gH, Math.floor(by1 * scale)));
    const x2 = Math.max(0, Math.min(gW, Math.ceil(bx2 * scale)));
    const y2 = Math.max(0, Math.min(gH, Math.ceil(by2 * scale)));

    const cx = ((bx1 + bx2) / 2) / W;
    const cy = ((by1 + by2) / 2) / H;
    if (cls === "bleached_coral") bleachedCenters.push([cx, cy]);
    if (cls === "dead_coral") deadCenters.push([cx, cy]);

    for (let y = y1; y < y2; y++) {
      const rowOffset = y * gW;
      for (let x = x1; x < x2; x++) {
        if (priority > grid[rowOffset + x]) {
          grid[rowOffset + x] = priority;
        }
      }
    }
  }

  let aH = 0, aB = 0, aD = 0;
  for (let i = 0; i < totalGridPx; i++) {
    if (grid[i] === 1) aH++;
    else if (grid[i] === 2) aB++;
    else if (grid[i] === 3) aD++;
  }
  const aTot = aH + aB + aD;

  const healthyPct = +( (aH / totalGridPx) * 100 ).toFixed(1);
  const bleachedPct = +( (aB / totalGridPx) * 100 ).toFixed(1);
  const deadPct = +( (aD / totalGridPx) * 100 ).toFixed(1);
  const totalCoverPct = +( (aTot / totalGridPx) * 100 ).toFixed(1);

  const hCnt = counts.healthy_coral;
  const bCnt = counts.bleached_coral;
  const dCnt = counts.dead_coral;
  const totCnt = hCnt + bCnt + dCnt;

  const bleachingPrevalence = totCnt > 0 ? +((bCnt / totCnt) * 100).toFixed(1) : 0;
  const deadToLive = (dCnt + hCnt) > 0 ? +((dCnt / (dCnt + hCnt)) * 100).toFixed(1) : 0;
  const stressFraction = totCnt > 0 ? +(((bCnt + dCnt) / totCnt) * 100).toFixed(1) : 0;

  let healthScore = 50.0;
  if (aTot > 0) {
    const rawScore = (aH / aTot) * 100 + (aB / aTot) * 35 - (aD / aTot) * 25;
    healthScore = +Math.max(0, Math.min(100, rawScore)).toFixed(1);
  }

  const quadrantName = (pts) => {
    if (!pts.length) return "reef margin";
    const avgX = pts.reduce((s, p) => s + p[0], 0) / pts.length;
    const avgY = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    const ns = avgY < 0.38 ? "north" : avgY > 0.62 ? "south" : "central";
    const ew = avgX < 0.38 ? "west" : avgX > 0.62 ? "east" : "";
    if (ns === "central" && !ew) return "central patch";
    if (ns === "central" && ew) return `${ew}ern edge`;
    if (!ew) return `${ns}ern sector`;
    return `${ns}-${ew} patch`;
  };

  let verdict = "No coral colonies above active thresholds — lower dials or switch frame.";
  let statusColor = "#94A3B8";
  if (totCnt > 0) {
    const relB = aTot > 0 ? (aB / aTot) * 100 : 0;
    const relD = aTot > 0 ? (aD / aTot) * 100 : 0;

    if (relB >= 30 || (bCnt >= 2 && bleachingPrevalence >= 30)) {
      verdict = `Active thermal bleaching concentrated in the ${quadrantName(bleachedCenters)} — urgent shade/monitoring advised.`;
      statusColor = "#F5EFE6";
    } else if (relD >= 35 || deadToLive >= 45) {
      verdict = `Significant dead rubble footprint in the ${quadrantName(deadCenters)} — substrate stabilization recommended.`;
      statusColor = "#8D7B68";
    } else if (bCnt > 0) {
      verdict = `Early bleaching risk in the ${quadrantName(bleachedCenters)}; living canopy remains largely intact.`;
      statusColor = "#F97316";
    } else if (dCnt > 0) {
      verdict = `Healthy living coral dominant with isolated dead rubble in the ${quadrantName(deadCenters)}.`;
      statusColor = "#10B981";
    } else {
      verdict = "Thriving living coral canopy with zero detected thermal stress or rubble.";
      statusColor = "#10B981";
    }
  }

  return {
    filtered,
    counts,
    totalCount: totCnt,
    cover: {
      healthy: healthyPct,
      bleached: bleachedPct,
      dead: deadPct,
      total: totalCoverPct,
    },
    bleachingPrevalence,
    deadToLive,
    stressFraction,
    healthScore,
    verdict,
    statusColor,
  };
}
