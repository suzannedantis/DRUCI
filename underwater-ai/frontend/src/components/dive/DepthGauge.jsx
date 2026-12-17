import { DIVE_STAGES } from "../../data/diveData";

export default function DepthGauge({ activeStageId, scrollProgress, onJump }) {
  const currentMetres = Math.round(scrollProgress * 30);

  return (
    <aside
      aria-label="Dive Depth & Pipeline Stage Gauge"
      className="fixed right-3 lg:right-6 top-1/2 -translate-y-1/2 z-40 hidden md:flex flex-col items-end gap-2 select-none"
    >
      {/* Live depth badge */}
      <div className="px-2.5 py-1 rounded-full bg-[#04141F]/85 border border-cyan-400/25 backdrop-blur-md shadow-lg mb-1">
        <span className="font-mono text-[11px] tracking-wider text-cyan-300">
          {String(currentMetres).padStart(2, "0")} m
        </span>
        <span className="text-[10px] text-slate-400 ml-1">/ 30 m</span>
      </div>

      {/* Vertical gauge rail */}
      <div className="relative bg-[#04141F]/75 border border-cyan-500/20 backdrop-blur-md rounded-2xl py-3 px-2.5 shadow-2xl">
        {/* Progress fill track */}
        <div className="absolute right-[13px] top-4 bottom-4 w-[2px] bg-slate-700/60 rounded-full overflow-hidden">
          <div
            className="w-full bg-gradient-to-b from-cyan-400 via-[#0E7C86] to-orange-400 transition-all duration-200"
            style={{ height: `${Math.min(100, Math.max(4, scrollProgress * 100))}%` }}
          />
        </div>

        <ul className="space-y-2.5 relative">
          {DIVE_STAGES.map((stage) => {
            const isActive = activeStageId === stage.id;
            return (
              <li key={stage.id}>
                <button
                  type="button"
                  onClick={() => onJump(stage.id)}
                  className="group flex items-center gap-2.5 text-right w-full justify-end focus:outline-none"
                  title={`Dive to ${stage.label} (${stage.depth}m)`}
                >
                  <span
                    className={`text-[11px] transition-all duration-200 ${
                      isActive
                        ? "text-cyan-200 font-semibold opacity-100 translate-x-0"
                        : "text-slate-400 opacity-65 group-hover:opacity-100 group-hover:text-cyan-100"
                    }`}
                  >
                    <span className="font-mono text-[10px] text-teal-400 mr-1.5">
                      {stage.depth}m
                    </span>
                    {stage.label}
                  </span>
                  <span
                    className={`w-2.5 h-2.5 rounded-full border transition-all duration-200 flex-shrink-0 ${
                      isActive
                        ? "bg-cyan-300 border-white scale-125 shadow-[0_0_10px_rgba(56,189,248,0.9)]"
                        : "bg-[#04141F] border-cyan-500/50 group-hover:border-cyan-300"
                    }`}
                  />
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </aside>
  );
}
