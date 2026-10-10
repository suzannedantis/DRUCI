// frontend/src/components/SplitView/SplitView.jsx
import { useState, useRef, useCallback } from "react";

export default function SplitView({ originalUrl, restoredUrl, annotatedUrl }) {
  const [mode, setMode] = useState("restored"); // "restored" | "annotated"
  const [sliderPos, setSliderPos] = useState(50);
  const containerRef = useRef(null);

  const handleStartDrag = useCallback((startEvent) => {
    startEvent.preventDefault();

    const handleMove = (ev) => {
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
      if (clientX === undefined) return;

      const newPos = ((clientX - rect.left) / rect.width) * 100;
      setSliderPos(Math.max(2, Math.min(98, newPos)));
    };

    const handleStop = () => {
      window.removeEventListener("mousemove", handleMove);
      window.removeEventListener("mouseup", handleStop);
      window.removeEventListener("touchmove", handleMove);
      window.removeEventListener("touchend", handleStop);
    };

    window.addEventListener("mousemove", handleMove);
    window.addEventListener("mouseup", handleStop);
    window.addEventListener("touchmove", handleMove);
    window.addEventListener("touchend", handleStop);
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative w-full h-96 overflow-hidden rounded-xl border border-gray-200 select-none shadow-inner"
    >
      {/* Original image (left side) */}
      <img
        src={originalUrl}
        alt="Original Underwater Scene"
        draggable={false}
        className="absolute inset-0 w-full h-full object-cover pointer-events-none"
      />

      {/* Restored or annotated image (right side, clipped) */}
      <div
        className="absolute inset-0 overflow-hidden pointer-events-none"
        style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
      >
        <img
          src={mode === "restored" ? restoredUrl : annotatedUrl}
          alt={mode === "restored" ? "LCS-Net Restored" : "YOLO Diagnostic"}
          draggable={false}
          className="absolute inset-0 w-full h-full object-cover"
        />
      </div>

      {/* Slider divider line & handle */}
      <div
        className="absolute top-0 bottom-0 w-1 bg-white shadow-2xl cursor-ew-resize z-20"
        style={{ left: `${sliderPos}%` }}
        onMouseDown={handleStartDrag}
        onTouchStart={handleStartDrag}
      >
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 bg-white text-gray-700 rounded-full shadow-lg border border-gray-300 flex items-center justify-center font-bold text-sm select-none hover:scale-110 active:scale-95 transition-transform">
          ⇔
        </div>
      </div>

      {/* Corner Labels */}
      <span className="absolute top-3 left-3 bg-black/60 backdrop-blur-sm text-white text-xs font-semibold px-2.5 py-1 rounded-md shadow z-10 pointer-events-none">
        Original Underwater
      </span>
      <span className="absolute top-3 right-3 bg-blue-600/80 backdrop-blur-sm text-white text-xs font-semibold px-2.5 py-1 rounded-md shadow z-10 pointer-events-none">
        {mode === "restored" ? "LCS-Net Restored" : "Health Diagnostics"}
      </span>

      {/* Mode toggle pills */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex gap-2 bg-black/50 backdrop-blur-md p-1 rounded-full shadow-lg z-30">
        <button
          type="button"
          onClick={() => setMode("restored")}
          className={`text-xs px-3 py-1 rounded-full font-medium transition-colors ${
            mode === "restored"
              ? "bg-blue-600 text-white shadow-sm"
              : "text-gray-200 hover:text-white"
          }`}
        >
          ✨ LCS-Net Enhanced
        </button>
        <button
          type="button"
          onClick={() => setMode("annotated")}
          className={`text-xs px-3 py-1 rounded-full font-medium transition-colors ${
            mode === "annotated"
              ? "bg-blue-600 text-white shadow-sm"
              : "text-gray-200 hover:text-white"
          }`}
        >
          🎯 YOLO Diagnostic
        </button>
      </div>
    </div>
  );
}