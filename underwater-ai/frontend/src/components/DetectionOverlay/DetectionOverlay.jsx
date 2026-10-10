import { useEffect, useRef } from "react";

const CLASS_COLORS = {
  healthy_coral:  "#22c55e", // Living healthy coral: Green
  bleached_coral: "#eab308", // Thermal bleaching: Amber / Yellow
  dead_coral:     "#ef4444", // Dead rubble skeleton: Red
  healthy:        "#22c55e",
  bleached:       "#eab308",
  dead:           "#ef4444",
};

export default function DetectionOverlay({ imageUrl, detections, width = 640, height = 480 }) {
  const canvasRef = useRef();

  useEffect(() => {
    if (!imageUrl || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.drawImage(img, 0, 0);

      detections?.forEach(({ class: cls, confidence, bbox_pixels, bbox }) => {
        const box = bbox_pixels || bbox;
        if (!box) return;
        const [x1, y1, x2, y2] = box;
        const color = CLASS_COLORS[cls?.toLowerCase()] || "#FFFFFF";

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${cls} ${(confidence * 100).toFixed(0)}%`;
        ctx.font = "bold 14px sans-serif";
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = color;
        ctx.fillRect(x1, y1 - 22, tw + 8, 22);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, x1 + 4, y1 - 5);
      });
    };
    img.src = imageUrl;
  }, [imageUrl, detections]);

  return (
    <div className="relative w-full overflow-hidden rounded-xl border border-gray-200">
      <canvas ref={canvasRef} className="w-full h-auto" />
      {detections?.length === 0 && (
        <div className="absolute inset-0 flex items-center justify-center bg-black/30 text-white text-sm rounded-xl">
          No objects detected
        </div>
      )}
    </div>
  );
}