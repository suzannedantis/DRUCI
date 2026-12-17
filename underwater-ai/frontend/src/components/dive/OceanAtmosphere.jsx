import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

// Lightweight WebGL procedural underwater caustics canvas
function CausticsSurfaceLayer({ scrollProgress, reducedMotion }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || reducedMotion) return;

    const gl = canvas.getContext("webgl", { alpha: true, antialias: false });
    if (!gl) return;

    const vsSource = `
      attribute vec2 a_pos;
      varying vec2 v_uv;
      void main() {
        v_uv = a_pos * 0.5 + 0.5;
        gl_Position = vec4(a_pos, 0.0, 1.0);
      }
    `;
    const fsSource = `
      precision mediump float;
      varying vec2 v_uv;
      uniform float u_time;
      uniform vec2 u_res;

      // Procedural dual-layer caustic wave interference
      float caustic(vec2 uv, float t) {
        vec2 p = mod(uv * 6.2831853, 6.2831853) - 250.0;
        vec2 i = p;
        float c = 1.0;
        float inten = 0.005;
        for (int n = 0; n < 4; n++) {
          float nt = t * (1.0 - (3.5 / float(n + 1)));
          i = p + vec2(cos(nt - i.x) + sin(nt + i.y), sin(nt - i.y) + cos(nt + i.x));
          c += 1.0 / length(vec2(p.x / (sin(i.x + nt) / inten), p.y / (cos(i.y + nt) / inten)));
        }
        c /= 4.0;
        c = 1.17 - pow(c, 1.4);
        return pow(abs(c), 8.0);
      }

      void main() {
        vec2 uv = v_uv;
        uv.x *= u_res.x / max(1.0, u_res.y);
        float c = caustic(uv * 0.85, u_time * 0.35);
        float fadeTop = smoothstep(1.0, 0.15, v_uv.y);
        vec3 col = vec3(0.22, 0.78, 0.92) * c * 0.55 * fadeTop;
        gl_FragColor = vec4(col, clamp(c * 0.38 * fadeTop, 0.0, 0.45));
      }
    `;

    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSource));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSource));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uTime = gl.getUniformLocation(prog, "u_time");
    const uRes = gl.getUniformLocation(prog, "u_res");

    const resize = () => {
      canvas.width = Math.min(window.innerWidth, 960);
      canvas.height = Math.min(window.innerHeight * 0.65, 520);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(uRes, canvas.width, canvas.height);
    };
    resize();
    window.addEventListener("resize", resize);

    let rafId;
    const start = performance.now();
    const render = (now) => {
      gl.uniform1f(uTime, (now - start) / 1000);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      rafId = requestAnimationFrame(render);
    };
    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, [reducedMotion]);

  // Caustics are strongest near surface (0m) and fade out by ~40% dive depth
  const opacity = Math.max(0, 1 - scrollProgress * 2.5);

  return (
    <canvas
      ref={canvasRef}
      style={{ opacity }}
      className="fixed top-0 left-0 w-full h-[65vh] pointer-events-none z-0 mix-blend-screen transition-opacity duration-300"
    />
  );
}

// Small school of fish that drifts past and avoids cursor
function FishSchool({ reducedMotion, scrollProgress }) {
  const containerRef = useRef(null);
  const mouseRef = useRef({ x: -9999, y: -9999 });
  const fishStateRef = useRef(
    Array.from({ length: 9 }, (_, i) => ({
      x: (i * 140) % 1200,
      y: 120 + (i % 5) * 75 + Math.sin(i) * 20,
      vx: 0.42 + (i % 3) * 0.14,
      vy: 0,
      scale: 0.72 + (i % 3) * 0.18,
      phase: i * 0.8,
    }))
  );
  const domRefs = useRef([]);

  useEffect(() => {
    const onMove = (e) => {
      mouseRef.current = { x: e.clientX, y: e.clientY };
    };
    window.addEventListener("mousemove", onMove, { passive: true });

    if (reducedMotion) {
      return () => window.removeEventListener("mousemove", onMove);
    }

    let raf;
    let t = 0;
    const tick = () => {
      t += 0.03;
      const w = window.innerWidth || 1280;
      const mx = mouseRef.current.x;
      const my = mouseRef.current.y;

      fishStateRef.current.forEach((f, idx) => {
        // Gentle cruise + sine bob
        f.x += f.vx;
        f.y += Math.sin(t + f.phase) * 0.18 + f.vy;
        f.vy *= 0.94;

        // Cursor repulsion
        const dx = f.x - mx;
        const dy = f.y - my;
        const dist = Math.hypot(dx, dy);
        if (dist < 140 && dist > 1) {
          const force = (140 - dist) / 140;
          f.x += (dx / dist) * force * 3.6;
          f.vy += (dy / dist) * force * 0.85;
        }

        if (f.x > w + 60) f.x = -60;
        if (f.x < -70) f.x = w + 50;
        if (f.y < 60) f.y = 60;
        if (f.y > window.innerHeight - 80) f.y = window.innerHeight - 80;

        const el = domRefs.current[idx];
        if (el) {
          el.style.transform = `translate3d(${f.x.toFixed(1)}px, ${f.y.toFixed(1)}px, 0) scale(${f.scale})`;
        }
      });

      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("mousemove", onMove);
    };
  }, [reducedMotion]);

  // Fade fish out in extreme abyss (>88% scroll)
  const schoolOpacity = Math.max(0.12, 0.52 - scrollProgress * 0.38);

  return (
    <div
      ref={containerRef}
      style={{ opacity: schoolOpacity }}
      className="fixed inset-0 pointer-events-none z-0 overflow-hidden"
      aria-hidden="true"
    >
      {fishStateRef.current.map((_, idx) => (
        <svg
          key={idx}
          ref={(el) => (domRefs.current[idx] = el)}
          width="36"
          height="18"
          viewBox="0 0 36 18"
          className="absolute top-0 left-0 will-change-transform"
          style={{
            transform: `translate3d(${idx * 130}px, ${140 + (idx % 4) * 80}px, 0)`,
          }}
        >
          <path
            d="M28 9 C22 3, 12 3, 7 9 C12 15, 22 15, 28 9 Z"
            fill={idx % 3 === 0 ? "rgba(56, 189, 248, 0.38)" : "rgba(20, 184, 166, 0.34)"}
          />
          <polygon
            points="7,9 1,4 2,14"
            fill="rgba(56, 189, 248, 0.28)"
          />
          <circle cx="23" cy="8" r="1.1" fill="#E2F1F8" opacity="0.7" />
        </svg>
      ))}
    </div>
  );
}

export default function OceanAtmosphere({ scrollProgress, bubbleBurstKey }) {
  const [reducedMotion, setReducedMotion] = useState(false);
  const snowRef = useRef(null);
  const shaftsRef = useRef(null);
  const [bubbles, setBubbles] = useState([]);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const handler = (e) => setReducedMotion(e.matches);
    mq.addEventListener?.("change", handler);
    return () => mq.removeEventListener?.("change", handler);
  }, []);

  // GSAP ScrollTrigger parallax on light shafts and marine snow
  useEffect(() => {
    if (reducedMotion) return;
    const ctx = gsap.context(() => {
      if (shaftsRef.current) {
        gsap.to(shaftsRef.current, {
          yPercent: -25,
          opacity: 0.04,
          ease: "none",
          scrollTrigger: {
            trigger: document.body,
            start: "top top",
            end: "bottom bottom",
            scrub: true,
          },
        });
      }
      if (snowRef.current) {
        gsap.to(snowRef.current, {
          yPercent: -18,
          ease: "none",
          scrollTrigger: {
            trigger: document.body,
            start: "top top",
            end: "bottom bottom",
            scrub: true,
          },
        });
      }
    });
    return () => ctx.revert();
  }, [reducedMotion]);

  // Bubble transition burst when jumping stages
  useEffect(() => {
    if (!bubbleBurstKey || reducedMotion) return;
    const burst = Array.from({ length: 18 }, (_, i) => ({
      id: `${bubbleBurstKey}-${i}`,
      left: 6 + ((i * 5.3 + Math.random() * 4) % 88),
      size: 6 + (i % 4) * 5,
      duration: 1.2 + (i % 5) * 0.28,
      delay: (i % 6) * 0.07,
    }));
    setBubbles(burst);
    const timer = setTimeout(() => setBubbles([]), 2400);
    return () => clearTimeout(timer);
  }, [bubbleBurstKey, reducedMotion]);

  // Interpolated background color from sunlit surface to deep abyss
  const bgStyle = {
    background:
      scrollProgress < 0.35
        ? `linear-gradient(180deg, #073247 0%, #052233 45%, #04141F 100%)`
        : scrollProgress < 0.72
        ? `linear-gradient(180deg, #052233 0%, #04141F 55%, #030F18 100%)`
        : `linear-gradient(180deg, #04141F 0%, #020D15 60%, #020910 100%)`,
  };

  // Marine snow particles (static positions, parallaxed container)
  const snowParticles = Array.from({ length: 42 }, (_, i) => ({
    left: `${(i * 19 + 7) % 98}%`,
    top: `${(i * 23 + 5) % 95}%`,
    size: 1.5 + (i % 3) * 1.1,
    opacity: 0.14 + (i % 4) * 0.09,
  }));

  return (
    <>
      {/* Deepening Abyss Gradient */}
      <div className="fixed inset-0 -z-20 transition-colors duration-700" style={bgStyle} />

      {/* Surface Caustics */}
      <CausticsSurfaceLayer scrollProgress={scrollProgress} reducedMotion={reducedMotion} />

      {/* Descending Sunlit Light Shafts */}
      <div
        ref={shaftsRef}
        className="fixed inset-0 pointer-events-none z-0 overflow-hidden"
        style={{ opacity: Math.max(0.03, 0.32 - scrollProgress * 0.35) }}
        aria-hidden="true"
      >
        <div
          className="absolute -top-24 left-[12%] w-44 h-[90vh] rotate-[16deg] blur-2xl"
          style={{
            background: "linear-gradient(180deg, rgba(56,189,248,0.28) 0%, rgba(14,124,134,0.06) 65%, transparent 100%)",
          }}
        />
        <div
          className="absolute -top-24 left-[44%] w-64 h-[95vh] rotate-[12deg] blur-3xl"
          style={{
            background: "linear-gradient(180deg, rgba(34,211,238,0.22) 0%, rgba(14,124,134,0.05) 60%, transparent 100%)",
          }}
        />
        <div
          className="absolute -top-20 right-[14%] w-36 h-[85vh] rotate-[20deg] blur-2xl"
          style={{
            background: "linear-gradient(180deg, rgba(56,189,248,0.20) 0%, transparent 90%)",
          }}
        />
      </div>

      {/* Parallax Marine Snow */}
      <div ref={snowRef} className="fixed inset-0 pointer-events-none z-0 overflow-hidden" aria-hidden="true">
        {snowParticles.map((p, idx) => (
          <span
            key={idx}
            className="absolute rounded-full bg-cyan-100"
            style={{
              left: p.left,
              top: p.top,
              width: `${p.size}px`,
              height: `${p.size}px`,
              opacity: p.opacity,
            }}
          />
        ))}
      </div>

      {/* Interactive Fish School */}
      <FishSchool reducedMotion={reducedMotion} scrollProgress={scrollProgress} />

      {/* Swaying Benthic Coral Silhouettes anchored at bottom corners */}
      <div className="fixed bottom-0 left-0 right-0 pointer-events-none z-0 flex justify-between items-end opacity-25" aria-hidden="true">
        <svg viewBox="0 0 220 140" className="w-44 md:w-64 h-auto animate-coral-sway">
          <path
            d="M35 140 C35 100, 20 85, 18 55 C24 62, 32 75, 38 92 C42 62, 55 34, 62 18 C64 40, 56 68, 52 94 C66 75, 82 58, 95 45 C86 68, 70 88, 60 110 C75 102, 92 98, 108 94 C90 112, 72 122, 62 140 Z"
            fill="#0E7C86"
          />
          <path
            d="M115 140 C118 112, 130 92, 145 72 C139 94, 133 114, 132 140 Z"
            fill="#134E5E"
          />
        </svg>
        <svg viewBox="0 0 220 140" className="w-44 md:w-64 h-auto animate-coral-sway-slow">
          <path
            d="M185 140 C185 100, 200 85, 202 55 C196 62, 188 75, 182 92 C178 62, 165 34, 158 18 C156 40, 164 68, 168 94 C154 75, 138 58, 125 45 C134 68, 150 88, 160 110 C145 102, 128 98, 112 94 C130 112, 148 122, 158 140 Z"
            fill="#0E7C86"
          />
        </svg>
      </div>

      {/* Bubble Transition Overlay */}
      {bubbles.length > 0 && (
        <div className="fixed inset-0 pointer-events-none z-50 overflow-hidden" aria-hidden="true">
          {bubbles.map((b) => (
            <span
              key={b.id}
              className="absolute rounded-full border border-cyan-200/70 bg-cyan-300/20 backdrop-blur-[1px]"
              style={{
                left: `${b.left}%`,
                width: `${b.size}px`,
                height: `${b.size}px`,
                animation: `bubbleRise ${b.duration}s ease-in ${b.delay}s forwards`,
              }}
            />
          ))}
        </div>
      )}
    </>
  );
}
