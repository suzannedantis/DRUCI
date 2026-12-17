import { useState, useEffect, useCallback } from "react";
import { Volume2, VolumeX, Anchor, Compass } from "lucide-react";
import OceanAtmosphere from "./components/dive/OceanAtmosphere";
import DepthGauge from "./components/dive/DepthGauge";
import ProblemStatementSection from "./components/dive/ProblemStatementSection";
import LivePipelineHero from "./components/dive/LivePipelineHero";
import DescentSections from "./components/dive/DescentSections";
import { DIVE_STAGES } from "./data/diveData";
import { API_BASE, checkHealth, processImage, processSample } from "./api/client";
import { ambience } from "./utils/ambientSound";

export default function App() {
  const [samples, setSamples] = useState([]);
  const [activeSampleId, setActiveSampleId] = useState(null);
  const [pipelineData, setPipelineData] = useState(null);
  const [uploadedFile, setUploadedFile] = useState(null);

  const [thresholds, setThresholds] = useState({
    healthy_coral: 0.22,
    bleached_coral: 0.26,
    dead_coral: 0.56,
  });

  const [skipRestoration, setSkipRestoration] = useState(false);
  const [activeStep, setActiveStep] = useState(4); // 0..4 revealed
  const [isRunning, setIsRunning] = useState(false);
  const [scanKey, setScanKey] = useState(0);
  const [backendOnline, setBackendOnline] = useState(false);
  const [errorToast, setErrorToast] = useState("");

  // Dive scroll & atmosphere states
  const [scrollProgress, setScrollProgress] = useState(0);
  const [activeStageId, setActiveStageId] = useState("problem-statement");
  const [bubbleBurstKey, setBubbleBurstKey] = useState(0);
  const [soundOn, setSoundOn] = useState(false);

  // Load 4 precomputed reef samples & check backend availability
  useEffect(() => {
    fetch("/samples/manifest.json")
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data) && data.length > 0) {
          setSamples(data);
          setActiveSampleId(data[0].id);
          setPipelineData(data[0]);
          setActiveStep(4);
          setScanKey((k) => k + 1);
        }
      })
      .catch((err) => console.error("Failed to load sample manifest:", err));

    checkHealth()
      .then((res) => setBackendOnline(Boolean(res.data?.pipeline_ready)))
      .catch(() => setBackendOnline(false));
  }, []);

  // Cleanup ambient sound on unmount
  useEffect(() => {
    return () => ambience.stop();
  }, []);

  // Track scroll depth (0 -> 1) and active section for sticky depth gauge
  useEffect(() => {
    const onScroll = () => {
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const prog = docHeight > 0 ? Math.min(1, Math.max(0, window.scrollY / docHeight)) : 0;
      setScrollProgress(prog);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActiveStageId(entry.target.id);
          }
        });
      },
      { rootMargin: "-35% 0px -45% 0px", threshold: 0.05 }
    );

    DIVE_STAGES.forEach((st) => {
      const el = document.getElementById(st.id);
      if (el) observer.observe(el);
    });

    return () => {
      window.removeEventListener("scroll", onScroll);
      observer.disconnect();
    };
  }, []);

  // Animate light pulse sequentially across the 5 pipeline stages
  const animateStagesSequence = useCallback(() => {
    setIsRunning(true);
    setActiveStep(0);

    const delays = [280, 720, 1250, 1750, 2200];
    delays.forEach((ms, idx) => {
      setTimeout(() => {
        setActiveStep(idx);
        if (idx === 2) setScanKey((k) => k + 1);
        if (idx === 4) setIsRunning(false);
      }, ms);
    });
  }, []);

  const handleSelectSample = (sample) => {
    setUploadedFile(null);
    setActiveSampleId(sample.id);
    setPipelineData(sample);
    setErrorToast("");
    animateStagesSequence();
  };

  const handleUploadFile = async (file) => {
    if (!["image/jpeg", "image/png"].includes(file.type)) {
      setErrorToast("Please upload a JPEG or PNG underwater image.");
      return;
    }
    setErrorToast("");
    setUploadedFile(file);
    setActiveSampleId(null);

    const previewUrl = URL.createObjectURL(file);
    setPipelineData({
      original_url: previewUrl,
      tag: "Uploaded Frame",
      candidates_restored: [],
      candidates_raw: [],
      image_shape: [640, 640],
    });

    setIsRunning(true);
    setActiveStep(0);

    try {
      const { data } = await processImage(file);
      setBackendOnline(true);
      setPipelineData({
        ...data,
        tag: "Uploaded Frame",
      });
      animateStagesSequence();
    } catch (err) {
      setIsRunning(false);
      setActiveStep(0);
      const fallbackOfflineMsg = API_BASE
        ? "Backend inference server is unreachable — check that the FastAPI server is running, or select a sample reef frame."
        : "Live inference backend is offline or unconfigured — select a precomputed sample reef frame, or set REACT_APP_API_URL to your FastAPI server.";
      setErrorToast(err.response?.data?.detail || fallbackOfflineMsg);
    }
  };

  const handleRunPipeline = async () => {
    setErrorToast("");
    if (uploadedFile) {
      await handleUploadFile(uploadedFile);
      return;
    }

    const activeSample = samples.find((s) => s.id === activeSampleId);
    if (activeSample && backendOnline) {
      setIsRunning(true);
      setActiveStep(0);
      try {
        const { data } = await processSample(activeSample.sample_filename);
        setPipelineData({
          ...data,
          id: activeSample.id,
          sample_filename: activeSample.sample_filename,
          tag: activeSample.tag,
          title: activeSample.title,
        });
        animateStagesSequence();
        return;
      } catch {
        // Fall back smoothly to precomputed sample outputs
      }
    }
    animateStagesSequence();
  };

  const handleJumpStage = (stageId) => {
    setBubbleBurstKey((k) => k + 1);
    const el = document.getElementById(stageId);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  const handleToggleSound = () => {
    const next = ambience.toggle();
    setSoundOn(next);
  };

  return (
    <div className="min-h-screen relative text-slate-100 selection:bg-cyan-400/30 selection:text-white">
      {/* Scroll-driven Ocean Atmosphere, WebGL Caustics, Marine Snow, Fish School & Bubbles */}
      <OceanAtmosphere scrollProgress={scrollProgress} bubbleBurstKey={bubbleBurstKey} />

      {/* Sticky Depth & Pipeline Stage Gauge */}
      <DepthGauge
        activeStageId={activeStageId}
        scrollProgress={scrollProgress}
        onJump={handleJumpStage}
      />

      {/* Minimal Calm Documentary Top Bar */}
      <header className="fixed top-0 left-0 right-0 z-40 px-4 sm:px-8 py-3 bg-[#04141F]/65 backdrop-blur-md border-b border-white/10">
        <div className="max-w-[1460px] mx-auto flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => handleJumpStage("problem-statement")}
            className="flex items-center gap-2.5 text-left group"
          >
            <div className="w-8 h-8 rounded-lg bg-[#0E7C86]/30 border border-cyan-400/40 flex items-center justify-center text-cyan-300 group-hover:scale-105 transition-transform">
              <Anchor className="w-4 h-4" />
            </div>
            <div>
              <span className="font-serif text-lg font-semibold text-white tracking-tight block leading-none">
                Underwater AI
              </span>
              <span className="font-mono text-[10px] text-cyan-300/80 tracking-wider uppercase">
                The Dive · LCS-Net × YOLO11-P2
              </span>
            </div>
          </button>

          {/* Compact Class Color Legend (Desktop) */}
          <div className="hidden lg:flex items-center gap-4 px-4 py-1.5 rounded-full bg-[#031019]/80 border border-white/10 font-mono text-[11px]">
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="w-2.5 h-2.5 rounded-full bg-[#10B981]" /> Healthy
            </span>
            <span className="flex items-center gap-1.5 text-[#F5EFE6]">
              <span className="w-2.5 h-2.5 rounded-full bg-[#F5EFE6]" /> Bleached
            </span>
            <span className="flex items-center gap-1.5 text-[#C4B29D]">
              <span className="w-2.5 h-2.5 rounded-full bg-[#8D7B68]" /> Dead
            </span>
          </div>

          {/* Controls: Quick Dive + Optional Ambient Sound */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => handleJumpStage("stage-lcsnet")}
              className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 font-mono text-xs text-slate-200 transition-colors"
            >
              <Compass className="w-3.5 h-3.5 text-cyan-300" />
              Deep Dive
            </button>
            <button
              type="button"
              onClick={handleToggleSound}
              aria-label={soundOn ? "Mute ambient ocean sound" : "Enable optional ambient ocean sound"}
              title={soundOn ? "Ambient hydrophone: ON" : "Ambient hydrophone: OFF (optional)"}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border font-mono text-xs transition-colors ${
                soundOn
                  ? "bg-cyan-500/20 border-cyan-300/60 text-cyan-200"
                  : "bg-white/5 border-white/10 text-slate-400 hover:text-white"
              }`}
            >
              {soundOn ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{soundOn ? "Sound On" : "Sound Off"}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Error Toast */}
      {errorToast && (
        <div className="fixed bottom-5 left-1/2 -translate-x-1/2 z-50 max-w-lg w-[92%] px-4 py-3 rounded-2xl bg-orange-950/95 border border-orange-400/50 text-orange-100 text-xs shadow-2xl flex items-center justify-between gap-3">
          <span>{errorToast}</span>
          <button
            type="button"
            onClick={() => setErrorToast("")}
            className="font-mono text-orange-300 hover:text-white px-2"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Content: Problem Statement -> Live Pipeline -> Vertical Spine Descent */}
      <main>
        <ProblemStatementSection onEnterPipeline={() => handleJumpStage("hero")} />

        <LivePipelineHero
          samples={samples}
          activeSampleId={activeSampleId}
          pipelineData={pipelineData}
          thresholds={thresholds}
          setThresholds={setThresholds}
          skipRestoration={skipRestoration}
          setSkipRestoration={setSkipRestoration}
          activeStep={activeStep}
          isRunning={isRunning}
          backendOnline={backendOnline}
          scanKey={scanKey}
          onSelectSample={handleSelectSample}
          onUploadFile={handleUploadFile}
          onRunPipeline={handleRunPipeline}
          onJumpStage={handleJumpStage}
        />

        <DescentSections pipelineData={pipelineData} scrollProgress={scrollProgress} />
      </main>
    </div>
  );
}
