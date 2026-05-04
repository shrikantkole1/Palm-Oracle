import React, { useState, useRef } from 'react';
import { Camera, Upload, RefreshCw, AlertCircle, Cpu, Sparkles, Layers, Brain } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { analyzePalm, PalmAnalysisResult } from '../services/geminiService';
import PreprocessingView from './PreprocessingView';
import Phase2View from './Phase2View';
import Phase3View from './Phase3View';
import Phase4View from './Phase4View';

interface PalmAnalysisProps {
  onResult: (result: PalmAnalysisResult) => void;
}

type Stage = "upload" | "preprocessing" | "phase2" | "phase3" | "phase4" | "analyzing";

interface PreprocessingResult {
  success: boolean;
  error?: string;
  stage?: string;
  feedback?: string[];
  quality_validation?: any;
  color_space_analysis?: any;
  standardization?: any;
  images?: { original_b64: string; preprocessed_b64: string };
  preprocessing_logs?: any[];
  total_duration_ms?: number;
  summary?: any;
}

const PIPELINE_STEPS = [
  { label: "Blur Detection (Laplacian Variance)", unit: "Quality" },
  { label: "Exposure Analysis (Brightness Histogram)", unit: "Quality" },
  { label: "Contrast Check (Pixel Distribution)", unit: "Quality" },
  { label: "Palm Framing Validation (Skin Segmentation)", unit: "Quality" },
  { label: "Color Space Conversion (RGB → HSV, YUV, YCbCr)", unit: "Unit 1" },
  { label: "Skin Separation Evaluation", unit: "Unit 1" },
  { label: "Image Sampling (512×512 Resize)", unit: "Unit 2" },
  { label: "CLAHE Brightness Normalization", unit: "Unit 2" },
  { label: "Intensity Quantization", unit: "Unit 2" },
];

const PHASE2_STEPS = [
  { label: "Enhancement (Negative, CLAHE, Histogram EQ)", unit: "Unit 2" },
  { label: "Noise Reduction (Mean, Gaussian, Median)", unit: "Unit 2" },
  { label: "Sharpening (Laplacian, Sobel, High-Pass)", unit: "Unit 2" },
  { label: "Thresholding (Global, Adaptive, Otsu)", unit: "Unit 3" },
  { label: "Edge Detection (Canny, Sobel, Prewitt)", unit: "Unit 3" },
  { label: "Watershed Segmentation", unit: "Unit 3" },
  { label: "Morphological Operations", unit: "Unit 3" },
  { label: "Palm Isolation", unit: "Unit 3" },
];

const PHASE3_STEPS = [
  { label: "Contour Detection & Convex Hull", unit: "Unit 3" },
  { label: "Chain Code & Fourier Descriptors", unit: "Unit 5" },
  { label: "Region Properties (Euler, Eccentricity)", unit: "Unit 3" },
  { label: "GLCM Texture Analysis", unit: "Unit 3" },
  { label: "DFT Frequency Analysis", unit: "Unit 6" },
  { label: "DCT Feature Encoding", unit: "Unit 6" },
  { label: "Affine Alignment & SVD", unit: "Unit 6" },
  { label: "Compression Benchmarking", unit: "Unit 4" },
];

const PHASE4_STEPS = [
  { label: "Multi-Model Classification (SVM, RF, KNN)", unit: "Unit 5" },
  { label: "Ensemble Voting Meta-Classifier", unit: "Unit 5" },
  { label: "Predictive Trait Mapping", unit: "Unit 5" },
  { label: "XAI: Detected Line Overlay", unit: "Explainability" },
  { label: "XAI: Segmented Region Mapping", unit: "Explainability" },
  { label: "XAI: Feature Importance Heatmap", unit: "Explainability" },
  { label: "XAI: Real-time Confidence Gauge", unit: "Explainability" },
];

export default function PalmAnalysis({ onResult }: PalmAnalysisProps) {
  const [image, setImage] = useState<string | null>(null);
  const [stage, setStage] = useState<Stage>("upload");
  const [preprocessResult, setPreprocessResult] = useState<PreprocessingResult | null>(null);
  const [phase2Result, setPhase2Result] = useState<any>(null);
  const [phase3Result, setPhase3Result] = useState<any>(null);
  const [phase4Result, setPhase4Result] = useState<any>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [preprocessingStep, setPreprocessingStep] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [userName, setUserName] = useState("");
  const [currentSteps, setCurrentSteps] = useState(PIPELINE_STEPS);
  const [currentLabel, setCurrentLabel] = useState("Phase 1 — Preprocessing Pipeline");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);

  const setVideoRef = React.useCallback((node: HTMLVideoElement | null) => {
    videoRef.current = node;
    if (node && stream) {
      node.srcObject = stream;
      node.play().catch(err => console.error("Error playing video:", err));
    }
  }, [stream]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (event) => { setImage(event.target?.result as string); setError(null); };
      reader.readAsDataURL(file);
    }
  };

  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      setStream(mediaStream); setIsCameraActive(true); setError(null);
    } catch { setError("Camera access denied. Please upload an image instead."); }
  };

  const captureImage = () => {
    if (videoRef.current && canvasRef.current) {
      const context = canvasRef.current.getContext('2d');
      if (context) {
        canvasRef.current.width = videoRef.current.videoWidth;
        canvasRef.current.height = videoRef.current.videoHeight;
        context.drawImage(videoRef.current, 0, 0);
        setImage(canvasRef.current.toDataURL('image/jpeg'));
        stopCamera();
      }
    }
  };

  const stopCamera = () => {
    if (stream) { stream.getTracks().forEach(track => track.stop()); setStream(null); }
    setIsCameraActive(false);
  };

  const resetAll = () => {
    setImage(null); setStage("upload"); setPreprocessResult(null);
    setPhase2Result(null); setPhase3Result(null); setPhase4Result(null);
    setError(null); setPreprocessingStep(0);
  };

  const animateSteps = (steps: typeof PIPELINE_STEPS, interval = 300) => {
    setPreprocessingStep(0);
    setCurrentSteps(steps);
    const timer = setInterval(() => {
      setPreprocessingStep(prev => {
        if (prev >= steps.length - 1) { clearInterval(timer); return prev; }
        return prev + 1;
      });
    }, interval);
    return timer;
  };

  // Phase 1
  const handlePreprocess = async () => {
    if (!image) return;
    setStage("preprocessing"); setError(null);
    setCurrentLabel("Phase 1 — Preprocessing Pipeline");
    const timer = animateSteps(PIPELINE_STEPS, 100);
    try {
      const res = await fetch("/api/preprocess", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image, skip_quality_check: false }),
      });
      const data = await res.json();
      clearInterval(timer); setPreprocessingStep(PIPELINE_STEPS.length - 1);
      setPreprocessResult(data);
      if (!data.success && !data.quality_validation) {
        setError("Python CV backend unavailable."); setStage("upload");
      }
    } catch {
      clearInterval(timer);
      setError("CV backend unavailable. You can still proceed with direct AI analysis."); setStage("upload");
    }
  };

  // Phase 2
  const handlePhase2 = async () => {
    if (!image) return;
    setStage("phase2"); setError(null); setPreprocessResult(null);
    setCurrentLabel("Phase 2 — Enhancement & Segmentation");
    const timer = animateSteps(PHASE2_STEPS, 100);
    try {
      const res = await fetch("/api/phase2", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image }),
      });
      const data = await res.json();
      clearInterval(timer); setPreprocessingStep(PHASE2_STEPS.length - 1);
      setPhase2Result(data); setStage("upload");
    } catch {
      clearInterval(timer); setError("Phase 2 pipeline failed."); setStage("upload");
    }
  };

  // Phase 3
  const handlePhase3 = async () => {
    if (!image) return;
    setStage("phase3"); setError(null); setPhase2Result(null);
    setCurrentLabel("Phase 3 — Features, Transforms & Compression");
    const timer = animateSteps(PHASE3_STEPS, 100);
    try {
      const res = await fetch("/api/phase3", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image }),
      });
      const data = await res.json();
      clearInterval(timer); setPreprocessingStep(PHASE3_STEPS.length - 1);
      setPhase3Result(data); setStage("upload");
    } catch {
      clearInterval(timer); setError("Phase 3 pipeline failed."); setStage("upload");
    }
  };

  // Phase 4
  const handlePhase4 = async () => {
    if (!image) return;
    setStage("phase4"); setError(null); setPhase3Result(null);
    setCurrentLabel("Phase 4 — Recognition & Explainability");
    const timer = animateSteps(PHASE4_STEPS, 100);
    try {
      const res = await fetch("/api/phase4", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image }),
      });
      const data = await res.json();
      clearInterval(timer); setPreprocessingStep(PHASE4_STEPS.length - 1);
      setPhase4Result(data); setStage("upload");
    } catch {
      clearInterval(timer); setError("Phase 4 pipeline failed."); setStage("upload");
    }
  };

  // AI Analysis
  const handleAnalyze = async () => {
    if (!image) return;
    setAnalyzing(true); setError(null);
    try {
      const imageToAnalyze = preprocessResult?.images?.preprocessed_b64
        ? `data:image/jpeg;base64,${preprocessResult.images.preprocessed_b64}` : image;
      const result = await analyzePalm(imageToAnalyze, phase4Result || phase3Result);
      
      // Store user name, image, and result to DB
      try {
        await fetch("/api/users", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: userName || "Anonymous",
            imageBase64: imageToAnalyze,
            result: result
          })
        });
      } catch (dbErr) {
        console.error("Failed to store user data", dbErr);
      }

      onResult(result);
    } catch (err: any) {
      setError("Analysis failed. " + (err?.message || ""));
    } finally { setAnalyzing(false); }
  };

  // Phase 2 result view
  if (phase2Result) {
    return <Phase2View result={phase2Result} onContinueToPhase3={handlePhase3} onRetry={resetAll} />;
  }

  // Phase 3 result view
  if (phase3Result) {
    return <Phase3View result={phase3Result} onContinueToAnalysis={handlePhase4} onRetry={resetAll} />;
  }

  // Phase 4 result view
  if (phase4Result) {
    return <Phase4View result={phase4Result} onContinueToAnalysis={handleAnalyze} onRetry={resetAll} />;
  }

  // Phase 1 result view
  if (preprocessResult) {
    return <PreprocessingView result={preprocessResult} onContinue={handlePhase2} onRetry={resetAll} />;
  }

  const isProcessing = stage === "preprocessing" || stage === "phase2" || stage === "phase3" || stage === "phase4";

  return (
    <div className="w-full max-w-2xl mx-auto p-6">
      <div className="hardware-card overflow-hidden">
        <div className="p-4 border-b border-white/10 flex justify-between items-center">
          <span className="status-label">Palm Oracle Scanner v3.0</span>
          <div className="flex gap-2">
            <div className={`w-2 h-2 rounded-full ${isProcessing ? 'bg-[#D4AF37] animate-pulse' : analyzing ? 'bg-yellow-500 animate-pulse' : 'bg-green-500'}`} />
            <span className="status-label">
              {isProcessing ? 'Processing...' : analyzing ? 'Analyzing...' : 'Ready'}
            </span>
          </div>
        </div>

        <div className="relative aspect-square bg-black flex items-center justify-center">
          <AnimatePresence mode="wait">
            {isCameraActive ? (
              <motion.div key="camera" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="w-full h-full relative">
                <video ref={setVideoRef} autoPlay playsInline muted className="w-full h-full object-cover" />
                <div className="absolute inset-0 border-2 border-dashed border-white/20 pointer-events-none m-12 rounded-full opacity-50" />
                <button onClick={captureImage} className="absolute bottom-8 left-1/2 -translate-x-1/2 w-16 h-16 rounded-full border-4 border-white flex items-center justify-center bg-white/10 backdrop-blur-sm hover:bg-white/20 transition-all">
                  <div className="w-12 h-12 rounded-full bg-white" />
                </button>
              </motion.div>
            ) : image ? (
              <motion.div key="preview" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="w-full h-full relative">
                <img src={image} alt="Palm" className="w-full h-full object-cover" />
                <div className="absolute inset-0 bg-black/40 flex items-center justify-center opacity-0 hover:opacity-100 transition-opacity">
                  <button onClick={resetAll} className="p-3 bg-white/20 backdrop-blur-md rounded-full hover:bg-white/30 transition-all">
                    <RefreshCw className="w-6 h-6 text-white" />
                  </button>
                </div>
              </motion.div>
            ) : (
              <motion.div key="placeholder" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex flex-col items-center gap-6 p-12 text-center">
                <div className="w-24 h-24 rounded-full border border-white/10 flex items-center justify-center bg-white/5">
                  <Camera className="w-10 h-10 text-white/40" />
                </div>
                <div>
                  <h3 className="text-xl font-medium mb-2">Initialize Scan</h3>
                  <p className="text-sm text-white/40 max-w-xs mb-4">Position your palm clearly in frame. Ensure good lighting.</p>
                  <input 
                    type="text" 
                    placeholder="Enter your name" 
                    value={userName} 
                    onChange={e => setUserName(e.target.value)} 
                    className="w-full max-w-[240px] bg-white/5 border border-white/10 rounded-full px-4 py-2 text-sm text-white placeholder:text-white/30 focus:outline-none focus:border-[#D4AF37] mb-6 text-center"
                  />
                </div>
                <div className="flex gap-4">
                  <button onClick={startCamera} className="flex items-center gap-2 px-6 py-3 bg-white text-black rounded-full font-medium hover:bg-white/90 transition-all">
                    <Camera className="w-4 h-4" /> Use Camera
                  </button>
                  <button onClick={() => fileInputRef.current?.click()} className="flex items-center gap-2 px-6 py-3 bg-white/10 text-white rounded-full font-medium hover:bg-white/20 transition-all border border-white/10">
                    <Upload className="w-4 h-4" /> Upload Image
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Processing overlay */}
          {isProcessing && (
            <div className="absolute inset-0 bg-black/80 backdrop-blur-sm flex flex-col items-center justify-center gap-6 z-10">
              <div className="w-16 h-16 rounded-full bg-[#D4AF37]/10 flex items-center justify-center border border-[#D4AF37]/30">
                {stage === "phase4" ? <Brain className="w-8 h-8 text-[#D4AF37] animate-pulse" /> :
                 stage === "phase3" ? <Sparkles className="w-8 h-8 text-[#D4AF37] animate-pulse" /> :
                 stage === "phase2" ? <Layers className="w-8 h-8 text-[#D4AF37] animate-pulse" /> :
                 <Cpu className="w-8 h-8 text-[#D4AF37] animate-pulse" />}
              </div>
              <div className="w-64">
                <div className="w-full h-1 bg-white/10 rounded-full overflow-hidden mb-3">
                  <motion.div className="h-full bg-[#D4AF37]" initial={{ width: "0%" }}
                    animate={{ width: `${((preprocessingStep + 1) / currentSteps.length) * 100}%` }}
                    transition={{ duration: 0.3 }} />
                </div>
                <span className="status-label text-[#D4AF37] block text-center mb-4">{currentLabel}</span>
              </div>
              <div className="flex flex-col gap-1.5 items-center max-w-xs">
                {currentSteps.map((step, i) => (
                  <motion.div key={i} initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: i <= preprocessingStep ? 1 : 0.2, x: 0 }}
                    transition={{ delay: i * 0.08, duration: 0.3 }}
                    className="flex items-center gap-2 w-full">
                    <div className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      i < preprocessingStep ? "bg-emerald-500" : i === preprocessingStep ? "bg-[#D4AF37] animate-pulse" : "bg-white/20"
                    }`} />
                    <span className={`text-[10px] uppercase tracking-widest truncate ${i <= preprocessingStep ? "text-white/60" : "text-white/20"}`}>
                      {step.label}
                    </span>
                  </motion.div>
                ))}
              </div>
            </div>
          )}

          {/* AI overlay */}
          {analyzing && (
            <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-4 z-10">
              <div className="w-16 h-16 rounded-full bg-purple-500/10 flex items-center justify-center border border-purple-500/30">
                <Sparkles className="w-8 h-8 text-purple-400 animate-pulse" />
              </div>
              <div className="w-48 h-1 bg-white/10 rounded-full overflow-hidden">
                <motion.div className="h-full bg-purple-500" initial={{ width: "0%" }} animate={{ width: "100%" }} transition={{ duration: 4, repeat: Infinity }} />
              </div>
              <span className="status-label text-purple-400 animate-pulse">Gemini AI Analysis...</span>
            </div>
          )}
        </div>

        <div className="p-6 bg-black/20">
          {error && (
            <div className="mb-4 p-3 bg-red-500/10 border border-red-500/20 rounded-lg flex items-center gap-3 text-red-400 text-sm">
              <AlertCircle className="w-4 h-4 shrink-0" /> {error}
            </div>
          )}
          <div className="flex gap-3">
            <button disabled={!image || isProcessing || analyzing} onClick={handlePreprocess}
              className={`flex-1 py-4 rounded-xl font-bold uppercase tracking-widest transition-all flex items-center justify-center gap-3 text-sm
                ${!image || isProcessing || analyzing ? 'bg-white/5 text-white/20 cursor-not-allowed' : 'bg-[#D4AF37] text-black hover:bg-[#D4AF37]/90 shadow-lg shadow-[#D4AF37]/20'}`}>
              <Cpu className="w-4 h-4" /> Phase 1
            </button>
            <button disabled={!image || isProcessing || analyzing} onClick={handlePhase2}
              className={`flex-1 py-4 rounded-xl font-bold uppercase tracking-widest transition-all flex items-center justify-center gap-3 text-sm
                ${!image || isProcessing || analyzing ? 'bg-white/5 text-white/20 cursor-not-allowed' : 'bg-emerald-600 text-white hover:bg-emerald-500 shadow-lg shadow-emerald-600/20'}`}>
              <Layers className="w-4 h-4" /> Phase 2
            </button>
            <button disabled={!image || isProcessing || analyzing} onClick={handlePhase3}
              className={`flex-1 py-4 rounded-xl font-bold uppercase tracking-widest transition-all flex items-center justify-center gap-3 text-sm
                ${!image || isProcessing || analyzing ? 'bg-white/5 text-white/20 cursor-not-allowed' : 'bg-purple-600 text-white hover:bg-purple-500 shadow-lg shadow-purple-600/20'}`}>
              <Sparkles className="w-4 h-4" /> Phase 3
            </button>
            <button disabled={!image || isProcessing || analyzing} onClick={handlePhase4}
              className={`flex-1 py-4 rounded-xl font-bold uppercase tracking-widest transition-all flex items-center justify-center gap-3 text-sm
                ${!image || isProcessing || analyzing ? 'bg-white/5 text-white/20 cursor-not-allowed' : 'bg-rose-600 text-white hover:bg-rose-500 shadow-lg shadow-rose-600/20'}`}>
              <Brain className="w-4 h-4" /> Phase 4
            </button>
          </div>
          <p className="text-[10px] text-white/20 text-center mt-3 uppercase tracking-wider">
            Phase 1: Preprocess · Phase 2: Segmentation · Phase 3: Transforms · Phase 4: XAI
          </p>
        </div>
      </div>

      <input type="file" ref={fileInputRef} onChange={handleFileUpload} accept="image/*" className="hidden" />
      <canvas ref={canvasRef} className="hidden" />
    </div>
  );
}
