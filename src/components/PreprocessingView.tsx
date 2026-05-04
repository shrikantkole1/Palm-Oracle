import React from 'react';
import { motion } from 'motion/react';
import {
  Shield, ShieldCheck, ShieldAlert, ShieldX,
  Eye, Palette, Maximize, Zap,
  ChevronRight, AlertTriangle, CheckCircle2, Info
} from 'lucide-react';

interface QualityCheck {
  metric: string;
  passed: boolean;
  label: string;
  score: number;
  feedback: string | null;
  [key: string]: any;
}

interface QualityValidation {
  passed: boolean;
  overall_score: number;
  overall_label: string;
  checks: {
    blur: QualityCheck;
    exposure: QualityCheck;
    contrast: QualityCheck;
    framing: QualityCheck;
  };
  feedback: string[];
  recommendation: string;
}

interface ColorSpaceEval {
  coverage: number;
  compactness: number;
  edge_smoothness: number;
  quality_score: number;
}

interface ColorSpaceAnalysis {
  best_color_space: string;
  best_score: number;
  recommendation: string;
  evaluations: Record<string, ColorSpaceEval>;
}

interface StandardizationStep {
  step: string;
  details: Record<string, any>;
}

interface PreprocessingResult {
  success: boolean;
  error?: string;
  stage?: string;
  feedback?: string[];
  quality_validation?: QualityValidation;
  color_space_analysis?: ColorSpaceAnalysis;
  standardization?: {
    pipeline: StandardizationStep[];
    output_resolution: string;
  };
  images?: {
    original_b64: string;
    preprocessed_b64: string;
  };
  preprocessing_logs?: Array<{
    timestamp: string;
    step: string;
    status: string;
    duration_ms: number;
    details: string;
  }>;
  total_duration_ms?: number;
  summary?: {
    quality_score: number;
    quality_label: string;
    selected_color_model: string;
    output_size: string;
    engine: string;
  };
}

interface PreprocessingViewProps {
  result: PreprocessingResult;
  onContinue: () => void;
  onRetry: () => void;
}

const metricIcons: Record<string, React.ReactNode> = {
  blur: <Eye className="w-4 h-4" />,
  exposure: <Zap className="w-4 h-4" />,
  contrast: <Palette className="w-4 h-4" />,
  framing: <Maximize className="w-4 h-4" />,
};

const metricLabels: Record<string, string> = {
  blur: "Focus / Sharpness",
  exposure: "Exposure Level",
  contrast: "Contrast Quality",
  framing: "Palm Framing",
};

function ScoreBar({ score, passed }: { score: number; passed: boolean }) {
  const color = passed
    ? score >= 80 ? "bg-emerald-500" : "bg-yellow-500"
    : "bg-red-500";

  return (
    <div className="w-full h-1.5 bg-white/10 rounded-full overflow-hidden">
      <motion.div
        className={`h-full rounded-full ${color}`}
        initial={{ width: 0 }}
        animate={{ width: `${score}%` }}
        transition={{ duration: 0.8, ease: "easeOut" }}
      />
    </div>
  );
}

function QualityCheckCard({ name, check }: { name: string; check: QualityCheck }) {
  return (
    <div className={`p-4 rounded-xl border transition-all ${
      check.passed
        ? "bg-emerald-500/5 border-emerald-500/20"
        : "bg-red-500/5 border-red-500/20"
    }`}>
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <span className={check.passed ? "text-emerald-400" : "text-red-400"}>
            {metricIcons[name]}
          </span>
          <span className="text-xs font-mono uppercase tracking-wider text-white/70">
            {metricLabels[name] || name}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-white/50">{check.score}/100</span>
          {check.passed
            ? <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            : <AlertTriangle className="w-4 h-4 text-red-400" />
          }
        </div>
      </div>

      <ScoreBar score={check.score} passed={check.passed} />

      <div className="mt-2 flex items-center justify-between">
        <span className={`text-xs ${check.passed ? "text-emerald-400/70" : "text-red-400/70"}`}>
          {check.label}
        </span>
        {name === "blur" && check.laplacian_variance !== undefined && (
          <span className="text-[10px] font-mono text-white/30">
            Laplacian σ² = {check.laplacian_variance}
          </span>
        )}
        {name === "exposure" && check.mean_brightness !== undefined && (
          <span className="text-[10px] font-mono text-white/30">
            μ = {check.mean_brightness}
          </span>
        )}
        {name === "contrast" && check.std_deviation !== undefined && (
          <span className="text-[10px] font-mono text-white/30">
            σ = {check.std_deviation}
          </span>
        )}
        {name === "framing" && check.palm_area_ratio !== undefined && (
          <span className="text-[10px] font-mono text-white/30">
            Area = {(check.palm_area_ratio * 100).toFixed(1)}%
          </span>
        )}
      </div>

      {check.feedback && (
        <p className="mt-2 text-xs text-white/40 leading-relaxed">{check.feedback}</p>
      )}
    </div>
  );
}

function ColorSpaceCard({
  name, evaluation, isBest
}: {
  name: string;
  evaluation: ColorSpaceEval;
  isBest: boolean;
}) {
  return (
    <div className={`p-3 rounded-lg border transition-all ${
      isBest
        ? "bg-[#D4AF37]/10 border-[#D4AF37]/30"
        : "bg-white/[0.02] border-white/10"
    }`}>
      <div className="flex items-center justify-between mb-2">
        <span className={`text-xs font-mono font-bold tracking-wider ${
          isBest ? "text-[#D4AF37]" : "text-white/60"
        }`}>
          {name}
        </span>
        {isBest && (
          <span className="text-[9px] font-mono uppercase tracking-widest bg-[#D4AF37]/20 text-[#D4AF37] px-2 py-0.5 rounded-full">
            Best
          </span>
        )}
      </div>
      <div className="grid grid-cols-3 gap-2 text-center">
        <div>
          <div className="text-[10px] text-white/30 font-mono uppercase">Coverage</div>
          <div className="text-xs font-mono text-white/70">{(evaluation.coverage * 100).toFixed(1)}%</div>
        </div>
        <div>
          <div className="text-[10px] text-white/30 font-mono uppercase">Compact</div>
          <div className="text-xs font-mono text-white/70">{(evaluation.compactness * 100).toFixed(1)}%</div>
        </div>
        <div>
          <div className="text-[10px] text-white/30 font-mono uppercase">Score</div>
          <div className={`text-xs font-mono font-bold ${isBest ? "text-[#D4AF37]" : "text-white/70"}`}>
            {evaluation.quality_score}
          </div>
        </div>
      </div>
    </div>
  );
}

export default function PreprocessingView({ result, onContinue, onRetry }: PreprocessingViewProps) {
  const qv = result.quality_validation;
  const csa = result.color_space_analysis;
  const std = result.standardization;
  const logs = result.preprocessing_logs || [];

  const ShieldIcon = result.success
    ? ShieldCheck
    : (result.stage === "quality_validation" ? ShieldAlert : ShieldX);

  return (
    <div className="w-full max-w-4xl mx-auto space-y-6">
      {/* ── Header Summary ──────────────────────────────── */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="hardware-card p-6"
      >
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className={`w-12 h-12 rounded-xl flex items-center justify-center border ${
              result.success
                ? "bg-emerald-500/10 border-emerald-500/30"
                : "bg-red-500/10 border-red-500/30"
            }`}>
              <ShieldIcon className={`w-6 h-6 ${result.success ? "text-emerald-400" : "text-red-400"}`} />
            </div>
            <div>
              <h3 className="text-lg font-medium serif-title">Phase 1 — Preprocessing</h3>
              <span className="status-label">
                {result.success ? "All checks passed" : (result.error || "Quality check failed")}
              </span>
            </div>
          </div>
          {result.total_duration_ms && (
            <span className="text-xs font-mono text-white/30">{result.total_duration_ms.toFixed(0)}ms</span>
          )}
        </div>

        {result.summary && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {[
              { label: "Quality", value: `${result.summary.quality_score}/100`, sub: result.summary.quality_label },
              { label: "Color Model", value: result.summary.selected_color_model, sub: "Auto-selected" },
              { label: "Output", value: result.summary.output_size, sub: "Standardized" },
              { label: "Engine", value: "OpenCV", sub: "Phase 1 v1.0" },
            ].map((item) => (
              <div key={item.label} className="p-3 bg-white/[0.03] rounded-lg border border-white/5">
                <div className="text-[10px] font-mono text-white/30 uppercase tracking-wider">{item.label}</div>
                <div className="text-sm font-mono text-[#D4AF37] mt-1">{item.value}</div>
                <div className="text-[10px] text-white/20 mt-0.5">{item.sub}</div>
              </div>
            ))}
          </div>
        )}
      </motion.div>

      {/* ── Quality Validation ──────────────────────────── */}
      {qv && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="hardware-card p-6"
        >
          <div className="flex items-center gap-2 mb-4">
            <Shield className="w-4 h-4 text-[#D4AF37]" />
            <h4 className="text-sm font-mono uppercase tracking-wider text-white/70">Quality Validation</h4>
            <div className={`ml-auto px-2 py-0.5 rounded-full text-[10px] font-mono uppercase tracking-wider ${
              qv.passed ? "bg-emerald-500/20 text-emerald-400" : "bg-red-500/20 text-red-400"
            }`}>
              {qv.overall_label} — {qv.overall_score}/100
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {(["blur", "exposure", "contrast", "framing"] as const).map((key) => (
              <QualityCheckCard key={key} name={key} check={qv.checks[key]} />
            ))}
          </div>

          {qv.feedback.length > 0 && (
            <div className="mt-4 p-3 bg-yellow-500/5 border border-yellow-500/20 rounded-lg">
              <div className="flex items-center gap-2 mb-2">
                <Info className="w-3 h-3 text-yellow-400" />
                <span className="text-[10px] font-mono uppercase tracking-wider text-yellow-400">Suggestions</span>
              </div>
              <ul className="space-y-1">
                {qv.feedback.map((msg, i) => (
                  <li key={i} className="text-xs text-white/50 flex items-start gap-2">
                    <ChevronRight className="w-3 h-3 mt-0.5 text-yellow-500/50 shrink-0" />
                    {msg}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </motion.div>
      )}

      {/* ── Color Space Analysis ────────────────────────── */}
      {csa && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="hardware-card p-6"
        >
          <div className="flex items-center gap-2 mb-4">
            <Palette className="w-4 h-4 text-[#D4AF37]" />
            <h4 className="text-sm font-mono uppercase tracking-wider text-white/70">Color Space Analysis</h4>
            <span className="ml-auto text-xs font-mono text-[#D4AF37]">
              Selected: {csa.best_color_space}
            </span>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(csa.evaluations).map(([name, evaluation]) => (
              <ColorSpaceCard
                key={name}
                name={name}
                evaluation={evaluation}
                isBest={name === csa.best_color_space}
              />
            ))}
          </div>

          <p className="mt-3 text-xs text-white/40 flex items-center gap-2">
            <Info className="w-3 h-3 shrink-0" />
            {csa.recommendation}
          </p>
        </motion.div>
      )}

      {/* ── Before / After Comparison ───────────────────── */}
      {result.images && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="hardware-card p-6"
        >
          <div className="flex items-center gap-2 mb-4">
            <Maximize className="w-4 h-4 text-[#D4AF37]" />
            <h4 className="text-sm font-mono uppercase tracking-wider text-white/70">
              Original vs Standardized
            </h4>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="text-[10px] font-mono text-white/30 uppercase tracking-wider mb-2 text-center">
                Original
              </div>
              <div className="rounded-xl overflow-hidden border border-white/10">
                <img
                  src={`data:image/jpeg;base64,${result.images.original_b64}`}
                  alt="Original palm"
                  className="w-full aspect-square object-cover"
                />
              </div>
            </div>
            <div>
              <div className="text-[10px] font-mono text-white/30 uppercase tracking-wider mb-2 text-center">
                Standardized (512×512)
              </div>
              <div className="rounded-xl overflow-hidden border border-[#D4AF37]/20">
                <img
                  src={`data:image/jpeg;base64,${result.images.preprocessed_b64}`}
                  alt="Preprocessed palm"
                  className="w-full aspect-square object-cover"
                />
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* ── Pipeline Logs ───────────────────────────────── */}
      {logs.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4 }}
          className="hardware-card p-6"
        >
          <div className="flex items-center gap-2 mb-4">
            <Zap className="w-4 h-4 text-[#D4AF37]" />
            <h4 className="text-sm font-mono uppercase tracking-wider text-white/70">Preprocessing Logs</h4>
          </div>

          <div className="space-y-1 font-mono text-[11px]">
            {logs.map((log, i) => (
              <div key={i} className="flex items-center gap-3 py-1.5 border-b border-white/5 last:border-0">
                <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  log.status === "success" ? "bg-emerald-500" : "bg-red-500"
                }`} />
                <span className="text-white/40 w-32 shrink-0 truncate">{log.step}</span>
                <span className="text-white/60 flex-1 truncate">{log.details}</span>
                <span className="text-white/20 shrink-0">{log.duration_ms.toFixed(0)}ms</span>
              </div>
            ))}
          </div>
        </motion.div>
      )}

      {/* ── Action Buttons ──────────────────────────────── */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.5 }}
        className="flex justify-center gap-4"
      >
        <button
          onClick={onRetry}
          className="px-6 py-3 bg-white/5 hover:bg-white/10 rounded-full border border-white/10 transition-all text-sm font-medium"
        >
          Re-upload Image
        </button>

        {result.success && (
          <button
            onClick={onContinue}
            className="px-8 py-3 bg-[#D4AF37] text-black rounded-full font-bold uppercase tracking-widest hover:bg-[#D4AF37]/90 transition-all flex items-center gap-2"
          >
            Continue to Phase 2
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </motion.div>
    </div>
  );
}
