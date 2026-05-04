import React, { useState } from 'react';
import { motion } from 'motion/react';
import {
  Brain, Eye, Network, ChevronDown, ChevronRight,
  Zap, Sparkles, Target, Crosshair
} from 'lucide-react';

interface Phase4ViewProps {
  result: any;
  onContinueToAnalysis: () => void;
  onRetry: () => void;
}

function ImagePreview({ src, label, accent = false }: { src: string; label: string; accent?: boolean }) {
  return (
    <div>
      <div className="text-[9px] font-mono text-white/30 uppercase tracking-wider mb-1.5 text-center truncate">{label}</div>
      <div className={`rounded-xl overflow-hidden border ${accent ? 'border-purple-500/30' : 'border-white/10'}`}>
        <img src={`data:image/jpeg;base64,${src}`} alt={label} className="w-full aspect-square object-cover" />
      </div>
    </div>
  );
}

function Pill({ label, value, highlight = false }: { label: string; value: string | number; highlight?: boolean }) {
  return (
    <div className={`p-2.5 rounded-lg border text-center ${highlight ? 'bg-purple-500/10 border-purple-500/30' : 'bg-white/[0.03] border-white/5'}`}>
      <div className="text-[9px] font-mono text-white/30 uppercase tracking-wider">{label}</div>
      <div className={`text-sm font-mono mt-0.5 ${highlight ? 'text-purple-400 font-bold' : 'text-[#D4AF37]'}`}>{typeof value === 'number' ? value.toLocaleString() : value}</div>
    </div>
  );
}

function Section({ title, icon, children, defaultOpen = false }: {
  title: string; icon: React.ReactNode; children: React.ReactNode; defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="hardware-card overflow-hidden">
      <button onClick={() => setOpen(!open)} className="w-full p-5 flex items-center gap-3 hover:bg-white/[0.02] transition-colors">
        <span className="text-purple-400">{icon}</span>
        <h4 className="text-sm font-mono uppercase tracking-wider text-white/70 flex-1 text-left">{title}</h4>
        {open ? <ChevronDown className="w-4 h-4 text-white/30" /> : <ChevronRight className="w-4 h-4 text-white/30" />}
      </button>
      {open && <div className="px-5 pb-5 border-t border-white/5 pt-4">{children}</div>}
    </motion.div>
  );
}

export default function Phase4View({ result, onContinueToAnalysis, onRetry }: Phase4ViewProps) {
  const stages = result?.stages || {};
  const logs = result?.preprocessing_logs || [];
  const classify = stages.classification || {};
  const explain = stages.explainability || {};

  return (
    <div className="w-full max-w-5xl mx-auto space-y-5">
      {/* Header */}
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="hardware-card p-6 border-purple-500/20">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl flex items-center justify-center border bg-purple-500/10 border-purple-500/30">
              <Brain className="w-6 h-6 text-purple-400" />
            </div>
            <div>
              <h3 className="text-lg font-medium serif-title">Phase 4 — Recognition & Explainability</h3>
              <span className="status-label text-purple-400/80">{result?.success ? 'Classification complete' : result?.error || 'Failed'}</span>
            </div>
          </div>
          {result?.total_duration_ms && <span className="text-xs font-mono text-white/30">{result.total_duration_ms.toFixed(0)}ms</span>}
        </div>
        {result?.summary && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Pill label="Final Prediction" value={result.summary.ensemble_prediction.toUpperCase()} highlight />
            <Pill label="Confidence" value={`${(result.summary.ensemble_confidence * 100).toFixed(1)}%`} highlight />
            <Pill label="Models Used" value={result.summary.models_used.length} />
            <Pill label="Features" value={result.summary.feature_count} />
          </div>
        )}
      </motion.div>

      {/* Classification Engine */}
      <Section title="Multi-Model Classification Ensemble" icon={<Network className="w-4 h-4" />} defaultOpen>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Models */}
          <div className="space-y-3">
            <div className="text-[10px] font-mono text-purple-400 uppercase tracking-wider mb-2">Base Classifiers</div>
            {classify.models && Object.entries(classify.models).map(([name, data]: [string, any]) => (
              <div key={name} className="p-3 bg-white/[0.02] rounded-lg border border-white/5">
                <div className="flex justify-between items-center mb-2">
                  <span className="text-xs font-mono uppercase text-white/60">{name.replace('_', ' ')}</span>
                  <span className="text-xs font-mono text-[#D4AF37]">{data.prediction}</span>
                </div>
                <div className="w-full h-1.5 bg-black/50 rounded-full overflow-hidden">
                  <div 
                    className="h-full rounded-full"
                    style={{ 
                      width: `${data.confidence * 100}%`,
                      backgroundColor: data.confidence > 0.7 ? '#2ecc71' : data.confidence > 0.4 ? '#f1c40f' : '#e74c3c'
                    }}
                  />
                </div>
                <div className="flex justify-between mt-1 text-[9px] font-mono text-white/30">
                  <span>Confidence</span>
                  <span>{(data.confidence * 100).toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>

          {/* CNN & Traits */}
          <div className="space-y-6">
            <div>
              <div className="text-[10px] font-mono text-purple-400 uppercase tracking-wider mb-2">Ensemble Voting</div>
              <div className="p-4 bg-purple-500/5 rounded-xl border border-purple-500/20">
                <div className="flex items-center gap-3 mb-4">
                  <Target className="w-5 h-5 text-purple-400" />
                  <div>
                    <div className="text-sm font-bold uppercase tracking-widest text-white">{classify.ensemble?.prediction}</div>
                    <div className="text-[10px] font-mono text-white/50">Majority Vote • {(classify.ensemble?.confidence * 100).toFixed(1)}% Confidence</div>
                  </div>
                </div>
                <div className="space-y-1.5">
                  {classify.ensemble?.vote_distribution && Object.entries(classify.ensemble.vote_distribution).map(([lbl, votes]: [string, any]) => (
                    <div key={lbl} className="flex justify-between text-[10px] font-mono">
                      <span className="text-white/50">{lbl}</span>
                      <span className="text-white/80">{votes} vote{votes !== 1 && 's'}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div>
              <div className="text-[10px] font-mono text-purple-400 uppercase tracking-wider mb-2">Predicted Trait Scores</div>
              <div className="grid grid-cols-2 gap-2">
                {classify.trait_scores && Object.entries(classify.trait_scores).map(([trait, score]: [string, any]) => (
                  <Pill key={trait} label={trait} value={score} />
                ))}
              </div>
            </div>
          </div>
        </div>
      </Section>

      {/* Explainability Engine */}
      <Section title="Explainable AI (XAI) Overlays" icon={<Eye className="w-4 h-4" />} defaultOpen>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-4 mb-4">
          {explain.palm_lines?.preview_b64 && (
            <ImagePreview src={explain.palm_lines.preview_b64} label={`Detected Lines (${explain.palm_lines.significant_lines} major)`} />
          )}
          {explain.regions?.preview_b64 && (
            <ImagePreview src={explain.regions.preview_b64} label={`Segmented Regions (${explain.regions.num_regions})`} />
          )}
          {explain.contours?.preview_b64 && (
            <ImagePreview src={explain.contours.preview_b64} label="Boundary & Convex Hull" />
          )}
          {explain.heatmap?.preview_b64 && (
            <ImagePreview src={explain.heatmap.preview_b64} label="Feature Importance Heatmap" />
          )}
          {explain.confidence?.preview_b64 && (
            <ImagePreview src={explain.confidence.preview_b64} label="Real-time Confidence Gauge" accent />
          )}
        </div>
        
        {explain.heatmap?.quadrant_importance && (
          <div className="p-3 bg-white/[0.02] rounded-lg border border-white/5">
            <div className="text-[9px] font-mono text-white/40 uppercase tracking-wider mb-2">Attention Distribution (Heatmap)</div>
            <div className="grid grid-cols-4 gap-2 text-center text-[10px] font-mono">
              <div>Top-Left: <span className="text-[#D4AF37]">{explain.heatmap.quadrant_importance.top_left}%</span></div>
              <div>Top-Right: <span className="text-[#D4AF37]">{explain.heatmap.quadrant_importance.top_right}%</span></div>
              <div>Bottom-Left: <span className="text-[#D4AF37]">{explain.heatmap.quadrant_importance.bottom_left}%</span></div>
              <div>Bottom-Right: <span className="text-[#D4AF37]">{explain.heatmap.quadrant_importance.bottom_right}%</span></div>
            </div>
          </div>
        )}
      </Section>

      {/* Logs */}
      {logs.length > 0 && (
        <Section title="Processing Logs" icon={<Zap className="w-4 h-4" />}>
          <div className="space-y-1 font-mono text-[11px]">
            {logs.map((log: any, i: number) => (
              <div key={i} className="flex items-center gap-3 py-1.5 border-b border-white/5 last:border-0">
                <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${log.status === "success" ? "bg-emerald-500" : "bg-red-500"}`} />
                <span className="text-white/40 w-28 shrink-0 truncate">{log.step}</span>
                <span className="text-white/60 flex-1 truncate">{log.details}</span>
                <span className="text-white/20 shrink-0">{log.duration_ms.toFixed(0)}ms</span>
              </div>
            ))}
          </div>
        </Section>
      )}

      {/* Actions */}
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }} className="flex justify-center gap-4">
        <button onClick={onRetry} className="px-6 py-3 bg-white/5 hover:bg-white/10 rounded-full border border-white/10 transition-all text-sm font-medium">
          Start Over
        </button>
        {result?.success && (
          <button onClick={onContinueToAnalysis} className="px-8 py-3 bg-purple-600 text-white rounded-full font-bold uppercase tracking-widest hover:bg-purple-500 transition-all flex items-center gap-2 shadow-lg shadow-purple-500/20">
            <Sparkles className="w-4 h-4" /> View Final Interpretation
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </motion.div>
    </div>
  );
}
