import React, { useState } from 'react';
import { motion } from 'motion/react';
import {
  Layers, Image, Filter, Scissors, Shield,
  ChevronDown, ChevronRight, Zap, Eye
} from 'lucide-react';

interface Phase2ViewProps {
  result: any;
  onContinueToPhase3: () => void;
  onRetry: () => void;
}

function ImagePreview({ src, label, accent = false }: { src: string; label: string; accent?: boolean }) {
  return (
    <div>
      <div className="text-[10px] font-mono text-white/30 uppercase tracking-wider mb-1.5 text-center truncate">
        {label}
      </div>
      <div className={`rounded-xl overflow-hidden border ${accent ? 'border-[#D4AF37]/30' : 'border-white/10'}`}>
        <img
          src={`data:image/jpeg;base64,${src}`}
          alt={label}
          className="w-full aspect-square object-cover"
        />
      </div>
    </div>
  );
}

function CollapsibleSection({ title, icon, children, defaultOpen = false }: {
  title: string; icon: React.ReactNode; children: React.ReactNode; defaultOpen?: boolean;
}) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="hardware-card overflow-hidden"
    >
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="w-full p-5 flex items-center gap-3 hover:bg-white/[0.02] transition-colors"
      >
        <span className="text-[#D4AF37]">{icon}</span>
        <h4 className="text-sm font-mono uppercase tracking-wider text-white/70 flex-1 text-left">{title}</h4>
        {isOpen ? <ChevronDown className="w-4 h-4 text-white/30" /> : <ChevronRight className="w-4 h-4 text-white/30" />}
      </button>
      {isOpen && <div className="px-5 pb-5 border-t border-white/5 pt-4">{children}</div>}
    </motion.div>
  );
}

function MetricPill({ label, value, unit }: { label: string; value: string | number; unit?: string }) {
  return (
    <div className="p-2.5 bg-white/[0.03] rounded-lg border border-white/5 text-center">
      <div className="text-[9px] font-mono text-white/30 uppercase tracking-wider">{label}</div>
      <div className="text-sm font-mono text-[#D4AF37] mt-0.5">{value}</div>
      {unit && <div className="text-[9px] text-white/20">{unit}</div>}
    </div>
  );
}

export default function Phase2View({ result, onContinueToPhase3, onRetry }: Phase2ViewProps) {
  const stages = result?.stages || {};
  const outputs = result?.outputs || {};
  const logs = result?.preprocessing_logs || [];

  return (
    <div className="w-full max-w-5xl mx-auto space-y-5">
      {/* ── Header ─────────────────────────────────────── */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="hardware-card p-6"
      >
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className={`w-12 h-12 rounded-xl flex items-center justify-center border ${
              result?.success ? "bg-emerald-500/10 border-emerald-500/30" : "bg-red-500/10 border-red-500/30"
            }`}>
              <Layers className={`w-6 h-6 ${result?.success ? "text-emerald-400" : "text-red-400"}`} />
            </div>
            <div>
              <h3 className="text-lg font-medium serif-title">Phase 2 — Enhancement & Segmentation</h3>
              <span className="status-label">
                {result?.success ? "Pipeline completed successfully" : (result?.error || "Pipeline failed")}
              </span>
            </div>
          </div>
          {result?.total_duration_ms && (
            <span className="text-xs font-mono text-white/30">{result.total_duration_ms.toFixed(0)}ms</span>
          )}
        </div>

        {/* Pipeline stage outputs */}
        {outputs.original_b64 && (
          <div className="grid grid-cols-3 md:grid-cols-6 gap-3">
            <ImagePreview src={outputs.original_b64} label="Original" />
            {outputs.enhanced_b64 && <ImagePreview src={outputs.enhanced_b64} label="Enhanced" />}
            {outputs.filtered_b64 && <ImagePreview src={outputs.filtered_b64} label="Filtered" />}
            {outputs.sharpened_b64 && <ImagePreview src={outputs.sharpened_b64} label="Sharpened" />}
            {outputs.palm_mask_b64 && <ImagePreview src={outputs.palm_mask_b64} label="Palm Mask" />}
            {outputs.isolated_palm_b64 && <ImagePreview src={outputs.isolated_palm_b64} label="Isolated" accent />}
          </div>
        )}
      </motion.div>

      {/* ── Enhancement Stage ────────────────────────────── */}
      {stages.enhancement && (
        <CollapsibleSection title="Stage 1 — Enhancement (Unit 2)" icon={<Image className="w-4 h-4" />} defaultOpen>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(stages.enhancement).map(([key, data]: [string, any]) => {
              if (!data?.preview_b64) return null;
              return (
                <div key={key}>
                  <div className="text-[9px] font-mono text-white/40 uppercase tracking-wider mb-1 truncate">{data.operation || data.method || key}</div>
                  <div className="rounded-lg overflow-hidden border border-white/10">
                    <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                  </div>
                  {data.description && <p className="text-[10px] text-white/30 mt-1 line-clamp-2">{data.description}</p>}
                </div>
              );
            })}
          </div>
          {/* Bit plane slicing */}
          {stages.enhancement.bit_plane_slicing?.planes && (
            <div className="mt-4">
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Bit-Plane Decomposition</div>
              <div className="grid grid-cols-3 md:grid-cols-5 gap-2">
                {stages.enhancement.bit_plane_slicing.planes.map((plane: any) => (
                  <div key={plane.bit}>
                    <div className="rounded-lg overflow-hidden border border-white/10">
                      <img src={`data:image/jpeg;base64,${plane.preview_b64}`} alt={plane.label} className="w-full aspect-square object-cover" />
                    </div>
                    <div className="text-[9px] font-mono text-white/30 mt-1 text-center">{plane.label}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </CollapsibleSection>
      )}

      {/* ── Filtering Stage ──────────────────────────────── */}
      {stages.filtering && (
        <CollapsibleSection title="Stage 2 — Noise Reduction & Filtering" icon={<Filter className="w-4 h-4" />}>
          {/* Noise analysis */}
          {stages.filtering.noise_analysis && (
            <div className="grid grid-cols-2 md:grid-cols-5 gap-2 mb-4">
              <MetricPill label="Noise Type" value={stages.filtering.noise_analysis.noise_type} />
              <MetricPill label="Noise Level" value={stages.filtering.noise_analysis.noise_level} />
              <MetricPill label="Noise σ" value={stages.filtering.noise_analysis.estimated_noise_sigma} />
              <MetricPill label="SNR" value={`${stages.filtering.noise_analysis.snr_db} dB`} />
              <MetricPill label="S&P Ratio" value={stages.filtering.noise_analysis.salt_pepper_ratio} />
            </div>
          )}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(stages.filtering).map(([key, data]: [string, any]) => {
              if (!data?.preview_b64 || key === 'noise_analysis') return null;
              return (
                <div key={key}>
                  <div className="text-[9px] font-mono text-white/40 uppercase tracking-wider mb-1">{data.filter || key}</div>
                  <div className="rounded-lg overflow-hidden border border-white/10">
                    <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                  </div>
                  {data.description && <p className="text-[10px] text-white/30 mt-1 line-clamp-2">{data.description}</p>}
                </div>
              );
            })}
          </div>
        </CollapsibleSection>
      )}

      {/* ── Sharpening Stage ─────────────────────────────── */}
      {stages.sharpening && (
        <CollapsibleSection title="Stage 3 — Image Sharpening" icon={<Eye className="w-4 h-4" />}>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(stages.sharpening).map(([key, data]: [string, any]) => {
              if (!data?.preview_b64) return null;
              return (
                <div key={key}>
                  <div className="text-[9px] font-mono text-white/40 uppercase tracking-wider mb-1">{data.method || key}</div>
                  <div className="rounded-lg overflow-hidden border border-white/10">
                    <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                  </div>
                  {data.formula && <div className="text-[9px] font-mono text-[#D4AF37]/60 mt-1">{data.formula}</div>}
                </div>
              );
            })}
          </div>
        </CollapsibleSection>
      )}

      {/* ── Segmentation Stage ───────────────────────────── */}
      {stages.segmentation && (
        <CollapsibleSection title="Stage 4 — Segmentation & Palm Isolation" icon={<Scissors className="w-4 h-4" />} defaultOpen>
          {/* Thresholding */}
          <div className="mb-4">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Thresholding Methods</div>
            <div className="grid grid-cols-3 gap-3">
              {['global_threshold', 'adaptive_threshold', 'otsu_threshold'].map((key) => {
                const data = stages.segmentation[key];
                if (!data?.preview_b64) return null;
                return (
                  <div key={key}>
                    <div className="rounded-lg overflow-hidden border border-white/10">
                      <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                    </div>
                    <div className="text-[9px] font-mono text-white/40 mt-1 text-center">{data.method}</div>
                    {data.foreground_pct && <div className="text-[9px] font-mono text-white/20 text-center">FG: {data.foreground_pct}%</div>}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Edge Detection */}
          <div className="mb-4">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Edge-Based Segmentation</div>
            <div className="grid grid-cols-3 gap-3">
              {['canny', 'sobel', 'prewitt'].map((key) => {
                const data = stages.segmentation[key];
                if (!data?.preview_b64) return null;
                return (
                  <div key={key}>
                    <div className="rounded-lg overflow-hidden border border-white/10">
                      <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                    </div>
                    <div className="text-[9px] font-mono text-white/40 mt-1 text-center">{data.method}</div>
                    {data.edge_pixel_pct && <div className="text-[9px] font-mono text-white/20 text-center">Edges: {data.edge_pixel_pct}%</div>}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Watershed */}
          {stages.segmentation.watershed && (
            <div className="mb-4">
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Watershed Segmentation</div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {stages.segmentation.watershed.threshold_b64 && <ImagePreview src={stages.segmentation.watershed.threshold_b64} label="Otsu Threshold" />}
                {stages.segmentation.watershed.distance_transform_b64 && <ImagePreview src={stages.segmentation.watershed.distance_transform_b64} label="Distance Transform" />}
                {stages.segmentation.watershed.overlay_b64 && <ImagePreview src={stages.segmentation.watershed.overlay_b64} label="Watershed Overlay" />}
                {stages.segmentation.watershed.region_map_b64 && <ImagePreview src={stages.segmentation.watershed.region_map_b64} label="Region Map" />}
              </div>
              <div className="text-[10px] text-white/30 mt-2">
                {stages.segmentation.watershed.num_regions} regions detected via marker-based watershed
              </div>
            </div>
          )}

          {/* Morphology */}
          {stages.segmentation.morphology && (
            <div className="mb-4">
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Morphological Operations</div>
              <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                {['original', 'erosion', 'dilation', 'opening', 'closing'].map((key) => {
                  const data = stages.segmentation.morphology[key];
                  if (!data?.preview_b64) return null;
                  return (
                    <div key={key}>
                      <div className="rounded-lg overflow-hidden border border-white/10">
                        <img src={`data:image/jpeg;base64,${data.preview_b64}`} alt={key} className="w-full aspect-square object-cover" />
                      </div>
                      <div className="text-[9px] font-mono text-white/40 mt-1 text-center">{data.operation}</div>
                      {data.formula && <div className="text-[9px] font-mono text-[#D4AF37]/50 text-center">{data.formula}</div>}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Palm Isolation */}
          {stages.segmentation.palm_isolation && (
            <div>
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Final Palm Isolation</div>
              <div className="grid grid-cols-2 gap-4">
                {stages.segmentation.palm_isolation.mask_b64 && (
                  <ImagePreview src={stages.segmentation.palm_isolation.mask_b64} label="Cleaned Mask" />
                )}
                {stages.segmentation.palm_isolation.isolated_palm_b64 && (
                  <ImagePreview src={stages.segmentation.palm_isolation.isolated_palm_b64} label="Isolated Palm" accent />
                )}
              </div>
            </div>
          )}
        </CollapsibleSection>
      )}

      {/* ── Pipeline Logs ──────────────────────────────── */}
      {logs.length > 0 && (
        <CollapsibleSection title="Processing Logs" icon={<Zap className="w-4 h-4" />}>
          <div className="space-y-1 font-mono text-[11px]">
            {logs.map((log: any, i: number) => (
              <div key={i} className="flex items-center gap-3 py-1.5 border-b border-white/5 last:border-0">
                <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  log.status === "success" ? "bg-emerald-500" : "bg-red-500"
                }`} />
                <span className="text-white/40 w-28 shrink-0 truncate">{log.step}</span>
                <span className="text-white/60 flex-1 truncate">{log.details}</span>
                <span className="text-white/20 shrink-0">{log.duration_ms.toFixed(0)}ms</span>
              </div>
            ))}
          </div>
        </CollapsibleSection>
      )}

      {/* ── Action Buttons ────────────────────────────── */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.3 }}
        className="flex justify-center gap-4"
      >
        <button
          onClick={onRetry}
          className="px-6 py-3 bg-white/5 hover:bg-white/10 rounded-full border border-white/10 transition-all text-sm font-medium"
        >
          Re-upload Image
        </button>
        {result?.success && (
          <button
            onClick={onContinueToPhase3}
            className="px-8 py-3 bg-[#D4AF37] text-black rounded-full font-bold uppercase tracking-widest hover:bg-[#D4AF37]/90 transition-all flex items-center gap-2"
          >
            Phase 3: Features & Transforms
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </motion.div>
    </div>
  );
}
