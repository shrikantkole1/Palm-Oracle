import React, { useState } from 'react';
import { motion } from 'motion/react';
import {
  Fingerprint, Waves, Archive, ChevronDown, ChevronRight,
  Zap, Sparkles, BarChart3, Cpu
} from 'lucide-react';

interface Phase3ViewProps {
  result: any;
  onContinueToAnalysis: () => void;
  onRetry: () => void;
}

function ImagePreview({ src, label, accent = false }: { src: string; label: string; accent?: boolean }) {
  return (
    <div>
      <div className="text-[9px] font-mono text-white/30 uppercase tracking-wider mb-1.5 text-center truncate">{label}</div>
      <div className={`rounded-xl overflow-hidden border ${accent ? 'border-[#D4AF37]/30' : 'border-white/10'}`}>
        <img src={`data:image/jpeg;base64,${src}`} alt={label} className="w-full aspect-square object-cover" />
      </div>
    </div>
  );
}

function Pill({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="p-2.5 bg-white/[0.03] rounded-lg border border-white/5 text-center">
      <div className="text-[9px] font-mono text-white/30 uppercase tracking-wider">{label}</div>
      <div className="text-sm font-mono text-[#D4AF37] mt-0.5">{typeof value === 'number' ? value.toLocaleString() : value}</div>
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
        <span className="text-[#D4AF37]">{icon}</span>
        <h4 className="text-sm font-mono uppercase tracking-wider text-white/70 flex-1 text-left">{title}</h4>
        {open ? <ChevronDown className="w-4 h-4 text-white/30" /> : <ChevronRight className="w-4 h-4 text-white/30" />}
      </button>
      {open && <div className="px-5 pb-5 border-t border-white/5 pt-4">{children}</div>}
    </motion.div>
  );
}

export default function Phase3View({ result, onContinueToAnalysis, onRetry }: Phase3ViewProps) {
  const stages = result?.stages || {};
  const logs = result?.preprocessing_logs || [];
  const feat = stages.feature_extraction || {};
  const trans = stages.transforms || {};
  const comp = stages.compression || {};

  return (
    <div className="w-full max-w-5xl mx-auto space-y-5">
      {/* Header */}
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="hardware-card p-6">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl flex items-center justify-center border bg-purple-500/10 border-purple-500/30">
              <Cpu className="w-6 h-6 text-purple-400" />
            </div>
            <div>
              <h3 className="text-lg font-medium serif-title">Phase 3 — Features, Transforms & Compression</h3>
              <span className="status-label">{result?.success ? 'Pipeline completed' : result?.error || 'Failed'}</span>
            </div>
          </div>
          {result?.total_duration_ms && <span className="text-xs font-mono text-white/30">{result.total_duration_ms.toFixed(0)}ms</span>}
        </div>
        {result?.summary && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Pill label="Features" value={result.summary.feature_count} />
            <Pill label="Transforms" value="4 Methods" />
            <Pill label="Compression" value="5 Methods" />
            <Pill label="Engine" value="Phase 3 v1.0" />
          </div>
        )}
      </motion.div>

      {/* Feature Extraction */}
      <Section title="Feature Extraction — Boundary, Region, Texture" icon={<Fingerprint className="w-4 h-4" />} defaultOpen>
        {/* Contours & Convex Hull */}
        <div className="grid grid-cols-2 md:grid-cols-3 gap-3 mb-4">
          {feat.contours?.preview_b64 && <ImagePreview src={feat.contours.preview_b64} label={`Contours (${feat.contours.total_contours})`} />}
          {feat.convex_hull?.preview_b64 && <ImagePreview src={feat.convex_hull.preview_b64} label={`Convex Hull (solidity: ${feat.convex_hull.solidity})`} />}
          {feat.fourier_descriptors?.preview_b64 && <ImagePreview src={feat.fourier_descriptors.preview_b64} label="Fourier Descriptors" />}
        </div>

        {/* Region Properties */}
        {feat.region_properties && !feat.region_properties.error && (
          <div className="mb-4">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Region Properties</div>
            <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
              <Pill label="Area" value={feat.region_properties.area} />
              <Pill label="Euler №" value={feat.region_properties.euler_number} />
              <Pill label="Eccentricity" value={feat.region_properties.eccentricity} />
              <Pill label="Solidity" value={feat.region_properties.solidity} />
              <Pill label="Aspect Ratio" value={feat.region_properties.aspect_ratio} />
              <Pill label="Compactness" value={feat.region_properties.compactness} />
            </div>
            {feat.region_properties.preview_b64 && (
              <div className="mt-3 max-w-xs">
                <ImagePreview src={feat.region_properties.preview_b64} label="Region Overlay (centroid + bbox + orientation)" />
              </div>
            )}
          </div>
        )}

        {/* GLCM */}
        {feat.glcm && (
          <div className="mb-4">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">
              GLCM Texture — Classification: <span className="text-white/60">{feat.glcm.texture_classification}</span>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mb-3">
              <Pill label="Contrast" value={feat.glcm.overall?.contrast} />
              <Pill label="Correlation" value={feat.glcm.overall?.correlation} />
              <Pill label="Energy" value={feat.glcm.overall?.energy} />
              <Pill label="Homogeneity" value={feat.glcm.overall?.homogeneity} />
            </div>
            {feat.glcm.glcm_heatmap_b64 && (
              <div className="max-w-[200px]">
                <ImagePreview src={feat.glcm.glcm_heatmap_b64} label="GLCM Heatmap (d=1, θ=0°)" />
              </div>
            )}
          </div>
        )}

        {/* Chain Code */}
        {feat.chain_code && !feat.chain_code.error && (
          <div className="mb-4">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Freeman Chain Code</div>
            <div className="grid grid-cols-3 gap-2 mb-2">
              <Pill label="Chain Length" value={feat.chain_code.chain_length} />
              <Pill label="Dominant Dir" value={feat.chain_code.dominant_direction} />
              <Pill label="Directions" value="8-connected" />
            </div>
            <div className="p-2 bg-black/30 rounded-lg font-mono text-[10px] text-white/40 overflow-x-auto">
              [{feat.chain_code.chain_sample?.slice(0, 30).join(', ')}…]
            </div>
          </div>
        )}

        {/* Feature Vector */}
        {feat.feature_vector && (
          <div>
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">
              Combined Feature Vector ({feat.feature_vector.feature_count} dimensions)
            </div>
            <div className="flex flex-wrap gap-1">
              {feat.feature_vector.feature_labels?.map((label: string, i: number) => (
                <span key={i} className="px-2 py-0.5 bg-white/5 rounded text-[9px] font-mono text-white/40 border border-white/5">
                  {label}: {feat.feature_vector.feature_vector[i]?.toFixed?.(2) ?? feat.feature_vector.feature_vector[i]}
                </span>
              ))}
            </div>
          </div>
        )}
      </Section>

      {/* Transforms */}
      <Section title="Transform Domain — DFT, DCT, Affine, SVD" icon={<Waves className="w-4 h-4" />}>
        {/* DFT */}
        {trans.dft && (
          <div className="mb-5">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Discrete Fourier Transform</div>
            <div className="grid grid-cols-3 gap-3 mb-2">
              {trans.dft.magnitude_spectrum_b64 && <ImagePreview src={trans.dft.magnitude_spectrum_b64} label="Magnitude Spectrum" />}
              {trans.dft.phase_spectrum_b64 && <ImagePreview src={trans.dft.phase_spectrum_b64} label="Phase Spectrum" />}
              {trans.dft.filtered_b64 && <ImagePreview src={trans.dft.filtered_b64} label="LP Filtered" accent />}
            </div>
            {trans.dft.frequency_energy && (
              <div className="grid grid-cols-2 gap-2">
                <Pill label="Low Freq Energy" value={`${trans.dft.frequency_energy.low_frequency_pct}%`} />
                <Pill label="High Freq Energy" value={`${trans.dft.frequency_energy.high_frequency_pct}%`} />
              </div>
            )}
          </div>
        )}

        {/* DCT */}
        {trans.dct && (
          <div className="mb-5">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Discrete Cosine Transform</div>
            <div className="grid grid-cols-2 gap-3 mb-2">
              {trans.dct.dct_spectrum_b64 && <ImagePreview src={trans.dct.dct_spectrum_b64} label="DCT Spectrum" />}
              {trans.dct.reconstructed_95pct_b64 && <ImagePreview src={trans.dct.reconstructed_95pct_b64} label="95% Energy Recon" accent />}
            </div>
            {trans.dct.energy_compaction && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                <Pill label="90% Energy" value={`${trans.dct.energy_compaction.coeffs_for_90pct} coeffs`} />
                <Pill label="95% Energy" value={`${trans.dct.energy_compaction.coeffs_for_95pct} coeffs`} />
                <Pill label="99% Energy" value={`${trans.dct.energy_compaction.coeffs_for_99pct} coeffs`} />
                <Pill label="Ratio (95%)" value={`${trans.dct.energy_compaction.compression_ratio_95pct}:1`} />
              </div>
            )}
          </div>
        )}

        {/* Affine */}
        {trans.affine?.transformations && (
          <div className="mb-5">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">
              Affine Transforms (detected angle: {trans.affine.detected_angle}°)
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {Object.entries(trans.affine.transformations).map(([key, data]: [string, any]) => (
                data?.preview_b64 && <ImagePreview key={key} src={data.preview_b64} label={key} />
              ))}
            </div>
          </div>
        )}

        {/* SVD */}
        {trans.svd && (
          <div>
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Singular Value Decomposition</div>
            {trans.svd.reconstructions && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-2">
                {Object.entries(trans.svd.reconstructions).map(([key, data]: [string, any]) => (
                  data?.preview_b64 && (
                    <div key={key}>
                      <ImagePreview src={data.preview_b64} label={`Rank ${data.rank} (${data.energy_captured}%)`} />
                      <div className="text-[9px] font-mono text-white/20 text-center mt-1">PSNR: {data.psnr_db}dB</div>
                    </div>
                  )
                ))}
              </div>
            )}
            {trans.svd.energy_ranks && (
              <div className="grid grid-cols-3 gap-2">
                <Pill label="90% Rank" value={trans.svd.energy_ranks.rank_for_90pct} />
                <Pill label="95% Rank" value={trans.svd.energy_ranks.rank_for_95pct} />
                <Pill label="Full Rank" value={trans.svd.full_rank} />
              </div>
            )}
          </div>
        )}
      </Section>

      {/* Compression */}
      <Section title="Compression — JPEG, RLE, Huffman, Quantization" icon={<Archive className="w-4 h-4" />}>
        {/* JPEG Benchmark */}
        {comp.jpeg && (
          <div className="mb-5">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">
              JPEG Quality Sweep (optimal: Q{comp.jpeg.optimal_quality})
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-[10px] font-mono">
                <thead>
                  <tr className="text-white/30 border-b border-white/10">
                    <th className="text-left py-1.5 px-2">Quality</th>
                    <th className="text-right py-1.5 px-2">Size</th>
                    <th className="text-right py-1.5 px-2">Ratio</th>
                    <th className="text-right py-1.5 px-2">PSNR</th>
                    <th className="text-right py-1.5 px-2">Reduction</th>
                  </tr>
                </thead>
                <tbody>
                  {comp.jpeg.quality_sweep?.map((row: any) => (
                    <tr key={row.quality} className={`border-b border-white/5 ${row.quality === comp.jpeg.optimal_quality ? 'text-[#D4AF37]' : 'text-white/50'}`}>
                      <td className="py-1.5 px-2">Q{row.quality}</td>
                      <td className="text-right py-1.5 px-2">{(row.compressed_bytes / 1024).toFixed(1)}KB</td>
                      <td className="text-right py-1.5 px-2">{row.compression_ratio}:1</td>
                      <td className="text-right py-1.5 px-2">{row.psnr_db}dB</td>
                      <td className="text-right py-1.5 px-2">{row.size_reduction_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* RLE & Huffman */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5">
          {comp.rle && (
            <div className="p-3 bg-white/[0.02] rounded-lg border border-white/5">
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Run Length Encoding</div>
              <div className="grid grid-cols-2 gap-2">
                <Pill label="Ratio" value={`${comp.rle.compression_ratio}:1`} />
                <Pill label="Total Runs" value={comp.rle.total_runs} />
                <Pill label="Avg Run" value={comp.rle.avg_run_length} />
                <Pill label="Max Run" value={comp.rle.max_run_length} />
              </div>
            </div>
          )}
          {comp.huffman && (
            <div className="p-3 bg-white/[0.02] rounded-lg border border-white/5">
              <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Huffman Coding</div>
              <div className="grid grid-cols-2 gap-2">
                <Pill label="Ratio" value={`${comp.huffman.compression_ratio}:1`} />
                <Pill label="Entropy" value={`${comp.huffman.entropy} bits`} />
                <Pill label="Avg Code" value={`${comp.huffman.avg_code_length} bits`} />
                <Pill label="Efficiency" value={`${comp.huffman.efficiency}%`} />
              </div>
            </div>
          )}
        </div>

        {/* Scalar Quantization */}
        {comp.scalar_quantization?.quantization_results && (
          <div className="mb-5">
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Scalar Quantization</div>
            <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
              {comp.scalar_quantization.quantization_results.map((q: any) => (
                q.preview_b64 && (
                  <div key={q.levels}>
                    <ImagePreview src={q.preview_b64} label={`${q.levels} levels`} />
                    <div className="text-[9px] font-mono text-white/20 text-center mt-1">PSNR: {q.psnr_db}dB</div>
                  </div>
                )
              ))}
            </div>
          </div>
        )}

        {/* Vector Quantization */}
        {comp.vector_quantization?.codebook_results && (
          <div>
            <div className="text-[10px] font-mono text-[#D4AF37] uppercase tracking-wider mb-2">Vector Quantization (block={comp.vector_quantization.block_size})</div>
            <div className="grid grid-cols-3 gap-3">
              {comp.vector_quantization.codebook_results.map((vq: any) => (
                vq.preview_b64 && (
                  <div key={vq.codebook_size}>
                    <ImagePreview src={vq.preview_b64} label={`K=${vq.codebook_size}`} />
                    <div className="text-[9px] font-mono text-white/20 text-center mt-1">
                      {vq.compression_ratio}:1 · {vq.psnr_db}dB
                    </div>
                  </div>
                )
              ))}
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
          <button onClick={onContinueToAnalysis} className="px-8 py-3 bg-[#D4AF37] text-black rounded-full font-bold uppercase tracking-widest hover:bg-[#D4AF37]/90 transition-all flex items-center gap-2">
            <Sparkles className="w-4 h-4" /> Continue to AI Analysis
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </motion.div>
    </div>
  );
}
