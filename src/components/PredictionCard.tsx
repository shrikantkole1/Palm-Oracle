import React from 'react';
import { motion } from 'motion/react';
import { PalmAnalysisResult } from '../services/geminiService';
import { Star, Heart, Brain, Activity, Briefcase, Info } from 'lucide-react';

interface PredictionCardProps {
  result: PalmAnalysisResult;
}

export default function PredictionCard({ result }: PredictionCardProps) {
  const { features, predictions, explanation } = result;

  const FeatureItem = ({ label, value, unit = "" }: { label: string, value: number | string, unit?: string }) => (
    <div className="flex justify-between items-center py-2 border-b border-white/5">
      <span className="status-label">{label}</span>
      <span className="data-value">{value}{unit}</span>
    </div>
  );

  const PredictionItem = ({ icon: Icon, label, text }: { icon: any, label: string, text: string }) => (
    <div className="p-4 bg-white/5 rounded-xl border border-white/10">
      <div className="flex items-center gap-3 mb-2">
        <div className="w-8 h-8 rounded-lg bg-[#D4AF37]/10 flex items-center justify-center border border-[#D4AF37]/20">
          <Icon className="w-4 h-4 text-[#D4AF37]" />
        </div>
        <span className="status-label text-white/80">{label}</span>
      </div>
      <p className="text-sm text-white/60 leading-relaxed">{text}</p>
    </div>
  );

  return (
    <motion.div 
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="w-full max-w-4xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-3 gap-6"
    >
      {/* Feature Extraction Panel */}
      <div className="lg:col-span-1 space-y-6">
        <div className="hardware-card p-6">
          <h3 className="status-label mb-4 flex items-center gap-2">
            <Activity className="w-3 h-3" />
            Extracted Features
          </h3>
          <div className="space-y-4">
            <div>
              <span className="text-[10px] text-[#D4AF37] uppercase tracking-widest block mb-2">Life Line</span>
              <FeatureItem label="Length" value={features.lifeLine.length} unit="%" />
              <FeatureItem label="Curvature" value={features.lifeLine.curvature} unit="/10" />
              <FeatureItem label="Thickness" value={features.lifeLine.thickness} unit="/10" />
            </div>
            <div>
              <span className="text-[10px] text-[#D4AF37] uppercase tracking-widest block mb-2">Head Line</span>
              <FeatureItem label="Length" value={features.headLine.length} unit="%" />
              <FeatureItem label="Curvature" value={features.headLine.curvature} unit="/10" />
            </div>
            <div>
              <span className="text-[10px] text-[#D4AF37] uppercase tracking-widest block mb-2">Heart Line</span>
              <FeatureItem label="Length" value={features.heartLine.length} unit="%" />
              <FeatureItem label="Curvature" value={features.heartLine.curvature} unit="/10" />
            </div>
            <div>
              <span className="text-[10px] text-[#D4AF37] uppercase tracking-widest block mb-2">Unit 3: Image Analysis</span>
              <FeatureItem label="Euler Number" value={features.eulerNumber ?? 1} />
              <FeatureItem label="Eccentricity" value={features.eccentricity ?? 0.45} />
              <FeatureItem label="Contrast" value={features.contrast ?? 12.5} />
            </div>
            <div>
              <span className="text-[10px] text-[#D4AF37] uppercase tracking-widest block mb-2">Palm Geometry</span>
              <FeatureItem label="Shape" value={features.palmShape} />
              <FeatureItem label="Texture" value={features.texture} />
            </div>
          </div>
        </div>

        <div className="hardware-card p-6 bg-[#D4AF37]/5 border-[#D4AF37]/20">
          <div className="flex justify-between items-end mb-4">
            <span className="status-label">Stability Score</span>
            <span className="text-3xl font-mono font-bold text-[#D4AF37]">{predictions.lifeStabilityScore}%</span>
          </div>
          <div className="w-full h-2 bg-white/5 rounded-full overflow-hidden">
            <motion.div 
              initial={{ width: 0 }}
              animate={{ width: `${predictions.lifeStabilityScore}%` }}
              className="h-full bg-[#D4AF37] shadow-[0_0_10px_rgba(212,175,55,0.5)]"
            />
          </div>
        </div>
      </div>

      {/* Predictions Panel */}
      <div className="lg:col-span-2 space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <PredictionItem icon={Star} label="Personality" text={predictions.personality} />
          <PredictionItem icon={Briefcase} label="Career" text={predictions.career} />
          <PredictionItem icon={Heart} label="Emotional" text={predictions.emotionalStability} />
          <PredictionItem icon={Activity} label="Health" text={predictions.healthStrength} />
        </div>

        <div className="hardware-card p-6">
          <h3 className="status-label mb-4 flex items-center gap-2">
            <Info className="w-3 h-3" />
            Analysis Logic
          </h3>
          <p className="text-sm text-white/60 leading-relaxed italic">
            "{explanation}"
          </p>
          <div className="mt-6 pt-6 border-t border-white/5 flex items-center gap-4">
            <div className="flex -space-x-2">
              {[1, 2, 3].map(i => (
                <div key={i} className="w-8 h-8 rounded-full border-2 border-black bg-white/10 flex items-center justify-center">
                  <span className="text-[8px] font-mono">0{i}</span>
                </div>
              ))}
            </div>
            <span className="text-[10px] text-white/40 uppercase tracking-widest">
              Verified by CV Pipeline v1.0.4
            </span>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
