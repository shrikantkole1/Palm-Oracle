import React from 'react';
import { motion } from 'motion/react';
import { Sparkles, Scan, Brain, ArrowRight } from 'lucide-react';

interface LandingPageProps {
  onStart: () => void;
}

export default function LandingPage({ onStart }: LandingPageProps) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[80vh] px-6 text-center">
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 1, ease: "easeOut" }}
        className="max-w-3xl mx-auto"
      >
        <div className="inline-flex items-center gap-2 px-4 py-2 mb-8 glass-pill status-label">
          <Sparkles className="w-3 h-3 text-[#D4AF37]" />
          <span className="text-[#D4AF37]">The Future of Palmistry</span>
        </div>
        
        <h1 className="text-6xl md:text-8xl font-light mb-6 serif-title tracking-tight leading-none">
          Palm <span className="gold-gradient-text italic">Oracle</span>
        </h1>
        
        <p className="text-lg md:text-xl text-white/60 mb-12 max-w-2xl mx-auto font-light leading-relaxed">
          Unlock the secrets etched in your hands. Our advanced computer vision pipeline analyzes the geometric topography of your palm, combining ancient wisdom with state-of-the-art machine learning.
        </p>

        <motion.button
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          onClick={onStart}
          className="group relative inline-flex items-center gap-4 px-8 py-4 bg-[#D4AF37] text-black rounded-full font-medium uppercase tracking-widest overflow-hidden"
        >
          <span className="relative z-10">Consult the Oracle</span>
          <ArrowRight className="w-5 h-5 relative z-10 group-hover:translate-x-1 transition-transform" />
          <div className="absolute inset-0 bg-white/20 translate-y-full group-hover:translate-y-0 transition-transform duration-300 ease-out" />
        </motion.button>
      </motion.div>

      <motion.div 
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.8, duration: 1 }}
        className="grid grid-cols-1 md:grid-cols-3 gap-8 mt-24 max-w-5xl mx-auto text-left"
      >
        <div className="hardware-card p-8">
          <Scan className="w-8 h-8 text-[#D4AF37] mb-6" />
          <h3 className="text-xl font-medium mb-3 serif-title">Precision Scanning</h3>
          <p className="text-sm text-white/50 leading-relaxed">
            Utilizing YCbCr color models and histogram equalization to isolate and enhance the intricate lines of your palm with mathematical precision.
          </p>
        </div>
        <div className="hardware-card p-8">
          <Brain className="w-8 h-8 text-[#D4AF37] mb-6" />
          <h3 className="text-xl font-medium mb-3 serif-title">Neural Extraction</h3>
          <p className="text-sm text-white/50 leading-relaxed">
            Extracting complex features like Euler numbers, eccentricity, and GLCM contrast to map your unique biological signature.
          </p>
        </div>
        <div className="hardware-card p-8">
          <Sparkles className="w-8 h-8 text-[#D4AF37] mb-6" />
          <h3 className="text-xl font-medium mb-3 serif-title">Astrological Synthesis</h3>
          <p className="text-sm text-white/50 leading-relaxed">
            Translating geometric data into profound astrological insights, revealing patterns in your personality, career, and destiny.
          </p>
        </div>
      </motion.div>
    </div>
  );
}
