import React, { useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Sparkles, Info, AlertTriangle, RefreshCw } from 'lucide-react';
import PalmAnalysis from './components/PalmAnalysis';
import PredictionCard from './components/PredictionCard';
import LandingPage from './components/LandingPage';
import { PalmAnalysisResult } from './services/geminiService';

export default function App() {
  const [result, setResult] = useState<PalmAnalysisResult | null>(null);
  const [showDisclaimer, setShowDisclaimer] = useState(true);
  const [started, setStarted] = useState(false);

  const resetAnalysis = () => {
    setResult(null);
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="p-6 border-b border-[#D4AF37]/10 flex justify-between items-center bg-black/40 backdrop-blur-md sticky top-0 z-50">
        <div className="flex items-center gap-3 cursor-pointer" onClick={() => { setStarted(false); setResult(null); }}>
          <div className="w-10 h-10 rounded-xl bg-[#D4AF37]/10 flex items-center justify-center border border-[#D4AF37]/30">
            <Sparkles className="w-5 h-5 text-[#D4AF37]" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight serif-title">Palm Oracle</h1>
            <span className="status-label text-[#D4AF37]">Astrology & Palmistry Engine</span>
          </div>
        </div>
        <div className="hidden md:flex items-center gap-6">
          <nav className="flex gap-4">
            <button className="status-label hover:text-[#D4AF37] transition-colors">How it works</button>
            <button className="status-label hover:text-[#D4AF37] transition-colors">Privacy</button>
          </nav>
          <div className="h-6 w-px bg-white/10" />
          <button className="status-label flex items-center gap-2">
            <Info className="w-3 h-3" />
            v3.0.0
          </button>
        </div>
      </header>

      <main className="flex-1 py-12 px-6">
        <AnimatePresence mode="wait">
          {!started ? (
            <motion.div
              key="landing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.5 }}
            >
              <LandingPage onStart={() => setStarted(true)} />
            </motion.div>
          ) : !result ? (
            <motion.div
              key="analysis"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
            >
              <div className="text-center mb-12">
                <h2 className="text-4xl font-bold mb-4 tracking-tighter serif-title">Decode Your Destiny</h2>
                <p className="text-white/40 max-w-md mx-auto font-light">Position your hand clearly. Our advanced computer vision pipeline will extract geometric features from your palm.</p>
              </div>
              <PalmAnalysis onResult={setResult} />
            </motion.div>
          ) : (
            <motion.div
              key="result"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="space-y-8"
            >
              <div className="flex justify-center mb-8">
                <button 
                  onClick={resetAnalysis}
                  className="flex items-center gap-2 px-6 py-3 bg-white/5 hover:bg-white/10 rounded-full border border-white/10 transition-all status-label"
                >
                  <RefreshCw className="w-4 h-4" />
                  New Scan
                </button>
              </div>
              <PredictionCard result={result} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Disclaimer Modal */}
      <AnimatePresence>
        {showDisclaimer && (
          <motion.div 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/80 backdrop-blur-md z-[100] flex items-center justify-center p-6"
          >
            <motion.div 
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              className="hardware-card max-w-md p-8 text-center"
            >
              <div className="w-16 h-16 rounded-full bg-yellow-500/10 flex items-center justify-center mx-auto mb-6 border border-yellow-500/20">
                <AlertTriangle className="w-8 h-8 text-yellow-500" />
              </div>
              <h3 className="text-2xl font-bold mb-4 serif-title">Ethical & Scientific Disclaimer</h3>
              <p className="text-white/60 text-sm leading-relaxed mb-8 font-light">
                Palmistry is a traditional practice and is not scientifically proven. This application uses AI to analyze palm patterns for entertainment and self-reflection purposes only. It should not be used for medical, financial, or legal decisions.
              </p>
              <button 
                onClick={() => setShowDisclaimer(false)}
                className="w-full py-4 bg-[#D4AF37] text-black rounded-xl font-bold uppercase tracking-widest hover:bg-[#D4AF37]/90 transition-all"
              >
                I Understand
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Footer */}
      <footer className="p-12 border-t border-[#D4AF37]/10 bg-black/40">
        <div className="max-w-7xl mx-auto grid grid-cols-1 md:grid-cols-4 gap-12">
          <div className="md:col-span-2">
            <div className="flex items-center gap-3 mb-6">
              <Sparkles className="w-6 h-6 text-[#D4AF37]" />
              <h2 className="text-xl font-bold tracking-tight serif-title">Palm Oracle</h2>
            </div>
            <p className="text-sm text-white/40 max-w-sm leading-relaxed font-light">
              Combining ancient wisdom with modern computer vision. Our system uses watershed segmentation and Canny edge detection to map the intricate topography of the human hand.
            </p>
          </div>
          <div>
            <h4 className="status-label mb-6 text-[#D4AF37]">Technology</h4>
            <ul className="space-y-4 text-sm text-white/40 font-light">
              <li>OpenCV Pipeline</li>
              <li>Watershed Segmentation</li>
              <li>Neural Feature Extraction</li>
              <li>Rule-based Reasoning</li>
            </ul>
          </div>
          <div>
            <h4 className="status-label mb-6 text-[#D4AF37]">Connect</h4>
            <ul className="space-y-4 text-sm text-white/40 font-light">
              <li>API Documentation</li>
              <li>Research Paper</li>
              <li>Privacy Policy</li>
              <li>Terms of Service</li>
            </ul>
          </div>
        </div>
        <div className="mt-12 pt-12 border-t border-[#D4AF37]/10 flex flex-col md:flex-row justify-between items-center gap-6">
          <span className="text-[10px] text-white/20 uppercase tracking-widest">© 2026 Palm Oracle Systems. All rights reserved.</span>
          <div className="flex gap-6">
            <div className="w-2 h-2 rounded-full bg-green-500" />
            <span className="text-[10px] text-white/20 uppercase tracking-widest">System Status: Operational</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
