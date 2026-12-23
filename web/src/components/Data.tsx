"use client";
import { motion } from "framer-motion";
import { useEffect } from "react";
import { Bursts, Cliff, LiveStream, QualityTable } from "./DataPanels";
import { Eviction } from "./Eviction";
import { Scaling } from "./Scaling";

const H = ({ children }: { children: string }) => <h2 className="mb-3 mt-10 text-xl font-bold tracking-tight">{children}</h2>;

// Every measured result, flat on purpose so that values can be read and compared.
export function Data({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [onClose]);
  return (
    <motion.div initial={{ opacity: 0, y: 40 }} animate={{ opacity: 1, y: 0 }} role="dialog" aria-label="measured data" className="absolute inset-0 z-50 overflow-y-auto bg-bg">
      <div className="sticky top-0 z-10 flex items-center justify-between border-b border-line bg-bg/90 px-5 py-3 backdrop-blur sm:px-8">
        <span className="font-display font-bold">Measured data</span>
        <button onClick={onClose} className="rounded-lg border border-line px-4 py-1.5 text-sm hover:border-s1">Close</button>
      </div>
      <div className="mx-auto max-w-[1100px] px-4 pb-16 sm:px-8">
        <H>Memory against quality</H><QualityTable />
        <H>Latency as instruments are added</H><Cliff />
        <H>Which trades to keep</H><Eviction />
        <H>More worker cores</H><Scaling />
        <H>Staleness under bursts</H><Bursts />
        <H>Recorded metrics stream</H><LiveStream />
        <p className="mt-10 text-[13px] leading-relaxed text-muted">Numbers and model weights come from this project&apos;s own work on Binance Vision public market data (CC BY-NC-SA 4.0), shared with attribution under the same non-commercial licence. Not affiliated with or endorsed by Binance.</p>
      </div>
    </motion.div>
  );
}
