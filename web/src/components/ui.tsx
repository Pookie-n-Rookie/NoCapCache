"use client";
import katex from "katex";
import { motion } from "framer-motion";
import { ReactNode, useMemo } from "react";

export function Reveal({ children, delay = 0, className = "" }: { children: ReactNode; delay?: number; className?: string }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y: 22 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-60px" }} transition={{ duration: 0.55, delay, ease: "easeOut" }}>
      {children}
    </motion.div>
  );
}

export function Section({ id, kicker, title, lead, children }: { id: string; kicker: string; title: string; lead?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="mx-auto max-w-[1180px] px-5 py-14 sm:px-8 sm:py-20">
      <Reveal>
        <p className="mb-2 font-mono text-xs uppercase tracking-[.18em] text-s1">{kicker}</p>
        <h2 className="max-w-[24ch] text-3xl font-bold tracking-tight sm:text-5xl">{title}</h2>
        {lead && <p className="mt-4 max-w-[68ch] text-base leading-relaxed text-muted sm:text-lg">{lead}</p>}
      </Reveal>
      <div className="mt-9">{children}</div>
    </section>
  );
}

export function Tex({ children, display = false }: { children: string; display?: boolean }) {
  const html = useMemo(() => katex.renderToString(children, { displayMode: display, throwOnError: false, output: "html" }), [children, display]);
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Seg<T extends string | number>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { v: T; label: string }[] }) {
  return (
    <div className="inline-flex gap-0.5 rounded-xl bg-card2 p-1 text-sm">
      {options.map((o) => (
        <button key={String(o.v)} onClick={() => onChange(o.v)} className={`rounded-lg px-3 py-1.5 transition ${o.v === value ? "bg-card font-medium text-fg shadow-sm" : "text-muted hover:text-fg"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Slider({ label, value, min, max, step = 1, onChange, show }: { label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; show?: string }) {
  return (
    <label className="block text-sm">
      <span className="mb-1 flex justify-between text-muted"><span>{label}</span><span className="font-mono text-fg">{show ?? value}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Btn({ children, onClick, on = false }: { children: ReactNode; onClick: () => void; on?: boolean }) {
  return (
    <button onClick={onClick} className={`rounded-xl border px-4 py-2 text-sm font-medium transition ${on ? "border-s1 bg-s1/10 text-s1" : "border-line bg-card hover:bg-card2"}`}>
      {children}
    </button>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="mt-4 max-w-[80ch] text-[13px] leading-relaxed text-muted">{children}</p>;
}

export function Tip({ tip }: { tip: { x: number; y: number; html: ReactNode } | null }) {
  if (!tip) return null;
  return (
    <div className="pointer-events-none fixed z-50 rounded-xl border border-line bg-card px-3 py-2 text-[12.5px] leading-relaxed shadow-xl" style={{ left: Math.min(tip.x + 16, (typeof window !== "undefined" ? window.innerWidth : 1200) - 260), top: Math.max(8, tip.y - 70) }}>
      {tip.html}
    </div>
  );
}
