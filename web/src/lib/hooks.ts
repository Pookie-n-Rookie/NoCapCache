"use client";
import { useEffect, useRef, useState } from "react";

// Width of an element, kept up to date, so charts draw at real pixel size and text stays crisp.
export function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(ref.current);
    setW(Math.floor(ref.current.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

// Calls fn every `ms` while `on` is true.
export function useTicker(on: boolean, ms: number, fn: () => void) {
  const f = useRef(fn);
  f.current = fn;
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => f.current(), ms);
    return () => clearInterval(id);
  }, [on, ms]);
}

export function useReducedMotion() {
  const [r, setR] = useState(false);
  useEffect(() => { setR(matchMedia("(prefers-reduced-motion: reduce)").matches); }, []);
  return r;
}
