import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NoCapCache: how little memory does each instrument need?",
  description: "A C++ serving engine for many small streaming transformers: KV cache, int8, page pool, eviction, sharding and bursts, with measured results.",
};

// Sets the theme before the first paint so the page never flashes the wrong colours.
const themeScript = `try{var t=localStorage.getItem('nc-theme');if(t)document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: themeScript }} /></head>
      <body>{children}</body>
    </html>
  );
}
