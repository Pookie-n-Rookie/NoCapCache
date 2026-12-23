import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";

const body = Inter({ subsets: ["latin"], variable: "--font-body" });
const head = Space_Grotesk({ subsets: ["latin"], variable: "--font-head" });
const code = JetBrains_Mono({ subsets: ["latin"], variable: "--font-code" });

export const metadata: Metadata = {
  title: "NoCapCache: how little memory does each instrument need?",
  description: "A C++ serving engine for many small streaming transformers: KV cache, int8, page pool, eviction, sharding and bursts, with measured results.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="dark" className={`${body.variable} ${head.variable} ${code.variable}`}>
      <body>{children}</body>
    </html>
  );
}
