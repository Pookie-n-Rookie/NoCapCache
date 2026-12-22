import type { NextConfig } from "next";

// A fully static site: `next build` writes ./out, which opens from any static host or straight from disk.
const config: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
};

export default config;
