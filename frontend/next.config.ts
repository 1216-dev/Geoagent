import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // API routes proxy to BACKEND_URL at runtime — no rewrites needed.
  // Set BACKEND_URL in Vercel Environment Variables for production.
};

export default nextConfig;
