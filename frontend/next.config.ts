import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The local launcher binds to 127.0.0.1; allow only the equivalent local
  // hostname for development assets rather than disabling origin protection.
  allowedDevOrigins: ["127.0.0.1", "localhost"],
};

export default nextConfig;
