import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RetinaLens | Explainable AI Retinal Screening Risk Platform",
  description: "Academic retinal screening research workspace",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
