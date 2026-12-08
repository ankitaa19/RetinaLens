import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RetinaIQ | Retinal Screening Risk Platform",
  description: "Retinal screening research workspace",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
