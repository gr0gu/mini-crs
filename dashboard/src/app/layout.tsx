import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mini-CRS // CyberGym-E2E Local Benchmark",
  description: "Lightweight local-first Cyber Reasoning System benchmark dashboard",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-dvh antialiased bg-zinc-50 text-zinc-950 dark:bg-zinc-950 dark:text-zinc-50">
        {children}
      </body>
    </html>
  );
}
