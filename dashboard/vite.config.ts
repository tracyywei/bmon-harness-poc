import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { bmonData } from "./server/bmonData";

const harness = path.resolve(__dirname, "..");
const outRoot = path.resolve(process.env.BMON_OUT ?? path.join(harness, "out"));
const registry = path.resolve(process.env.BMON_REGISTRY ?? path.join(harness, "data/registry.json"));

export default defineConfig({
  plugins: [react(), bmonData({ harness, outRoot, registry, defaultRun: process.env.BMON_RUN })],
  server: { port: 5174 },
  preview: { port: 5174 },
});
