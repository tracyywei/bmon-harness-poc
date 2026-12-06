import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin, ViteDevServer, PreviewServer } from "vite";

const WATCHED = new Set(["papers.jsonl", "leaderboards.json", "claims.jsonl", "log.txt", "seen.json", "reviews.json", "report.json"]);

export interface BmonDataOptions {
  harness: string;
  outRoot: string;
  registry: string;
  defaultRun?: string;
}

interface Found {
  id: string;
  run: string;
  bench: string;
  dir: string;
}

function discover(outRoot: string, depth = 3): Found[] {
  const found: Found[] = [];
  const walk = (dir: string, d: number) => {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    if (entries.some((e) => e.isFile() && e.name === "leaderboards.json")) {
      const rel = path.relative(outRoot, dir).split(path.sep).join("/");
      const run = path.posix.dirname(rel);
      found.push({ id: rel, run, bench: path.posix.basename(rel), dir });
      return;
    }
    if (d === 0) return;
    for (const e of entries) if (e.isDirectory() && !e.name.startsWith(".")) walk(path.join(dir, e.name), d - 1);
  };
  walk(outRoot, depth);
  return found.sort((a, b) => a.id.localeCompare(b.id));
}

const readJson = <T>(file: string, fallback: T): T => {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8")) as T;
  } catch {
    return fallback;
  }
};

const readJsonl = (file: string): unknown[] => {
  try {
    return fs
      .readFileSync(file, "utf8")
      .split("\n")
      .filter((l) => l.trim())
      .map((l) => JSON.parse(l));
  } catch {
    return [];
  }
};

const mtime = (file: string) => {
  try {
    return fs.statSync(file).mtimeMs;
  } catch {
    return 0;
  }
};

const updatedAt = (dir: string) => Math.max(...[...WATCHED].map((n) => mtime(path.join(dir, n))));

function logStats(file: string) {
  let text = "";
  try {
    text = fs.readFileSync(file, "utf8");
  } catch {
  }
  const sum = (re: RegExp) => [...text.matchAll(re)].reduce((s, m) => s + Number(m[1]), 0);
  return {
    discovered: sum(/discover: (\d+) new candidate/g),
    noArxiv: sum(/skipped (\d+) papers without arXiv/g),
    dropped: (text.match(/^(triage|select): drop /gm) ?? []).length,
    kept: new Set([...text.matchAll(/^extract (\S+):/gm)].map((m) => m[1])).size,
    errors: (text.match(/error/gi) ?? []).length,
  };
}

interface RegistryBench {
  id: string;
  name: string;
  title?: string;
  arxiv_id?: string;
  date?: string;
  metrics?: { name: string; higher_is_better?: boolean; percent?: boolean }[];
  splits?: (string | { name: string })[];
  default_split?: string | null;
  subsets?: (string | { name: string; parent?: string | null } | { name: string; values: unknown[] })[];
}

type RawTerm = string | { name: string; parent?: string | null };
const term = (t: RawTerm) => (typeof t === "string" ? { name: t, parent: null } : { name: t.name, parent: t.parent ?? null });

function registryInfo(registryFile: string, bench: string) {
  const reg = readJson<{ benchmarks?: RegistryBench[] }>(registryFile, {});
  const b = reg.benchmarks?.find((x) => x.id === bench);
  if (!b) return null;
  const raw = b.subsets ?? [];
  const isGroup = (x: unknown): x is { name: string; values: RawTerm[] } => typeof x === "object" && x !== null && "values" in x;
  const flat = raw.filter((x) => !isGroup(x)) as RawTerm[];
  const subsets = [
    ...(flat.length ? [{ name: "", values: flat.map(term) }] : []),
    ...raw.filter(isGroup).map((g) => ({ name: g.name, values: g.values.map(term) })),
  ];
  return {
    name: b.name,
    title: b.title,
    arxiv_id: b.arxiv_id,
    date: b.date,
    metrics: b.metrics ?? [],
    splits: (b.splits ?? []).map((t) => (typeof t === "string" ? t : t.name)),
    default_split: b.default_split ?? null,
    subsets,
  };
}

function send(res: ServerResponse, status: number, body: unknown) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(body));
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let data = "";
    req.on("data", (c) => {
      data += c;
      if (data.length > 1e6) reject(new Error("body too large"));
    });
    req.on("end", () => resolve(data));
    req.on("error", reject);
  });
}

function rerank(opts: BmonDataOptions, f: Found): Promise<void> {
  const venv = path.join(opts.harness, ".venv/bin/python");
  const python = fs.existsSync(venv) ? venv : "python3";
  return new Promise((resolve, reject) =>
    execFile(python, ["-m", "bmon.cli", opts.registry, f.bench, "--out", path.dirname(f.dir), "--rerank"], { cwd: opts.harness }, (err, _out, stderr) =>
      err ? reject(new Error(`rerank failed: ${stderr || err.message}`)) : resolve(),
    ),
  );
}

function middleware(opts: BmonDataOptions) {
  return async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const url = new URL(req.url ?? "/", "http://localhost");
    if (!url.pathname.startsWith("/api/")) return next();
    try {
      const all = discover(opts.outRoot);
      if (url.pathname === "/api/index") {
        const benchmarks = all.map((f) => {
          const info = registryInfo(opts.registry, f.bench);
          return { id: f.id, run: f.run, bench: f.bench, name: info?.name ?? f.bench, updatedAt: updatedAt(f.dir) };
        });
        const latest = new Map<string, number>();
        for (const b of benchmarks) latest.set(b.run, Math.max(latest.get(b.run) ?? 0, b.updatedAt));
        const newest = [...latest].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
        const defaultRun = opts.defaultRun && latest.has(opts.defaultRun) ? opts.defaultRun : newest;
        return send(res, 200, { outRoot: opts.outRoot, defaultRun, benchmarks });
      }
      const found = all.find((f) => f.id === url.searchParams.get("id"));
      if (!found) return send(res, 404, { error: "unknown benchmark id" });
      const reviewsFile = path.join(found.dir, "reviews.json");

      if (url.pathname === "/api/bench" && req.method === "GET") {
        const stats = logStats(path.join(found.dir, "log.txt"));
        const papersFile = path.join(found.dir, "papers.jsonl");
        if (fs.existsSync(papersFile)) {
          const papers = readJsonl(papersFile) as { error?: string }[];
          stats.discovered = papers.length;
          stats.kept = papers.filter((p) => p.error !== "no LaTeX source").length;
          stats.errors = papers.filter((p) => p.error).length;
        }
        return send(res, 200, {
          id: found.id,
          run: found.run,
          bench: found.bench,
          registry: registryInfo(opts.registry, found.bench),
          boards: readJson(path.join(found.dir, "leaderboards.json"), []),
          claims: readJsonl(path.join(found.dir, "claims.jsonl")),
          reviews: readJson(reviewsFile, {}),
          report: readJson(path.join(found.dir, "report.json"), null),
          seen: readJson<string[]>(path.join(found.dir, "seen.json"), []).length,
          stats,
          updatedAt: updatedAt(found.dir),
        });
      }

      if (url.pathname === "/api/review" && req.method === "POST") {
        const body = JSON.parse(await readBody(req)) as { claim_id?: string; decision?: string | null; note?: string };
        if (!body.claim_id || body.decision === undefined || !["accept", "reject", null].includes(body.decision))
          return send(res, 400, { error: "need claim_id and decision accept | reject | null" });
        const reviews = readJson<Record<string, Record<string, unknown>>>(reviewsFile, {});
        const prior = reviews[body.claim_id];
        if (body.decision == null) delete reviews[body.claim_id];
        else
          reviews[body.claim_id] = {
            decision: body.decision,
            by: "human",
            at: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
            ...(body.decision === "accept" && prior?.method ? { method: prior.method as string } : {}),
            ...(body.note ? { note: body.note } : {}),
          };
        const tmp = reviewsFile + ".tmp";
        fs.writeFileSync(tmp, JSON.stringify(reviews, null, 2) + "\n");
        fs.renameSync(tmp, reviewsFile);
        await rerank(opts, found);
        return send(res, 200, reviews);
      }
      return send(res, 404, { error: "not found" });
    } catch (e) {
      return send(res, 500, { error: String(e) });
    }
  };
}

export function bmonData(opts: BmonDataOptions): Plugin {
  return {
    name: "bmon-data",
    configureServer(server: ViteDevServer) {
      server.middlewares.use(middleware(opts));
      server.watcher.add([opts.outRoot, opts.registry]);
      let timer: NodeJS.Timeout | undefined;
      const onChange = (file: string) => {
        if (!(WATCHED.has(path.basename(file)) || file === opts.registry)) return;
        clearTimeout(timer);
        timer = setTimeout(() => server.ws.send({ type: "custom", event: "bmon:update", data: { file } }), 300);
      };
      server.watcher.on("add", onChange);
      server.watcher.on("change", onChange);
      server.watcher.on("unlink", onChange);
    },
    configurePreviewServer(server: PreviewServer) {
      server.middlewares.use(middleware(opts));
    },
  };
}
