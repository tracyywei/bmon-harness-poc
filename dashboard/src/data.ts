import { DIMS, type BenchData, type Board, type Claim, type Dim, type Key, type Row } from "./types";

export const fmtScore = (s: number) => (Math.abs(s) >= 100 ? s.toFixed(1) : String(Number(s.toFixed(2))));

const AGENT: Record<string, string> = { standalone_model: "Single model", multi_agent: "Multi-agent", agent: "Agent" };
export const fmtValue = (dim: Dim, v: string | null) =>
  v == null
    ? dim === "backbone"
      ? "Model itself"
      : dim === "protocol"
        ? "Official"
        : "unstated"
    : dim === "agent_type"
      ? (AGENT[v] ?? v.replace(/_/g, " "))
      : v;

export const DIM_LABEL: Record<Dim, string> = {
  version: "Version",
  split: "Split",
  subset: "Subset",
  metric: "Metric",
  protocol: "Protocol",
  backbone: "Backbone",
  agent_type: "Setup",
};

export const paperUrl = (id: string) => (id.startsWith("arxiv:") ? `https://arxiv.org/abs/${id.slice(6)}` : null);

export const isFound = (r: Row) => r.origin !== "registry";

export function ago(ms: number) {
  if (!ms) return "never";
  const s = (Date.now() - ms) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return new Date(ms).toLocaleDateString();
}

export const keyId = (k: Key) => DIMS.map((d) => k[d] ?? "∅").join("|");
export const sameKey = (a: Key, b: Key) => DIMS.every((d) => (a[d] ?? null) === (b[d] ?? null));

export function sortValues(vals: (string | null)[]) {
  return [...new Set(vals)].sort((a, b) => {
    if (a === b) return 0;
    if (a == null) return 1;
    if (b == null) return -1;
    if (a === "overall") return -1;
    if (b === "overall") return 1;
    return a.localeCompare(b, undefined, { numeric: true });
  });
}

export const activeDims = (boards: { key: Partial<Key> }[], exclude: Dim[] = []) =>
  DIMS.filter((d) => !exclude.includes(d) && new Set(boards.map((b) => b.key[d])).size > 1);

const methodKey = (m: string) => m.toLowerCase().replace(/[\s_-]+/g, "");
const modelKey = (m: string) => m.trim().replace(/^[\w.-]+\/(?=[\w.-]+$)/, "").toLowerCase().replace(/[\s_-]+/g, "");
const methodCore = (m: string, backbone?: string | null) => {
  const i = m.indexOf(" + ");
  return i > 0 && backbone && m.slice(i + 3).trim() && modelKey(m.slice(0, i)) === modelKey(backbone) ? m.slice(i + 3) : m;
};

export interface QueueItem {
  claim_id: string;
  kind: "needs_review" | "conflict" | "refuted";
  method: string;
  score: number;
  key: Key;
  explanation: string;
  errors: string[];
  excerpt: string;
  paper_id: string;
  paper_title: string;
  paper_date: string | null;
  where: string | null;
}

export function reviewQueue(data: BenchData): QueueItem[] {
  const onBoard = new Map<string, { row: Row; board: Board }>();
  for (const b of data.boards) for (const r of b.rows) if (r.origin !== "registry") onBoard.set(r.claim_id, { row: r, board: b });
  const where = (c: Claim) => `${c.claim.table_id} · ${c.claim.row_label} · ${c.claim.column_header}`;
  const item = (c: Claim, kind: QueueItem["kind"], explanation: string, key: Key): QueueItem => ({
    claim_id: c.claim_id,
    kind,
    method: c.claim.method,
    score: onBoard.get(c.claim_id)?.row.score ?? c.claim.score,
    key,
    explanation,
    errors: c.verdict?.errors ?? [],
    excerpt: c.excerpt,
    paper_id: c.paper_id,
    paper_title: c.paper_title,
    paper_date: c.paper_date,
    where: where(c),
  });
  const items: QueueItem[] = [];
  for (const c of data.claims) {
    const at = onBoard.get(c.claim_id);
    const decided = c.claim_id in data.reviews;
    if (c.status === "needs_review" && (at || decided))
      items.push(item(c, "needs_review", c.verdict?.explanation ?? at?.row.review_reason ?? "", at?.board.key ?? c.key));
    else if (c.status === "refuted") items.push(item(c, "refuted", c.verdict?.explanation ?? "", c.key));
    else if (at?.row.conflict) {
      const others = at.board.rows.filter(
        (r) =>
          r !== at.row &&
          methodKey(methodCore(r.method, at.board.key.backbone)) === methodKey(methodCore(at.row.method, at.board.key.backbone)) &&
          (r.setting ?? null) === (at.row.setting ?? null),
      );
      const list = others.map((r) => `${fmtScore(r.score)} (${r.origin === "registry" ? "original paper" : r.paper_title})`);
      items.push(item(c, "conflict", `Also on this board with ${list.join(", ") || "another score"}.`, at.board.key));
    }
  }
  return items;
}

export const pendingCount = (data: BenchData) => reviewQueue(data).filter((q) => q.kind !== "refuted" && !data.reviews[q.claim_id]).length;

export function nearest<T extends { key: Partial<Key> }>(
  items: T[],
  current: Partial<Key>,
  dim: Dim,
  value: string | null,
  dims: readonly Dim[],
  weight: (t: T) => number,
): { item: T | undefined; exact: boolean } {
  let best: T | undefined;
  let bestScore = -1;
  let exact = false;
  for (const it of items) {
    if ((it.key[dim] ?? null) !== value) continue;
    const agree = dims.filter((d) => d !== dim && (it.key[d] ?? null) === (current[d] ?? null)).length;
    const s = agree * 1e6 + weight(it);
    if (s > bestScore) {
      bestScore = s;
      best = it;
      exact = agree === dims.filter((d) => d !== dim).length;
    }
  }
  return { item: best, exact };
}

export const boardWeight = (b: Board) => b.rows.filter(isFound).length * 1000 + b.rows.length;

export interface SubsetOption {
  value: string | null;
  depth: number;
  group: string;
}
export const OTHER_SHELF = "Not registry subsets";

type Registry = NonNullable<BenchData["registry"]>;

export function inRegistry(b: Board, reg: Registry | null) {
  if (b.registry_subset != null) return b.registry_subset;
  const s = b.key.subset;
  if (s == null || s === "overall" || !reg) return true;
  return reg.subsets.some((g) => g.values.some((v) => v.name === s));
}

export function subsetParent(subset: string | null, reg: Registry | null): string | null {
  for (const g of reg?.subsets ?? []) for (const v of g.values) if (v.name === subset) return v.parent;
  return null;
}

export function subsetTree(present: (string | null)[], reg: Registry | null): SubsetOption[] {
  const have = new Set(present);
  const out: SubsetOption[] = [];
  const placed = new Set<string | null>();
  if (have.has("overall")) {
    out.push({ value: "overall", depth: 0, group: "" });
    placed.add("overall");
  }
  const groups = reg?.subsets ?? [];
  const known = new Set(groups.flatMap((g) => g.values.map((v) => v.name)));
  const children = new Map<string, string[]>();
  for (const g of groups)
    for (const v of g.values)
      if (v.parent && known.has(v.parent)) children.set(v.parent, [...(children.get(v.parent) ?? []), v.name]);
  const hasPresent = (name: string): boolean => have.has(name) || (children.get(name) ?? []).some(hasPresent);
  const walk = (name: string, depth: number, group: string) => {
    if (!hasPresent(name)) return;
    if (have.has(name)) out.push({ value: name, depth, group });
    placed.add(name);
    for (const c of children.get(name) ?? []) walk(c, have.has(name) ? depth + 1 : depth, group);
  };
  for (const g of groups)
    for (const v of g.values) if (!(v.parent && known.has(v.parent)) && !placed.has(v.name)) walk(v.name, 0, g.name || "Subsets");
  for (const v of sortValues(present)) if (!placed.has(v)) out.push({ value: v, depth: 0, group: OTHER_SHELF });
  return out;
}

export const SCOPE_DIMS = ["version", "split", "metric", "protocol"] as const satisfies readonly Dim[];
export type Filter = Set<string | null> | null;

export interface Scope {
  key: Partial<Key>;
  boards: Board[];
}
export const scopeId = (s: { key: Partial<Key> }) => SCOPE_DIMS.map((d) => s.key[d] ?? "∅").join("|");
export const scopeWeight = (s: Scope) => s.boards.reduce((n, b) => n + boardWeight(b), 0);

export function scopesOf(boards: Board[]): Scope[] {
  const m = new Map<string, Scope>();
  for (const b of boards) {
    const key = Object.fromEntries(SCOPE_DIMS.map((d) => [d, b.key[d]])) as Partial<Key>;
    const id = scopeId({ key });
    if (!m.has(id)) m.set(id, { key, boards: [] });
    m.get(id)!.boards.push(b);
  }
  return [...m.values()].filter((s) => s.boards.some((b) => b.rows.length));
}

export const passes = (f: Filter, v: string | null) => f == null || f.has(v);

export const scopeSubsets = (scope: Scope, reg: BenchData["registry"]) =>
  subsetTree(scope.boards.map((b) => b.key.subset).filter((v) => v !== "overall"), reg);

export interface Combined {
  board: Board;
  note: string;
  single: Board | null;
}

export function combine(
  scope: Scope,
  reg: BenchData["registry"],
  f: { backbone: Filter; setup: Filter; subset: Filter },
): Combined {
  const hib = scope.boards[0]?.higher_is_better ?? true;
  const lanes = scope.boards.filter((b) => passes(f.backbone, b.key.backbone) && passes(f.setup, b.key.agent_type));
  const tree = scopeSubsets(scope, reg).filter((o) => o.depth === 0);
  const primary = tree.find((o) => o.group && o.group !== OTHER_SHELF)?.group ?? (tree.length ? OTHER_SHELF : null);
  const sel = f.subset;
  const group = reg?.subsets.find((g) => (g.name || "Subsets") === primary);
  const known = new Set((reg?.subsets ?? []).flatMap((g) => g.values.map((v) => v.name)));
  const full = group ? group.values.filter((v) => !(v.parent && known.has(v.parent))).map((v) => v.name) : [];
  const pool: Set<string | null> = sel ?? new Set(full);

  const per = new Map<string, { any: Row; backbone: string | null; setup: string | null; parts: { subset: string | null; row: Row }[]; overall?: Row }>();
  for (const b of lanes)
    for (const r of b.rows) {
      const k = `${methodKey(r.method)}|${b.key.backbone}|${b.key.agent_type}`;
      if (!per.has(k)) per.set(k, { any: r, backbone: b.key.backbone, setup: b.key.agent_type, parts: [] });
      const e = per.get(k)!;
      if (b.key.subset === "overall") e.overall = r;
      else if (pool.has(b.key.subset)) e.parts.push({ subset: b.key.subset, row: r });
    }

  const rows: Row[] = [];
  for (const e of per.values()) {
    const reported = !sel && e.overall ? e.overall : null;
    const complete = pool.size > 0 && [...pool].every((v) => e.parts.some((p) => p.subset === v));
    const used = reported ? [reported] : complete ? e.parts.map((p) => p.row) : [];
    if (!used.length) continue;
    const plain = reported != null || (sel != null && sel.size === 1);
    const found = used.find(isFound);
    const base = found ?? used[0];
    const tags = [e.backbone, e.setup && e.setup !== "standalone_model" ? fmtValue("agent_type", e.setup) : null].filter(
      (t): t is string => !!t,
    );
    rows.push({
      ...base,
      score: plain ? base.score : Number((used.reduce((s, r) => s + r.score, 0) / used.length).toFixed(2)),
      ...(plain ? {} : { reported_score: undefined, excerpt: "", review_reason: null }),
      origin: found ? (used.map((r) => r.origin).find((o) => o === "new_result") ?? found.origin) : "registry",
      needs_review: used.some((r) => r.needs_review),
      split_source: used.find((r) => r.split_source === "inferred")?.split_source,
      coverage: plain ? undefined : "mean",
      breakdown: plain ? undefined : e.parts,
      tags,
      claim_id: `${base.claim_id}|${e.backbone}|${e.setup}`,
    });
  }
  rows.sort((a, b) => (hib ? b.score - a.score : a.score - b.score));

  const subsetBoards = (v: string | null) => scope.boards.filter((b) => b.key.subset === v);
  const single = sel && sel.size === 1 ? ([...sel][0] ?? null) : null;
  const singleBoard = sel && sel.size === 1 ? (subsetBoards(single).find((b) => lanes.includes(b)) ?? subsetBoards(single)[0] ?? null) : null;
  const refs = !sel
    ? (subsetBoards("overall").find((b) => b.references.length)?.references ?? [])
    : singleBoard
      ? singleBoard.references
      : [];
  const anyReported = rows.some((r) => !r.coverage) && !sel;
  const anyMean = rows.some((r) => r.coverage);
  const names = (v: (string | null)[]) => (v.length <= 3 ? v.join(" and ") : `all ${v.length} ${primary ?? "subsets"}`);
  const over = sel ? (sel.size <= 3 ? [...sel].join(" and ") : `the ${sel.size} selected subsets`) : names(full);
  const note = anyMean ? (anyReported ? `official overall, else mean of ${over}` : `mean of ${over}`) : "";
  const key = { ...(scope.key as Key), subset: single, backbone: null, agent_type: null };
  return { board: { key, higher_is_better: hib, n_needs_review: 0, rows, references: refs }, note, single: singleBoard };
}
