import { useCallback, useEffect, useMemo, useState } from "react";
import type { BenchData, Board, IndexEntry, Report } from "./types";
import {
  activeDims,
  ago,
  combine,
  fmtValue,
  inRegistry,
  isFound,
  pendingCount,
  reviewQueue,
  scopeId,
  scopeSubsets,
  scopeWeight,
  scopesOf,
  subsetParent,
  type Filter,
  type Scope,
} from "./data";
import { Facets } from "./components/Facets";
import { FilterSelect, type FilterOption } from "./components/FilterSelect";
import { BoardView, OriginLegend } from "./components/BoardView";
import { ReviewQueue } from "./components/ReviewQueue";

type View = "leaderboard" | "review";

interface Filters {
  backbone: Filter;
  setup: Filter;
  subset: Filter;
}
const ALL: Filters = { backbone: null, setup: null, subset: null };
const NULL = "∅";

const enc = (f: Filter) => (f ? JSON.stringify([...f].map((v) => v ?? NULL)) : null);
const dec = (s: string | null): Filter => {
  if (!s) return null;
  try {
    return new Set((JSON.parse(s) as string[]).map((v) => (v === NULL ? null : v)));
  } catch {
    return null;
  }
};

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return {
    bench: p.get("b"),
    view: p.get("v") === "review" ? ("review" as View) : ("leaderboard" as View),
    scope: p.get("s"),
    filters: { backbone: dec(p.get("bb")), setup: dec(p.get("st")), subset: dec(p.get("ss")) } as Filters,
  };
}
function writeHash(s: { bench?: string | null; view: View; scope?: string | null; filters: Filters }) {
  const p = new URLSearchParams();
  if (s.bench) p.set("b", s.bench);
  p.set("v", s.view);
  if (s.scope) p.set("s", s.scope);
  for (const [k, f] of [["bb", s.filters.backbone], ["st", s.filters.setup], ["ss", s.filters.subset]] as const) {
    const e = enc(f);
    if (e) p.set(k, e);
  }
  history.replaceState(null, "", `#${p}`);
}

export function App() {
  const init = readHash();
  const [index, setIndex] = useState<IndexEntry[] | null>(null);
  const [defaultRun, setDefaultRun] = useState<string | null>(null);
  const [benchId, setBenchId] = useState<string | null>(init.bench);
  const [data, setData] = useState<BenchData | null>(null);
  const [view, setView] = useState<View>(init.view);
  const [scopeKey, setScopeKey] = useState<string | null>(init.scope);
  const [filters, setFilters] = useState<Filters>(init.filters);
  const [error, setError] = useState<string | null>(null);
  const [flash, setFlash] = useState(false);
  const [, tick] = useState(0);

  const loadIndex = useCallback(async () => {
    const r = await fetch("/api/index").then((r) => r.json());
    setDefaultRun(r.defaultRun);
    setIndex(r.benchmarks);
    if (!r.benchmarks.length) setError(`No leaderboards.json found under ${r.outRoot}`);
  }, []);

  const loadBench = useCallback(async (id: string) => {
    const r = await fetch(`/api/bench?id=${encodeURIComponent(id)}`);
    if (!r.ok) return setError((await r.json()).error);
    setError(null);
    setData(await r.json());
  }, []);

  useEffect(() => {
    loadIndex().catch((e) => setError(String(e)));
  }, [loadIndex]);

  useEffect(() => {
    if (!index?.length) return;
    const first = index.find((b) => b.run === defaultRun) ?? index[0];
    const id = index.some((b) => b.id === benchId) ? benchId! : first.id;
    if (id !== benchId) setBenchId(id);
    else loadBench(id).catch((e) => setError(String(e)));
  }, [index, benchId, defaultRun, loadBench]);

  useEffect(() => {
    const hot = import.meta.hot;
    if (!hot) return;
    const on = () => {
      loadIndex();
      if (benchId) loadBench(benchId);
      setFlash(true);
      setTimeout(() => setFlash(false), 2000);
    };
    hot.on("bmon:update", on);
    return () => hot.off?.("bmon:update", on);
  }, [benchId, loadIndex, loadBench]);

  useEffect(() => {
    const t = setInterval(() => tick((x) => x + 1), 30000);
    return () => clearInterval(t);
  }, []);

  const boards = useMemo(() => data?.boards ?? [], [data]);
  const queue = useMemo(() => (data ? reviewQueue(data) : []), [data]);
  const scopes = useMemo(() => scopesOf(boards), [boards]);
  const scope: Scope | undefined =
    scopes.find((sc) => scopeId(sc) === scopeKey) ?? [...scopes].sort((a, b) => scopeWeight(b) - scopeWeight(a))[0];

  const opts = useMemo(() => {
    if (!scope) return { backbone: [], setup: [], subset: [] } as Record<keyof Filters, FilterOption[]>;
    const vals = (pick: (b: Board) => string | null) => [...new Set(scope.boards.map(pick))];
    const hasNew = (pick: (b: Board) => string | null, v: string | null) =>
      scope.boards.some((b) => pick(b) === v && b.rows.some(isFound));
    const flat = (dim: "backbone" | "agent_type") =>
      vals((b) => b.key[dim])
        .sort((a, b) => (a == null ? -1 : b == null ? 1 : a.localeCompare(b)))
        .map((v) => ({ value: v, label: fmtValue(dim, v), hasNew: hasNew((b) => b.key[dim], v) }));
    return {
      backbone: flat("backbone"),
      setup: flat("agent_type"),
      subset: scopeSubsets(scope, data?.registry ?? null).map((o) => ({
        value: o.value,
        label: fmtValue("subset", o.value),
        depth: o.depth,
        group: o.group || undefined,
        hasNew: hasNew((b) => b.key.subset, o.value),
      })),
    };
  }, [scope, data]);
  const clean = (f: Filter, o: FilterOption[]): Filter => {
    if (!f) return null;
    const k = new Set([...f].filter((v) => o.some((x) => x.value === v)));
    return k.size && k.size < o.length ? k : null;
  };
  const active: Filters = {
    backbone: clean(filters.backbone, opts.backbone),
    setup: clean(filters.setup, opts.setup),
    subset: clean(filters.subset, opts.subset),
  };
  const combined = useMemo(
    () => (scope ? combine(scope, data?.registry ?? null, active) : null),
    [scope, data, enc(active.backbone), enc(active.setup), enc(active.subset)],
  );
  const board = combined?.board;

  useEffect(
    () => writeHash({ bench: benchId, view, scope: scope ? scopeId(scope) : null, filters: active }),
    [benchId, view, scope, enc(active.backbone), enc(active.setup), enc(active.subset)],
  );
  const setFilter = (k: keyof Filters) => (f: Filter) => setFilters({ ...active, [k]: f });

  const decide = async (claimId: string, decision: "accept" | "reject" | null) => {
    if (!data) return;
    const r = await fetch(`/api/review?id=${encodeURIComponent(data.id)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ claim_id: claimId, decision }),
    });
    if (!r.ok) return setError((await r.json()).error);
    await loadBench(data.id);
  };

  const openBench = (id: string) => {
    setBenchId(id);
    setScopeKey(null);
    setFilters(ALL);
  };
  const pending = data ? pendingCount(data) : 0;
  const runs = [...new Set((index ?? []).map((b) => b.run))];
  const run = index?.find((b) => b.id === benchId)?.run ?? runs[0];
  const percent = !!data?.registry?.metrics.find((m) => m.name === board?.key.metric)?.percent;
  const nFound = data?.claims.filter((c) => c.status === "accepted" || c.status === "needs_review").length ?? 0;

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo">▤</span> Benchmark Monitor
        </div>
        <nav className="bench-tabs">
          {(index ?? [])
            .filter((b) => b.run === run)
            .map((b) => (
              <button key={b.id} className={b.id === benchId ? "on" : ""} onClick={() => openBench(b.id)}>
                {b.name}
              </button>
            ))}
        </nav>
        {runs.length > 1 && (
          <select
            className="run-select"
            value={run}
            onChange={(e) => openBench(index!.find((b) => b.run === e.target.value)!.id)}
          >
            {runs.map((r) => (
              <option key={r} value={r}>
                {r === "." ? "out/" : `out/${r}`}
              </option>
            ))}
          </select>
        )}
        <span className={`live${flash ? " flash" : ""}`} title="Watching the harness output folder">
          <span className="live-dot" />
          {flash ? "Updated" : data ? ago(data.updatedAt) : ""}
        </span>
      </header>

      {error && <div className="error">{error}</div>}

      {data && (
        <main>
          <section className="summary">
            <div className="title">
              <h1>{data.registry?.name ?? data.bench}</h1>
              {data.registry?.arxiv_id && (
                <a href={`https://arxiv.org/abs/${data.registry.arxiv_id}`} target="_blank" rel="noreferrer" className="muted">
                  {data.registry.arxiv_id}
                </a>
              )}
            </div>
            <div className="stats">
              <Stat n={data.stats.discovered} label="candidate papers" />
              <Stat n={data.stats.kept} label="read" />
              <Stat n={nFound} label="results found" accent />
              <Stat n={pending} label="to review" warn={pending > 0} />
            </div>
          </section>

          {data.report && <AgentReport report={data.report} />}

          <div className="views seg">
            <button className={view === "leaderboard" ? "on" : ""} onClick={() => setView("leaderboard")}>
              Leaderboard
            </button>
            <button className={view === "review" ? "on" : ""} onClick={() => setView("review")}>
              Review
              {pending > 0 && <span className="count warn">{pending}</span>}
            </button>
          </div>

          {view === "leaderboard" && scope && board && combined && (
            <section className="panel">
              <div className="facets">
                <Facets
                  items={scopes}
                  dims={activeDims(scopes)}
                  current={scope.key}
                  weight={scopeWeight}
                  hasNew={(sc) => sc.boards.some((b) => b.rows.some(isFound))}
                  onPick={(sc) => setScopeKey(scopeId(sc))}
                  bare
                />
                {opts.subset.length > 0 && (
                  <FilterSelect
                    label="Subset"
                    allLabel="All (overall)"
                    options={opts.subset}
                    value={active.subset}
                    onChange={setFilter("subset")}
                  />
                )}
                {opts.backbone.length > 1 && (
                  <FilterSelect label="Backbone" options={opts.backbone} value={active.backbone} onChange={setFilter("backbone")} />
                )}
                {opts.setup.length > 1 && (
                  <FilterSelect label="Setup" options={opts.setup} value={active.setup} onChange={setFilter("setup")} />
                )}
              </div>
              {combined.single && (
                <SubsetContext
                  board={combined.single}
                  registry={data.registry}
                  available={(v) => opts.subset.some((o) => o.value === v)}
                  onPick={(v) => setFilter("subset")(new Set([v]))}
                />
              )}
              <div className="panel-head">
                <span className="metric">
                  {board.key.metric} {board.higher_is_better ? "↑" : "↓"}
                  {combined.note && <span className="muted metric-sub"> {combined.note}</span>}
                </span>
                <OriginLegend board={board} />
              </div>
              <BoardView key={`${scopeId(scope)}${enc(active.subset)}`} board={board} percent={percent} />
            </section>
          )}

          {view === "review" && (
            <section className="panel">
              <ReviewQueue items={queue} reviews={data.reviews} onDecide={decide} />
            </section>
          )}
        </main>
      )}
    </div>
  );
}

function AgentReport({ report: r }: { report: Report }) {
  const [open, setOpen] = useState(false);
  const cost = Object.values(r.cost_usd).reduce((s, x) => s + x, 0);
  const rv = r.review;
  const parts = [
    r.papers.new.length ? `${r.papers.new.length} new papers` : null,
    r.claims.new ? `${r.claims.new} new claims` : null,
    r.rows.added.length || r.rows.removed.length ? `rows +${r.rows.added.length} −${r.rows.removed.length}` : null,
    rv.items
      ? `reviewed ${rv.items}: ${[
          rv.accept && `${rv.accept} accepted`,
          rv.rename && `${rv.rename} renamed`,
          rv.reject && `${rv.reject} rejected`,
          rv.defer && `${rv.defer} left for you`,
        ]
          .filter(Boolean)
          .join(", ")}`
      : null,
    r.leader_changes.length ? `${r.leader_changes.length} new leaders` : null,
  ].filter(Boolean);
  const details = r.leader_changes.length + rv.registry_suggestions.length + r.papers.new.length > 0;
  return (
    <section className="agent-report">
      <div className="agent-report-head">
        <span className="tag tag-agent">agent</span>
        <span>
          Last run {ago(Date.parse(r.at))} · {r.steps.join(" → ")}
          {r.dry_run ? " (dry run)" : ""}
        </span>
        <span className="muted">{parts.join(" · ") || "no changes"}</span>
        <span className="muted">${cost.toFixed(2)}</span>
        {details && (
          <button className="btn ghost" onClick={() => setOpen(!open)}>
            {open ? "Hide" : "Details"}
          </button>
        )}
      </div>
      {open && (
        <ul className="agent-report-list">
          {r.leader_changes.map((c) => (
            <li key={c.board + c.to}>
              <b>{c.board}</b>: {c.from ?? "—"} → <b>{c.to}</b> {c.score}
            </li>
          ))}
          {r.papers.new.map((p) => (
            <li key={p.paper_id}>
              New paper: {p.title ?? p.paper_id} <span className="muted">{p.paper_id}</span>
            </li>
          ))}
          {rv.registry_suggestions.map((s) => (
            <li key={s}>
              <span className="tag tag-warn">registry</span> {s}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Stat({ n, label, accent, warn }: { n: number; label: string; accent?: boolean; warn?: boolean }) {
  return (
    <div className={`stat${accent ? " accent" : ""}${warn ? " warn" : ""}`}>
      <span className="stat-n">{n}</span>
      <span className="stat-l">{label}</span>
    </div>
  );
}

function SubsetContext({
  board,
  registry,
  available,
  onPick,
}: {
  board: Board;
  registry: BenchData["registry"];
  available: (v: string) => boolean;
  onPick: (v: string) => void;
}) {
  if (!inRegistry(board, registry))
    return (
      <p className="subset-note">
        <span className="tag tag-warn">Not a registry subset</span> {board.key.subset} is a citing paper's own breakdown.
        The original paper reports nothing to compare it with.
      </p>
    );
  const chain: string[] = [];
  for (let p = board.subset_parent ?? subsetParent(board.key.subset, registry); p && !chain.includes(p); )
    chain.unshift(p), (p = subsetParent(p, registry));
  if (!chain.length) return null;
  return (
    <nav className="crumbs">
      {chain.map((p) => (
        <span key={p}>
          {available(p) ? <button onClick={() => onPick(p)}>{p}</button> : <span className="muted">{p}</span>}
          <span className="muted"> › </span>
        </span>
      ))}
      <span>{board.key.subset}</span>
    </nav>
  );
}
