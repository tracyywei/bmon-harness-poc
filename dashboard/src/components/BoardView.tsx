import { useState } from "react";
import type { Board, Row } from "../types";
import { fmtScore, paperUrl } from "../data";

const ORIGIN_LABEL: Record<string, string> = {
  registry: "Original paper",
  new_result: "New method",
  rerun: "Re-run",
  unknown: "Unknown origin",
};

export function OriginLegend({ board }: { board: Board }) {
  const extra = board.rows.some((r) => r.origin === "unknown" || r.origin == null) ? ["unknown"] : [];
  return (
    <div className="legend">
      {["registry", "new_result", "rerun", ...extra].map((o) => (
        <span key={o} className="legend-item">
          <span className={`swatch o-${o}`} />
          {ORIGIN_LABEL[o]}
        </span>
      ))}
      <span className="legend-item">
        <span className="swatch o-new_result hatched" />
        Unsure
      </span>
    </div>
  );
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function niceMax(v: number, percent: boolean) {
  if (percent && v <= 100) return 100;
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  return Math.ceil(v / p) * p;
}

export function BoardView({ board, percent }: { board: Board; percent: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const refs = board.references;
  const max = niceMax(Math.max(0, ...board.rows.map((r) => r.score), ...refs.map((r) => r.score)), percent);
  const pct = (s: number) => `${Math.max(0, Math.min(100, (s / max) * 100))}%`;

  if (!board.rows.length)
    return <div className="empty">No ranked results on this board yet{refs.length ? ", only reference points." : "."}</div>;

  return (
    <div className="board">
      {refs.length > 0 && (
        <div className="ref-labels">
          {refs.map((r) => (
            <span key={r.claim_id} className="ref-label" style={{ left: pct(r.score) }} title={r.method}>
              {cap(r.kind ?? r.method)} {fmtScore(r.score)}
            </span>
          ))}
        </div>
      )}
      <div className="bars">
        {board.rows.map((r, i) => (
          <BarRow
            key={r.claim_id}
            row={r}
            rank={i + 1}
            width={pct(r.score)}
            open={open === r.claim_id}
            onToggle={() => setOpen(open === r.claim_id ? null : r.claim_id)}
          />
        ))}
        <div className="plot-overlay" aria-hidden>
          {refs.map((r) => (
            <span key={r.claim_id} className="ref-line" style={{ left: pct(r.score) }} />
          ))}
        </div>
      </div>
      <div className="axis-ticks">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <span key={t} style={{ left: `${t * 100}%` }}>
            {Number((max * t).toFixed(2))}
          </span>
        ))}
      </div>
    </div>
  );
}

function BarRow({ row, rank, width, open, onToggle }: { row: Row; rank: number; width: string; open: boolean; onToggle: () => void }) {
  const origin = row.origin ?? "unknown";
  return (
    <>
      <button className={`bar-label${open ? " open" : ""}`} onClick={onToggle} title={row.method}>
        <span className="rank">{rank}</span>
        <span className="method">{row.method}</span>
        {row.needs_review && <span className="badge warn" title="Unsure, needs review">?</span>}
        {row.conflict && <span className="badge conflict" title="Another score for this method and setting on this board">≠</span>}
        {row.review && (
          <span
            className={`badge ok${row.review.by === "agent" ? " agent" : ""}`}
            title={`${row.review.renamed_from ? `Renamed from "${row.review.renamed_from}"` : "Accepted"} by ${row.review.by === "agent" ? "the agent" : "you"}${row.review.note ? `: ${row.review.note}` : ""}`}
          >
            {row.review.renamed_from ? "✎" : "✓"}
          </span>
        )}
        {row.coverage && (
          <span className="tag split-tag" title="Subsets this average spans">
            {row.coverage}
          </span>
        )}
        {row.split_source === "inferred" && (
          <span
            className="tag split-tag"
            title={`Paper names no split; inferred from ${row.split_evidence ?? "a re-run anchor"}`}
          >
            inferred
          </span>
        )}
      </button>
      <button className="bar-track" onClick={onToggle} aria-label={`${row.method}: ${fmtScore(row.score)}`}>
        <span className={`bar o-${origin}${row.needs_review ? " hatched" : ""}`} style={{ width }} />
        <span className="bar-value" style={{ left: width }}>
          {fmtScore(row.score)}
          {row.tags?.map((t) => (
            <span key={t} className="tag row-tag">
              {t}
            </span>
          ))}
        </span>
      </button>
      {open && <RowDetail row={row} />}
    </>
  );
}

function RowDetail({ row }: { row: Row }) {
  if (row.breakdown) return <Breakdown row={row} />;
  const url = paperUrl(row.paper_id);
  return (
    <div className="row-detail">
      <div className="detail-head">
        <span className={`swatch o-${row.origin ?? "unknown"}`} />
        <span className="muted">{ORIGIN_LABEL[row.origin ?? "unknown"] ?? row.origin}</span>
        {row.reported_score != null && row.reported_score !== row.score && (
          <span className="muted">· printed as {row.reported_score}</span>
        )}
        {row.source && <span className="muted">· {row.source}</span>}
      </div>
      <a className="paper" href={url ?? undefined} target="_blank" rel="noreferrer">
        {row.paper_title}
      </a>
      {row.paper_date && <span className="muted"> · {row.paper_date}</span>}
      {row.excerpt && <code className="excerpt">{row.excerpt}</code>}
      {row.review_reason && <p className="reason">{row.review_reason}</p>}
      {row.review && (
        <p className="agent-note">
          <span className={`tag${row.review.by === "agent" ? " tag-agent" : ""}`}>{row.review.by === "agent" ? "agent" : "you"}</span>{" "}
          {row.review.renamed_from ? `renamed from "${row.review.renamed_from}". ` : "accepted. "}
          {row.review.note}
        </p>
      )}
    </div>
  );
}

function Breakdown({ row }: { row: Row }) {
  return (
    <div className="row-detail">
      <div className="breakdown">
        {row.breakdown!.map(({ subset, row: r }) => (
          <span key={String(subset)} className="bd-item" title={r.paper_title}>
            <span className={`swatch o-${r.origin ?? "unknown"}`} />
            <span className="muted">{subset ?? "unstated"}</span> {fmtScore(r.score)}
          </span>
        ))}
      </div>
      {[...new Set(row.breakdown!.map((b) => b.row.paper_id))].map((id) => {
        const r = row.breakdown!.find((b) => b.row.paper_id === id)!.row;
        return (
          <div key={id}>
            <a className="paper" href={paperUrl(id) ?? undefined} target="_blank" rel="noreferrer">
              {r.paper_title}
            </a>
            {r.paper_date && <span className="muted"> · {r.paper_date}</span>}
          </div>
        );
      })}
    </div>
  );
}
