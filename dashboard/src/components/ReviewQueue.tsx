import { useState } from "react";
import { DIMS, type Review, type Reviews } from "../types";
import { fmtScore, fmtValue, paperUrl, type QueueItem } from "../data";

const humanize = (s: string) => s.replace(/_/g, " ");
const byOf = (r?: Review) => (r ? (r.by ?? "human") : null);

type Tab = "todo" | "agent" | "human" | "refuted";
export type Decide = (claimId: string, decision: "accept" | "reject" | null) => void;

export function ReviewQueue({ items, reviews, onDecide }: { items: QueueItem[]; reviews: Reviews; onDecide: Decide }) {
  const lists: Record<Tab, QueueItem[]> = {
    todo: items.filter((i) => i.kind !== "refuted" && !reviews[i.claim_id]),
    agent: items.filter((i) => byOf(reviews[i.claim_id]) === "agent"),
    human: items.filter((i) => byOf(reviews[i.claim_id]) === "human"),
    refuted: items.filter((i) => i.kind === "refuted" && !reviews[i.claim_id]),
  };
  const [tab, setTab] = useState<Tab>(lists.todo.length || !lists.agent.length ? "todo" : "agent");
  const label: Record<Tab, string> = { todo: "To review", agent: "Agent decided", human: "You decided", refuted: "Refuted" };
  const empty: Record<Tab, string> = {
    todo: "All clear.",
    agent: "The agent has not decided anything here yet. Run bmon-agent with the review step.",
    human: "No decisions yet.",
    refuted: "No refuted claims.",
  };

  return (
    <div className="queue">
      <div className="seg">
        {(Object.keys(lists) as Tab[]).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {label[t]} <span className={`count${t === "todo" && lists.todo.length ? " warn" : ""}`}>{lists[t].length}</span>
          </button>
        ))}
      </div>
      {!lists[tab].length && <div className="empty">{empty[tab]}</div>}
      {lists[tab].map((it) => (
        <Card key={it.claim_id} it={it} review={reviews[it.claim_id]} onDecide={onDecide} />
      ))}
    </div>
  );
}

const PILL: Record<QueueItem["kind"], [string, string]> = {
  needs_review: ["pill-warn", "? Unsure"],
  conflict: ["pill-conflict", "≠ Conflict"],
  refuted: ["pill-bad", "✕ Refuted"],
};

function Card({ it, review, onDecide }: { it: QueueItem; review?: Review; onDecide: Decide }) {
  const url = paperUrl(it.paper_id);
  const refuted = it.kind === "refuted";
  const by = byOf(review);
  const [pill, pillText] = PILL[it.kind];
  return (
    <article className="card">
      <header>
        <span className="card-method">
          {review?.method && review.method !== it.method ? (
            <>
              <s className="muted">{it.method}</s> {review.method}
            </>
          ) : (
            it.method
          )}
        </span>
        <span className="card-score">{fmtScore(it.score)}</span>
        <span className={`pill ${pill}`}>{pillText}</span>
        <span className="card-key">
          {DIMS.filter((d) => it.key[d] != null && d !== "metric").map((d) => (
            <span key={d} className="tag">
              {fmtValue(d, it.key[d])}
            </span>
          ))}
        </span>
      </header>
      {it.errors.length > 0 && (
        <div className="errors">
          {it.errors.map((e) => (
            <span key={e} className="tag tag-bad">
              {humanize(e)}
            </span>
          ))}
        </div>
      )}
      {it.explanation && <p className="reason">{it.explanation}</p>}
      {by === "agent" && review?.note && (
        <p className="agent-note">
          <span className="tag tag-agent">agent</span> {review.note}
        </p>
      )}
      {it.excerpt && <code className="excerpt">{it.excerpt}</code>}
      <footer>
        <a className="paper" href={url ?? undefined} target="_blank" rel="noreferrer" title={it.paper_title}>
          {it.paper_title}
        </a>
        {it.where && <span className="muted where">{it.where}</span>}
        <span className="actions">
          {review && (
            <span className={`decided ${review.decision}`}>
              {review.decision === "accept" ? (review.method ? "✎ Renamed" : "✓ Accepted") : "✕ Rejected"}
              {by === "agent" ? " by agent" : ""}
            </span>
          )}
          {review && (
            <button className="btn ghost" onClick={() => onDecide(it.claim_id, null)}>
              Undo
            </button>
          )}
          {by !== "human" && (
            <>
              <button className="btn" onClick={() => onDecide(it.claim_id, "reject")}>
                {refuted ? "Keep refuted" : "Reject"}
              </button>
              <button className="btn primary" onClick={() => onDecide(it.claim_id, "accept")}>
                {refuted ? "Overturn · rank it" : review?.method ? "Accept rename" : "Accept"}
              </button>
            </>
          )}
        </span>
      </footer>
    </article>
  );
}
