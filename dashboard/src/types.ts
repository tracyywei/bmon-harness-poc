export const DIMS = ["version", "split", "subset", "metric", "protocol", "backbone", "agent_type"] as const;
export type Dim = (typeof DIMS)[number];
export type Key = Record<Dim, string | null>;

export type Origin = "registry" | "new_result" | "rerun" | "copied" | "unknown" | null;

export interface Row {
  method: string;
  setting?: string | null;
  score: number;
  reported_score?: number;
  paper_id: string;
  paper_title: string;
  paper_date: string | null;
  claim_id: string;
  origin: Origin;
  excerpt: string;
  needs_review: boolean;
  review_reason: string | null;
  source?: string;
  kind?: string;
  split_source?: "stated" | "only_split" | "inferred" | "assumed" | null;
  split_evidence?: string | null;
  tags?: string[];
  coverage?: string;
  breakdown?: { subset: string | null; row: Row }[];
  conflict?: boolean;
  review?: { decision: "accept" | "reject"; by: "agent" | "human"; renamed_from?: string; note?: string };
}

export interface Board {
  key: Key;
  subset_group?: string | null;
  subset_parent?: string | null;
  registry_subset?: boolean;
  higher_is_better: boolean;
  n_needs_review: number;
  rows: Row[];
  references: Row[];
}

export interface Claim {
  claim_id: string;
  paper_id: string;
  paper_title: string;
  paper_date: string | null;
  claim: {
    method: string;
    backbone: string | null;
    agent_type: string;
    setting: string | null;
    version: string | null;
    split: string | null;
    subset: string | null;
    metric: string;
    score: number;
    table_id: string;
    row: number;
    col: number;
    row_label: string;
    column_header: string;
  };
  excerpt: string;
  key: Key;
  failed_checks: string[];
  verdict: { supported: boolean | null; errors: string[]; explanation: string } | null;
  origin: Origin;
  status: "pending" | "failed_checks" | "refuted" | "needs_review" | "accepted";
}

export interface Review {
  decision: "accept" | "reject";
  at: string;
  note?: string;
  by?: "agent" | "human";
  method?: string;
  model?: string;
}
export type Reviews = Record<string, Review>;

export interface BenchData {
  id: string;
  run: string;
  bench: string;
  registry: {
    name: string;
    title?: string;
    arxiv_id?: string;
    date?: string;
    metrics: { name: string; higher_is_better?: boolean; percent?: boolean }[];
    splits: string[];
    default_split: string | null;
    subsets: SubsetGroup[];
  } | null;
  boards: Board[];
  claims: Claim[];
  reviews: Reviews;
  report: Report | null;
  seen: number;
  stats: { discovered: number; noArxiv: number; dropped: number; kept: number; errors: number };
  updatedAt: number;
}

export interface Report {
  at: string;
  steps: string[];
  dry_run: boolean;
  papers: { before: number; after: number; new: { paper_id: string; title: string | null }[] };
  claims: { before: number; after: number; new: number };
  rows: { ranked: number; added: string[]; removed: string[]; needs_review: number; conflict: number };
  boards: { before: number; after: number; new: number };
  leader_changes: { board: string; from: string | null; to: string; score: number; paper_id: string }[];
  review: {
    items: number;
    accept: number;
    rename: number;
    reject: number;
    defer: number;
    registry_suggestions: string[];
  };
  cost_usd: Record<string, number>;
}

export interface IndexEntry {
  id: string;
  run: string;
  bench: string;
  name: string;
  updatedAt: number;
}

export interface SubsetGroup {
  name: string;
  values: { name: string; parent: string | null }[];
}
