"""Data contracts. `Benchmark` is the interface with the corpus/registry side."""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, model_validator


def norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9@.%]+", "", (s or "").casefold())


# ── Stage 0: registry ──
# Written entirely by the corpus side (conference corpus -> LLM-judge filtering/dedup -> stratified sample ->
# manual review -> metadata). The harness only reads it: it never selects, filters or samples benchmarks, and it
# never extracts from the defining paper (its baselines come from `baselines` here). Extra fields are allowed
# (e.g. venue, year, modality, metadata completeness) and ignored by the harness.


class AgentType(str, Enum):
    STANDALONE_MODEL = "standalone_model"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"
    HUMAN = "human"
    UNKNOWN = "unknown"


class Metric(BaseModel):
    name: str
    aliases: list[str] = []
    higher_is_better: bool = True


class Baseline(BaseModel):
    """A score reported in the benchmark's own paper, as recorded by the corpus side."""
    model_config = ConfigDict(extra="allow")
    method: str
    score: float
    metric: str
    backbone: str | None = None
    agent_type: AgentType = AgentType.UNKNOWN
    split: str | None = None
    subset: str | None = None  # None = overall
    version: str | None = None


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    aliases: list[str] = []  # matched case-sensitively, so list the spellings papers use
    # defining paper: at least one id, used to find citing papers on Semantic Scholar
    arxiv_id: str | None = None
    doi: str | None = None  # for proceedings papers that are not on arXiv (e.g. ACL Anthology)
    title: str = ""
    date: str | None = None  # publication date of the defining paper
    metrics: list[Metric]
    # any of these may be empty: the registry deliberately includes benchmarks that lack them
    splits: list[str] = []
    subsets: list[str] = []
    versions: list[str] = []
    baselines: list[Baseline] = []
    constructs: list[str] = []  # optional, e.g. ["compositional reasoning"]; not used by the harness yet

    @model_validator(mode="after")
    def _has_defining_paper(self) -> Benchmark:
        if not (self.arxiv_id or self.doi):
            raise ValueError(f"benchmark {self.id!r}: needs arxiv_id or doi for its defining paper")
        return self

    @property
    def s2_ref(self) -> str:
        return f"ARXIV:{self.arxiv_id}" if self.arxiv_id else f"DOI:{self.doi}"

    @property
    def defining_paper_id(self) -> str:
        return f"arxiv:{self.arxiv_id}" if self.arxiv_id else f"doi:{self.doi}"

    @property
    def names(self) -> list[str]:
        return [self.name, *self.aliases]

    def metric(self, name: str | None) -> Metric | None:
        return next((m for m in self.metrics if norm(name) in {norm(x) for x in [m.name, *m.aliases]}), None)


class Registry(BaseModel):
    benchmarks: list[Benchmark]


# ── Papers and parsed LaTeX ──


class Paper(BaseModel):
    paper_id: str
    title: str
    abstract: str | None = None
    date: str | None = None
    arxiv_id: str | None = None
    contexts: list[str] = []  # sentences where the paper cites the benchmark


class Table(BaseModel):
    id: str
    label: str | None
    caption: str
    header: list[list[str]]
    rows: list[list[str]]
    raw_rows: list[str]  # verbatim LaTeX per body row
    section: str
    in_appendix: bool

    def col_header(self, j: int) -> str:
        parts: list[str] = []
        for h in self.header:
            if j < len(h) and h[j] and h[j] not in parts:
                parts.append(h[j])
        return " / ".join(parts)

    def text(self) -> str:
        return " ".join([self.caption, *(c for r in self.header + self.rows for c in r)])


class Doc(BaseModel):
    source: str
    related_spans: list[tuple[int, int]]  # related work + references
    paragraphs: list[str]
    tables: list[Table]


# ── LLM output schemas ──


class Triage(BaseModel):
    index: int
    keep: bool  # true if it reports results on the benchmark, or if unsure
    reason: str


class TriageBatch(BaseModel):
    decisions: list[Triage]


class Claim(BaseModel):
    method: str
    backbone: str | None
    agent_type: AgentType
    setting: str | None
    version: str | None
    split: str | None
    subset: str | None
    metric: str
    score: float
    table_id: str
    row: int
    col: int
    row_label: str
    column_header: str


class Claims(BaseModel):
    claims: list[Claim]


class ErrorType(str, Enum):
    WRONG_BENCHMARK = "wrong_benchmark"
    WRONG_METRIC = "wrong_metric"
    WRONG_SPLIT_OR_SUBSET = "wrong_split_or_subset"
    WRONG_VERSION = "wrong_version"
    WRONG_METHOD = "wrong_method"
    WRONG_BACKBONE = "wrong_backbone"
    WRONG_SETTING = "wrong_setting"
    NOT_A_SCORE = "not_a_score"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class Verdict(BaseModel):
    claim_id: str
    supported: bool
    errors: list[ErrorType]
    explanation: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


class Origin(str, Enum):
    NEW_RESULT = "new_result"
    RERUN = "rerun"
    COPIED = "copied"
    UNKNOWN = "unknown"


class Provenance(BaseModel):
    claim_id: str
    origin: Origin
    explanation: str


class Provenances(BaseModel):
    items: list[Provenance]


# ── Pipeline record ──


class Status(str, Enum):
    PENDING = "pending"
    FAILED_CHECKS = "failed_checks"
    REFUTED = "refuted"
    NEEDS_REVIEW = "needs_review"
    ACCEPTED = "accepted"


class Record(BaseModel):
    claim_id: str
    paper_id: str
    paper_title: str
    paper_date: str | None
    claim: Claim
    excerpt: str = ""  # verbatim LaTeX row, filled by the harness (not the LLM)
    key: dict[str, str | None] = {}  # canonical ranking key
    failed_checks: list[str] = []
    verdict: Verdict | None = None
    origin: Origin | None = None
    status: Status = Status.PENDING
