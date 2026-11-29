"""Data contracts. `Benchmark` is the interface with the corpus/registry side."""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


def norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9@.%]+", "", (s or "").casefold())


def norm_label(s: str | None) -> str:
    """norm(), ignoring a trailing unit or abbreviation dot: 'Acc. (%)' is 'Acc'."""
    return re.sub(r"[.%]+$", "", norm(s)) or norm(s)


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


class Term(BaseModel):
    """A vocabulary entry (version, split or subset value). Written as a bare string, or with the other spellings
    papers use: {"name": "Hard", "aliases": ["CulturalBench-Hard"]}. Claims are keyed by `name`."""
    name: str
    aliases: list[str] = []
    # subsets only: the coarser subset value this one breaks down, e.g. Counting -> Descriptive. Lets a reader walk
    # from a citing paper's coarse "Reasoning" number down to the defining paper's sub-type boards.
    parent: str | None = None

    @property
    def spellings(self) -> list[str]:
        return [self.name, *self.aliases]


def terms(v):
    return [{"name": x} if isinstance(x, str) else x for x in v]


class Metric(BaseModel):
    name: str
    aliases: list[str] = []
    higher_is_better: bool = True
    description: str | None = None  # how it is scored, e.g. "binary correctness assigned by GPT-4o"; shown to the LLMs
    # scores are percentages (registry baselines use 0-100); a table that prints fractions (0.873) is ranked x100
    percent: bool = False


class SubsetGroup(BaseModel):
    """One dimension the defining paper breaks results down by, e.g. Region or Question-Type."""
    model_config = ConfigDict(extra="allow")
    _values = field_validator("values", mode="before")(terms)
    name: str
    values: list[Term]
    # where the paper reports results by this dimension, e.g. "Tables 10-11, Fig 4"; None = defined, no results
    source: str | None = None


class BaselineKind(str, Enum):
    MODEL = "model"          # a system under evaluation: ranked like any extracted claim
    HUMAN = "human"          # the rest are reference points: shown beside every matching board, never ranked
    RANDOM = "random"
    HEURISTIC = "heuristic"  # e.g. an embedding-similarity heuristic


class Baseline(BaseModel):
    """A score reported in the benchmark's own paper, as recorded by the corpus side."""
    model_config = ConfigDict(extra="allow")
    method: str
    score: float
    metric: str
    kind: BaselineKind = BaselineKind.MODEL
    backbone: str | None = None
    agent_type: AgentType = AgentType.UNKNOWN
    split: str | None = None
    subset: str | None = None  # None = overall
    version: str | None = None
    source: str | None = None  # where in the defining paper, e.g. "Table 10"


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
    # any of these may be empty: the registry deliberately includes benchmarks that lack them.
    # Each entry is a string or a Term ({"name", "aliases"}). subsets is a flat list of entries, or grouped by
    # dimension: [{"name": "Region", "values": [...], "source": "Table 10"}].
    splits: list[Term] = []
    # the split to assume when a paper names none and no re-run anchor settles it (see stages.infer_splits).
    # Unset = the benchmark's test split (any spelling of "test"), or plain "test" when the registry lists no splits.
    # Ranked rows that get it are flagged split_source="assumed".
    default_split: str | None = None
    # the default category for a benchmark with no overall (no "overall" subset value and no baseline without a
    # subset): every claim the harness keys as overall, a bare "CharXiv" number or a paper's own average, is ranked
    # under it instead, flagged subset_source="assumed" (CharXiv: Reasoning). Unset = those claims are not ranked.
    # Benchmarks whose paper computes an overall (CulturalBench, FLEX) keep it and ignore this field.
    unqualified_subset: str | None = None
    subsets: list[SubsetGroup] = []
    versions: list[Term] = []
    baselines: list[Baseline] = []
    leaderboard_url: str | None = None  # official leaderboard, if any; recorded only, not scraped
    notes: list[str] = []  # breakdowns the schema can't hold (by-time slices, ablations); recorded only

    @model_validator(mode="after")
    def _has_defining_paper(self) -> Benchmark:
        if not (self.arxiv_id or self.doi):
            raise ValueError(f"benchmark {self.id!r}: needs arxiv_id or doi for its defining paper")
        return self

    _terms = field_validator("splits", "versions", mode="before")(terms)

    @field_validator("subsets", mode="before")
    @classmethod
    def _group_flat_subsets(cls, v):
        def is_group(x):
            return isinstance(x, SubsetGroup) or isinstance(x, dict) and "values" in x
        flat = [x for x in v if not is_group(x)]
        return ([{"name": "", "values": flat}] if flat else []) + [x for x in v if is_group(x)]

    @model_validator(mode="after")
    def _references_exist(self) -> Benchmark:
        if self.default_split is not None and self.default_split not in {t.name for t in self.splits}:
            raise ValueError(f"benchmark {self.id!r}: default_split {self.default_split!r} is not one of its splits")
        names = {t.name for t in self.subset_terms}
        if self.unqualified_subset is not None and self.unqualified_subset not in names:
            raise ValueError(f"benchmark {self.id!r}: unqualified_subset {self.unqualified_subset!r} is not a subset")
        for t in self.subset_terms:
            if t.parent is not None and (t.parent not in names or t.parent == t.name):
                raise ValueError(f"benchmark {self.id!r}: subset {t.name!r} has unknown parent {t.parent!r}")
        return self

    @model_validator(mode="after")
    def _spellings_unique(self) -> Benchmark:
        # the ranking key holds a bare value, so each spelling must resolve to one entry (and one subset dimension)
        for field, vocab in (("splits", self.splits), ("versions", self.versions), ("subsets", self.subset_terms)):
            seen: dict[str, int] = {}
            for i, t in enumerate(vocab):
                for sp in dict.fromkeys(map(norm_label, t.spellings)):
                    if seen.setdefault(sp, i) != i:
                        raise ValueError(f"benchmark {self.id!r}: {field} spelling {sp!r} is used by both "
                                         f"{vocab[seen[sp]].name!r} and {t.name!r}")
        return self

    @property
    def subset_terms(self) -> list[Term]:
        return [v for g in self.subsets for v in g.values]

    @property
    def assumed_split(self) -> str | None:
        """The split an unstated, un-inferable claim is ranked under: default_split, else the test split, else "test"
        for a benchmark whose registry lists no splits. None only when the splits are listed and none is a test split
        (e.g. FLEX's Zero-shot/Few-shot)."""
        if self.default_split:
            return self.default_split
        if not self.splits:
            return "test"
        return next((t.name for t in self.splits if "test" in map(norm_label, t.spellings)), None)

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
        return next((m for m in self.metrics if norm_label(name) in {norm_label(x) for x in [m.name, *m.aliases]}),
                    None)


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


class WebHit(BaseModel):
    title: str
    url: str  # link to the paper, ideally arxiv.org/abs/<id>


class WebHits(BaseModel):
    papers: list[WebHit]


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
