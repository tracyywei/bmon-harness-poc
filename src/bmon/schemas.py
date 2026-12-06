from __future__ import annotations

import re
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, WithJsonSchema, field_validator, model_validator


def norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9@.%]+", "", (s or "").casefold())


def norm_label(s: str | None) -> str:
    return re.sub(r"[.%]+$", "", norm(s)) or norm(s)


class AgentType(str, Enum):
    STANDALONE_MODEL = "standalone_model"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"
    HUMAN = "human"
    UNKNOWN = "unknown"


class Term(BaseModel):
    name: str
    aliases: list[str] = []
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
    description: str | None = None
    percent: bool = False


class SubsetGroup(BaseModel):
    model_config = ConfigDict(extra="allow")
    _values = field_validator("values", mode="before")(terms)
    name: str
    values: list[Term]
    source: str | None = None


class BaselineKind(str, Enum):
    MODEL = "model"
    HUMAN = "human"
    RANDOM = "random"
    HEURISTIC = "heuristic"


class Baseline(BaseModel):
    model_config = ConfigDict(extra="allow")
    method: str
    score: float
    metric: str
    kind: BaselineKind = BaselineKind.MODEL
    backbone: str | None = None
    agent_type: AgentType = AgentType.UNKNOWN
    split: str | None = None
    subset: str | None = None
    version: str | None = None
    source: str | None = None


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    aliases: list[str] = []
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    date: str | None = None
    metrics: list[Metric]
    splits: list[Term] = []
    default_split: str | None = None
    unqualified_subset: str | None = None
    unqualified_subset_evidence: str | None = None
    subsets: list[SubsetGroup] = []
    versions: list[Term] = []
    baselines: list[Baseline] = []
    leaderboard_url: str | None = None
    notes: list[str] = []
    models: list[Term] = []

    @model_validator(mode="after")
    def _has_defining_paper(self) -> Benchmark:
        if not (self.arxiv_id or self.doi):
            raise ValueError(f"benchmark {self.id!r}: needs arxiv_id or doi for its defining paper")
        return self

    _terms = field_validator("splits", "versions", "models", mode="before")(terms)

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
        for field, vocab in (("splits", self.splits), ("versions", self.versions), ("subsets", self.subset_terms)):
            seen: dict[str, int] = {}
            for i, t in enumerate(vocab):
                for sp in dict.fromkeys(map(norm_label, t.spellings)):
                    if seen.setdefault(sp, i) != i:
                        raise ValueError(f"benchmark {self.id!r}: {field} spelling {sp!r} is used by both "
                                         f"{vocab[seen[sp]].name!r} and {t.name!r}")
        check_model_aliases(self.models, f"benchmark {self.id!r}")
        return self

    @property
    def subset_terms(self) -> list[Term]:
        return [v for g in self.subsets for v in g.values]

    @property
    def assumed_split(self) -> str | None:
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


def check_model_aliases(models: list[Term], where: str) -> None:
    from bmon.models import model_key

    seen: dict[str, str] = {}
    for t in models:
        for sp in t.spellings:
            if seen.setdefault(model_key(sp), t.name) != t.name:
                raise ValueError(f"{where}: model spelling {sp!r} is used by both {seen[model_key(sp)]!r} and {t.name!r}")


class Registry(BaseModel):
    model_config = ConfigDict(extra="allow")
    benchmarks: list[Benchmark]
    models: list[Term] = []

    _terms = field_validator("models", mode="before")(terms)

    @model_validator(mode="after")
    def _share_models(self) -> Registry:
        for b in self.benchmarks:
            own = {t.name for t in b.models}
            b.models = b.models + [t for t in self.models if t.name not in own]
            check_model_aliases(b.models, f"benchmark {b.id!r}")
        return self


class Paper(BaseModel):
    paper_id: str
    title: str
    abstract: str | None = None
    date: str | None = None
    arxiv_id: str | None = None
    contexts: list[str] = []


class Table(BaseModel):
    id: str
    label: str | None
    caption: str
    header: list[list[str]]
    rows: list[list[str]]
    raw_rows: list[str]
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
    related_spans: list[tuple[int, int]]
    sections: list[tuple[int, int, str]] = []
    paragraphs: list[str]
    tables: list[Table]


class Triage(BaseModel):
    index: int
    keep: bool
    reason: str


class TriageBatch(BaseModel):
    decisions: list[Triage]


class WebHit(BaseModel):
    title: str
    url: str


class WebHits(BaseModel):
    papers: list[WebHit]


class QuestionSet(str, Enum):
    OFFICIAL = "official"
    SUBSAMPLE = "subsample"
    MODIFIED = "modified"


class Scorer(str, Enum):
    OFFICIAL = "official"
    OTHER = "other"


class Protocol(BaseModel):
    """How a score departs from the benchmark's official evaluation. A claim with no Protocol (None) is official."""
    question_set: QuestionSet
    scorer: Scorer
    note: str

    @property
    def official(self) -> bool:
        return self.question_set == QuestionSet.OFFICIAL and self.scorer == Scorer.OFFICIAL

    @property
    def label(self) -> str | None:
        parts = ([f"{self.question_set.value} questions"] if self.question_set != QuestionSet.OFFICIAL else []) + (
            ["non-official scorer"] if self.scorer != Scorer.OFFICIAL else [])
        return " + ".join(parts) or None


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
    part: int = 0
    row_label: str
    column_header: str
    protocol: Protocol | None = None


ROW_FIELDS = ("table_id", "row", "row_label", "method", "backbone", "agent_type")


class ClaimCell(BaseModel):
    col: int
    part: int
    score: float
    setting: str | None
    version: str | None
    split: str | None
    subset: str | None
    metric: str
    protocol: Protocol | None


class ClaimRow(BaseModel):
    table_id: str
    row: int
    row_label: str
    method: str
    backbone: str | None
    agent_type: AgentType
    cells: list[ClaimCell]


class ClaimRows(BaseModel):
    rows: list[ClaimRow]

    def claims(self) -> list[Claim]:
        return [Claim(**r.model_dump(exclude={"cells"}), **c.model_dump(), column_header="")
                for r in self.rows for c in r.cells]

    @classmethod
    def of(cls, claims: list[Claim]) -> ClaimRows:
        rows: dict[tuple, dict] = {}
        for c in claims:
            d = c.model_dump()
            row = rows.setdefault(tuple(d[f] for f in ROW_FIELDS), {**{f: d[f] for f in ROW_FIELDS}, "cells": []})
            row["cells"].append({f: d[f] for f in ClaimCell.model_fields})
        return cls.model_validate({"rows": list(rows.values())})


class ErrorType(str, Enum):
    WRONG_BENCHMARK = "wrong_benchmark"
    WRONG_METRIC = "wrong_metric"
    WRONG_SUBSET = "wrong_subset"
    WRONG_SPLIT = "wrong_split"
    WRONG_VERSION = "wrong_version"
    WRONG_METHOD = "wrong_method"
    WRONG_BACKBONE = "wrong_backbone"
    WRONG_SETTING = "wrong_setting"
    NOT_A_SCORE = "not_a_score"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


OFFERED_ERRORS = [e.value for e in ErrorType]


class Verdict(BaseModel):
    claim_id: str
    supported: bool
    errors: list[Annotated[ErrorType, WithJsonSchema({"type": "string", "enum": OFFERED_ERRORS})]]
    explanation: str
    protocol_fix: Protocol | None = None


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


class BackboneSource(str, Enum):
    SETUP_SECTION = "setup_section"
    PAPER = "paper"
    KNOWLEDGE = "knowledge"
    NONE = "none"


class MethodInfo(BaseModel):
    """Identify stage output for one method label of one table."""
    index: int
    name: str
    backbone: str | None
    source: BackboneSource
    evidence: str
    is_paper_method: bool
    applied_to_backbone: bool = False


class MethodInfos(BaseModel):
    methods: list[MethodInfo]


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
    excerpt: str = ""
    key: dict[str, str | None] = {}
    failed_checks: list[str] = []
    verdict: Verdict | None = None
    origin: Origin | None = None
    status: Status = Status.PENDING
    method_as_extracted: str | None = None
    backbone_source: BackboneSource | None = None
    backbone_evidence: str | None = None
    review_flags: list[str] = []
    row_block: str = ""
    aggregate_of: list[int] = []
    version_source: str | None = None
    protocol_fixed: bool = False
    protocol_as_extracted: Protocol | None = None
    verify_skipped: bool = False
