"""Pydantic models for LLM judge outputs and benchmark registry records."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Modality = Literal["text", "image-text"]
EVIDENCE_FIELDS = ("official_metrics", "splits", "subsets", "versions")


class Evidence(BaseModel):
    quote: str
    page: int | None = None


class Baseline(BaseModel):
    model: str
    metric: str
    score: float | str
    split: str | None = None
    evidence: Evidence | None = None


class ScreenDecision(BaseModel):
    include: bool
    modality: Modality | None = None
    reason: str


class ExtractedBenchmark(BaseModel):
    benchmark_name: str
    modality: Modality
    official_metrics: list[str] | None = None
    splits: list[str] | None = None
    subsets: list[str] | None = None
    versions: list[str] | None = None
    baselines: list[Baseline] | None = None
    evidence: dict[str, Evidence] = Field(default_factory=dict)

    @field_validator("official_metrics", "splits", "subsets", "versions",
                     mode="before")
    @classmethod
    def split_comma_string(cls, value):
        """Turns a comma-separated string into a list of items."""
        if not isinstance(value, str):
            return value
        items = [item.strip() for item in value.split(",") if item.strip()]
        return items or None


class Extraction(BaseModel):
    reports_results: bool
    benchmarks: list[ExtractedBenchmark]


class BenchmarkRecord(ExtractedBenchmark):
    paper_id: str
    title: str
    venue: str
    track: str
    year: int
    url: str
    text_source: Literal["arxiv", "pdf"]

    @model_validator(mode="after")
    def require_evidence(self):
        """Requires a quote and page for every non-null evidence field and
        every baseline."""
        for name in EVIDENCE_FIELDS:
            evidence = self.evidence.get(name)
            if getattr(self, name) is not None and (
                    evidence is None or evidence.page is None):
                raise ValueError(f"{name} has no evidence with a page")
        for baseline in self.baselines or []:
            if baseline.evidence is None or baseline.evidence.page is None:
                raise ValueError(f"baseline {baseline.model} has no evidence "
                                 "with a page")
        return self
