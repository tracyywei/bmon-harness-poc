from typing import Literal

from pydantic import BaseModel, Field, field_validator

Modality = Literal["text", "image-text"]


class Evidence(BaseModel):
    quote: str
    page: int | None = None


class Baseline(BaseModel):
    model: str
    metric: str
    score: float | str
    split: str | None = None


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
