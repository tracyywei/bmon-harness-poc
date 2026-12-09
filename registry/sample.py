"""Draw a completeness-stratified sample of registry records for manual review.

Completeness is the number of splits, subsets, versions and baselines a
record has. Draws up to PER_LEVEL records at random from each completeness
level (0-4) and writes them to data/review_sample.csv with empty reviewer
columns.
"""

import json

import pandas as pd

from extract import REGISTRY_PATH
from screen import DATA_DIR

SAMPLE_PATH = DATA_DIR / "review_sample.csv"
COMPLETENESS_FIELDS = ["splits", "subsets", "versions", "baselines"]
PER_LEVEL = 10
SEED = 0


def is_present(value):
    return isinstance(value, list) and len(value) > 0


def main():
    registry = pd.read_json(REGISTRY_PATH, lines=True)
    registry["completeness"] = (
        registry[COMPLETENESS_FIELDS]
        .apply(lambda col: col.map(is_present))
        .sum(axis=1)
    )

    samples = []
    for level in range(len(COMPLETENESS_FIELDS) + 1):
        group = registry[registry["completeness"] == level]
        n = min(PER_LEVEL, len(group))
        if n < PER_LEVEL:
            print(f"completeness {level}: only {n} of {PER_LEVEL} available")
        samples.append(group.sample(n=n, random_state=SEED))
    sample = pd.concat(samples)

    for column in ["official_metrics", *COMPLETENESS_FIELDS, "evidence"]:
        sample[column] = sample[column].map(
            lambda v: (json.dumps(v, ensure_ascii=False)
                       if isinstance(v, (list, dict)) else None)
        )
    sample["meets_criteria"] = ""
    sample["notes"] = ""
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Wrote {len(sample)} records to {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
