"""Builds the slow-thinking calibration set D_slow (\\S4.1 of the paper):
500 correctly predicted, well-formed prompt-trace pairs from theta_S's own
validation-split generations, used by 01_head_reasoning_aware.py.

Filtering: parse_ok, exact_match, and all four section tags present.
Composition: a uniform random (seeded) sample of up to MAX_SAMPLES examples
from the filtered pool, with no stratification by rating.
"""
import json
import random

MAX_SAMPLES = 500  # total cap
RANDOM_SEED = 42

REQUIRED_TAGS = [
    "<analyze user>", "</analyze user>",
    "<analyze item>", "</analyze item>",
    "<match>", "</match>",
    "<rate>", "</rate>",
]


def load_filtered_samples(jsonl_path):
    all_samples = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                all_samples.append(json.loads(line))

    base_filter = [
        s for s in all_samples
        if s.get("parse_ok")
        and s.get("exact_match")
        and all(tag in s.get("prediction_text", "") for tag in REQUIRED_TAGS)
    ]

    rng = random.Random(RANDOM_SEED)
    selected = rng.sample(base_filter, min(MAX_SAMPLES, len(base_filter)))
    rng.shuffle(selected)
    return selected
