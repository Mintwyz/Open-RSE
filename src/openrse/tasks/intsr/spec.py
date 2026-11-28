"""Candidate settings and workflow capabilities for IntSR on Amazon Kindle."""

TASK = "intsr"
DATASET = "Amazon"
METRIC = "macro_ndcg_at_10"
SETTINGS = {"normalize_precomputed_queries": (1, 0)}
PLAN_KEYS = {"feature": "normalize_precomputed_queries"}
