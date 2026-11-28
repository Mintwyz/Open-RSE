"""HSTU's upstream defaults, candidate settings and supported workflow methods."""

TASK = "hstu"
DATASET = "beauty"
METRIC = "ndcg_at_10"
SETTINGS = {"num_blocks": (4, 3, 2)}
PLAN_KEYS = {"model": "num_blocks"}
