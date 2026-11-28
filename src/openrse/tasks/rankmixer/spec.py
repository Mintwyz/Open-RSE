"""Candidate settings and workflow capabilities for RankMixer on Criteo-5M."""

TASK = "rankmixer"
DATASET = "criteo5m"
METRIC = "auc"
SETTINGS = {"lr_dense": (0.001, 0.0005, 0.002)}
PLAN_KEYS = {}
