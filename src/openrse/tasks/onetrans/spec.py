"""Candidate settings and workflow capabilities for OneTrans on KuaiSAR v2."""

TASK = "onetrans"
DATASET = "kuaisar_v2"
METRIC = "auc"
SETTINGS = {"learning_rate": (0.001, 0.0005, 0.002)}
PLAN_KEYS = {}


def prepare_loop(cfg, folder, prior_run):
    """Fit a policy when a custom configuration declares a completed prior study."""
    from openrse.evolution.policy import prepare_policy

    policy = folder / "policy"
    prepare_policy([prior_run], policy)
    cfg.research_checkpoint = policy / "checkpoint.json"
    cfg.policy_observations = policy / "observations.json"
