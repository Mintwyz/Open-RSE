"""Small CPU regression task for harness integration; not a RecSys benchmark."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
args = parser.parse_args()
config = json.loads(Path(__file__).with_name("model.json").read_text())
weight, bias = 0.0, 0.0
train_x = [i / 10 for i in range(-10, 11)]
for _ in range(config["iterations"]):
    errors = [weight * x + bias - (2 * x + 1) for x in train_x]
    weight -= config["learning_rate"] * 2 * sum(e * x for e, x in zip(errors, train_x)) / len(train_x)
    bias -= config["learning_rate"] * 2 * sum(errors) / len(train_x)
args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
args.checkpoint.write_text(json.dumps({"weight": weight, "bias": bias}))

