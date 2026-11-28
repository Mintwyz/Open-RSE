import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--predictions", type=Path, required=True)
args = parser.parse_args()
model = json.loads(args.checkpoint.read_text())
xs = [i / 10 + 0.05 for i in range(-10, 10)]
args.predictions.write_text(json.dumps([model["weight"] * x + model["bias"] for x in xs]))

