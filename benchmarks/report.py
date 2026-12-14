import json
from pathlib import Path

import torch

from contrastkit import experiment

result = experiment("cuda" if torch.cuda.is_available() else "cpu", plot=True)
Path("benchmarks/summary.json").write_text(json.dumps(result, indent=2))
