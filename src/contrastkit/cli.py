import argparse
import json
import logging
from pathlib import Path

import torch
from safetensors.torch import load_model

from . import MoCo, SimCLR, SSLTrainer, collapse, dataset, embed, evaluate, experiment


def run() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", action="version", version="1.0.0")
    p.add_argument("action", choices="train resume embed probe evaluate benchmark inspect".split())
    p.add_argument("--config", default="configs/demo.json")
    p.add_argument("--path", default="runs/demo")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="features.npy")
    p.add_argument("--until", type=int)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING)
    cfg = json.loads(Path(a.config).read_text())
    if a.action == "benchmark":
        print(json.dumps(experiment(a.device, cfg.get("steps", 120))))
        return
    torch.manual_seed(cfg.get("seed", 7))
    m = {"simclr": SimCLR, "moco": MoCo}[cfg.pop("method")](**cfg.pop("model", {})).to(a.device)
    splits = dataset(
        cfg.pop("dataset", "digits"), cfg.pop("root", "runs/data"), cfg.pop("download", False)
    )
    options = cfg.pop("evaluation", {})
    if a.action in ["train", "resume"]:
        r = SSLTrainer(m).fit(
            splits[0], path=a.path, resume=a.action == "resume", until=a.until, **cfg
        )
    else:
        load_model(m, str(Path(a.path) / "weights.safetensors"))
        if a.action in ["probe", "evaluate"]:
            r = evaluate(m, splits, **options)
            if a.action == "probe":
                r = r["linear"]
        elif a.action == "inspect":
            r = dict(width=m.width, parameters=sum(q.numel() for q in m.parameters()))
        else:
            x = torch.cat(
                [embed(m, b) for b, _ in torch.utils.data.DataLoader(splits[2], batch_size=128)]
            )
            if a.output.endswith(".npy"):
                import numpy as np

                np.save(a.output, x.numpy())
            elif a.output.endswith(".safetensors"):
                from safetensors.torch import save_file

                save_file({"features": x}, a.output)
            else:
                raise ValueError("Unknown export extension")
            r = collapse(x)
    print(json.dumps(r))
