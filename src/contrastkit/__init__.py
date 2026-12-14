from .core import MoCo, SimCLR, SSLTrainer, Unlabeled, dataset, nt_xent, view
from .evaluation import collapse, embed, evaluate, experiment

__all__ = [
    "SimCLR",
    "MoCo",
    "SSLTrainer",
    "dataset",
    "nt_xent",
    "Unlabeled",
    "view",
    "evaluate",
    "embed",
    "collapse",
    "experiment",
]


def main() -> None:
    from .cli import run

    run()
