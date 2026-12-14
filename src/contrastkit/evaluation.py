import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch.nn import functional as F

from .core import SimCLR, prepare
from .meter import Meter


@torch.no_grad()
def embed(
    model: SimCLR, images: torch.Tensor, normalize: bool = False, path: str | None = None
) -> torch.Tensor:
    """Embed CHW or BCHW float RGB images in [0,1]."""
    model.eval()
    if images.ndim == 3:
        images = images.unsqueeze(0)
    z = model.encode(prepare(images.to(next(model.parameters()).device)), normalize).cpu()
    if path:
        if path.endswith(".npy"):
            np.save(path, z.numpy())
        elif path.endswith(".safetensors"):
            save_file({"features": z.contiguous()}, path)
        else:
            raise ValueError("Use .npy or .safetensors")
    return z


def collapse(z: torch.Tensor) -> dict:
    x = z.double()
    centered = x - x.mean(0)
    s = torch.linalg.svdvals(centered)
    p = s / s.sum().clamp_min(1e-15)
    cov = centered.T @ centered / max(len(x) - 1, 1)
    u = F.normalize(x)
    return dict(
        variance=cov.diag().tolist(),
        mean_cosine=float(
            (u.sum(0).square().sum() - u.square().sum()) / max(len(u) * (len(u) - 1), 1)
        ),
        covariance_norm=cov.norm().item(),
        off_diagonal_abs=cov.fill_diagonal_(0).abs().mean().item(),
        singular_values=s.tolist(),
        effective_rank=float(torch.exp(-torch.special.xlogy(p, p).sum())) if s.sum() > 0 else 0.0,
    )


def metrics(y, pred) -> dict:
    cm = confusion_matrix(y, pred)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        confusion=cm.tolist(),
        per_class=(cm.diagonal() / cm.sum(1).clip(1)).tolist(),
    )


def evaluate(
    model: SimCLR, splits: tuple, k: int = 5, metric: str = "cosine", weighted: bool = True
) -> dict:
    """Frozen features. Tune logistic regularization on validation only."""
    if len({id(s) for s in splits}) != 3:
        raise ValueError("Three distinct partitions required")
    for i, a in enumerate(splits):
        for b in splits[:i]:
            if (
                hasattr(a, "indices")
                and hasattr(b, "indices")
                and a.dataset is b.dataset
                and set(a.indices).intersection(b.indices)
            ):
                raise ValueError("Overlapping subsets")

    def extract(data):
        batches = list(torch.utils.data.DataLoader(data, batch_size=128))
        with Meter(next(model.parameters()).device) as meter:
            z = torch.cat([embed(model, x) for x, _ in batches])
        return z, torch.cat([y for _, y in batches]).numpy(), len(z) / meter.stats["seconds"]

    x, y, _ = extract(splits[0])
    v, w, _ = extract(splits[1])
    t, u, rate = extract(splits[2])
    scores = {}
    for frac in [0.1, 0.25, 0.5, 1.0]:
        n = int(len(x) * frac)
        candidates = [
            LogisticRegression(
                **({"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}),
                max_iter=1500,
            ).fit(x[:n], y[:n])
            for c in [0.1, 1.0]
        ]
        probe = max(candidates, key=lambda clf: clf.score(v, w))
        scores[str(frac)] = dict(
            **metrics(u, probe.predict(t)),
            C=1 / probe.alpha if hasattr(probe, "alpha") else probe.C,
            n=n,
        )
    knn = KNeighborsClassifier(
        n_neighbors=k, metric=metric, weights="distance" if weighted else "uniform"
    ).fit(x, y)
    return dict(
        linear=scores, knn=metrics(u, knn.predict(t)), collapse=collapse(t), embeddings_s=rate
    )


def experiment(device: str = "cpu", steps: int = 120, plot: bool = False) -> dict:
    from .core import MoCo, SSLTrainer, dataset

    splits = dataset()
    train = splits[0]
    results = {"sizes": list(map(len, splits)), "device": device, "steps": steps}
    for name, cls in [
        ("random", SimCLR),
        ("simclr", SimCLR),
        ("moco", MoCo),
        ("supervised", SimCLR),
    ]:
        torch.manual_seed(7)
        model = cls().to(device)
        info = {}
        if name == "supervised":
            head = torch.nn.Linear(model.width, 10).to(device)
            opt = torch.optim.AdamW([*model.encoder.parameters(), *head.parameters()], lr=0.001)
            with Meter(device) as meter:
                for _ in range(steps):
                    x, y = next(
                        iter(torch.utils.data.DataLoader(train, batch_size=64, shuffle=True))
                    )
                    loss = F.cross_entropy(head(model.encode(prepare(x.to(device)))), y.to(device))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            info = dict(**meter.stats, loss=loss.item())
        elif name != "random":
            info = SSLTrainer(model).fit(train, steps=steps, path="runs/" + name)
        results[name] = dict(training=info, **evaluate(model, splits))
        if plot and name == "simclr":
            import matplotlib.pyplot as plt
            from sklearn.decomposition import PCA

            def all_rows(d):
                return next(iter(torch.utils.data.DataLoader(d, batch_size=len(d))))

            x, y = all_rows(train)
            t, u = all_rows(splits[2])
            z = embed(model, t)
            coords = PCA(2).fit_transform(z)
            plt.scatter(*coords.T, c=u, cmap="tab10", s=15)
            plt.colorbar(ticks=range(10))
            plt.title("SimCLR / held-out digits / PCA")
            plt.savefig("docs/pca.png")
            plt.close()
            ids = (
                KNeighborsClassifier(5, metric="cosine")
                .fit(embed(model, x), y)
                .kneighbors(z[:5], return_distance=False)
            )
            fig, axes = plt.subplots(5, 6, figsize=(6, 5))
            for i, row in enumerate(axes):
                for ax, img in zip(row, [t[i], *x[ids[i]]]):
                    ax.imshow(img[0], cmap="gray")
                    ax.axis("off")
            fig.suptitle("Query at left and five training neighbors")
            fig.savefig("docs/neighbors.png")
            plt.close()
    return results
