import json
import logging
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import datasets, models
from torchvision import transforms as T

from .meter import Meter


def dataset(name: str = "digits", root: str = "runs/data", download: bool = False):
    """Return split datasets. Only explicit download=True enables downloads."""
    if name == "digits":
        from sklearn.datasets import load_digits

        x, y = load_digits(return_X_y=True)
        data = torch.utils.data.TensorDataset(
            torch.tensor(x, dtype=torch.float32).reshape(-1, 1, 8, 8).repeat(1, 3, 1, 1) / 16,
            torch.tensor(y),
        )
    else:
        transform = T.Compose(
            [T.Resize((32, 32)), T.Lambda(lambda x: x.convert("RGB")), T.ToTensor()]
        )
        if name == "folder":
            data = datasets.ImageFolder(root, transform)
        elif name in ["CIFAR10", "MNIST", "FashionMNIST"]:
            cls = getattr(datasets, name)
            train, test = [
                cls(root, train=flag, transform=transform, download=download)
                for flag in [True, False]
            ]
            return (
                *torch.utils.data.random_split(
                    train, [0.9, 0.1], generator=torch.Generator().manual_seed(19)
                ),
                test,
            )
        else:
            raise ValueError(name)
    return torch.utils.data.random_split(
        data, [0.7, 0.1, 0.2], generator=torch.Generator().manual_seed(19)
    )


class Unlabeled(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> Tensor:
        row = self.data[i]
        return row if isinstance(row, Tensor) else row[0]


def view(x: Tensor, color: bool = False, blur: float = 0.1) -> Tensor:
    """Independent random crops and photometric changes on RGB BCHW batches."""
    n = len(x)

    def rand():
        return torch.rand(n, 1, 1, 1, device=x.device)

    s = 0.80 + 0.20 * rand()
    grid = F.affine_grid(
        torch.eye(2, 3, device=x.device).expand(n, -1, -1), (n, 3, 16, 16), align_corners=False
    )
    grid = grid * s + (1 - s) * (torch.rand(n, 1, 1, 2, device=x.device) * 2 - 1)
    z = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    if color:
        z = torch.where(rand() < 0.5, z.flip(-1), z)
        z = z * (0.7 + 0.6 * torch.rand(n, 3, 1, 1, device=x.device))
        z = torch.where(rand() < 0.2, z.mean(1, keepdim=True), z)
    z = (z - 0.5) * (0.8 + rand() * 0.4) + 0.5 + (rand() - 0.5) * 0.16
    if blur:
        z = torch.where(rand() < blur, T.functional.gaussian_blur(z, 3, 0.65), z)
    return (z.clamp(0, 1) - 0.5) * 2


def prepare(x: Tensor) -> Tensor:
    return (F.interpolate(x, size=16, mode="bilinear", align_corners=False) - 0.5) * 2


def nt_xent(a: Tensor, b: Tensor, temperature: float = 0.2) -> Tensor:
    if a.shape != b.shape or len(a) < 2 or temperature <= 0:
        raise ValueError("Need matching batches, N>=2 and positive temperature")
    z = F.normalize(torch.cat((a, b)).float())
    scores = z @ z.T / temperature
    i = torch.arange(len(z), device=z.device)
    return F.cross_entropy(scores.fill_diagonal_(-torch.inf), (i + len(a)) % len(z))


def encoder(architecture: str = "cnn") -> tuple:
    if architecture == "resnet18":
        net = models.resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = net.fc = nn.Identity()
        return net, 512
    if architecture != "cnn":
        raise ValueError(architecture)
    return nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1),
        nn.GroupNorm(4, 24),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.GroupNorm(4, 32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(512, 64),
    ), 64


class SimCLR(nn.Module):
    def __init__(
        self,
        architecture: str = "cnn",
        custom: tuple | None = None,
        dim: int = 32,
        temperature: float = 0.2,
        mlp: bool = True,
    ):
        super().__init__()
        self.encoder, self.width = custom or encoder(architecture)
        self.projector = (
            nn.Sequential(nn.Linear(self.width, 128), nn.ReLU(), nn.Linear(128, dim))
            if mlp
            else nn.Linear(self.width, dim)
        )
        if temperature <= 0:
            raise ValueError("Positive temperature required")
        self.temperature = temperature

    def encode(self, x: Tensor, normalize: bool = False) -> Tensor:
        h = self.encoder(x)
        return F.normalize(h) if normalize else h

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return nt_xent(
            self.projector(self.encode(a)), self.projector(self.encode(b)), self.temperature
        )


class MoCo(SimCLR):
    def __init__(self, queue_size: int = 512, momentum: float = 0.99, dim: int = 32, **kwargs):
        super().__init__(dim=dim, **kwargs)
        if not 0 <= momentum < 1 or queue_size < 1:
            raise ValueError("Invalid momentum or queue size")
        self.key = deepcopy(nn.Sequential(self.encoder, self.projector)).requires_grad_(False)
        self.momentum = momentum
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, dim)))
        self.register_buffer("pointer", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self) -> None:
        for k, q in zip(
            self.key.parameters(),
            list(self.encoder.parameters()) + list(self.projector.parameters()),
        ):
            k.lerp_(q, 1 - self.momentum)

    @torch.no_grad()
    def enqueue(self, k: Tensor) -> None:
        n = len(self.queue)
        idx = (torch.arange(len(k), device=k.device) + self.pointer) % n
        self.queue[idx[-n:]] = k[-n:].float()
        self.pointer.add_(len(k)).remainder_(n)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        q = F.normalize(self.projector(self.encode(a)).float())
        with torch.no_grad():
            if self.training:
                self.update()
            k = F.normalize(self.key(b).float())
        logits = torch.cat(((q * k).sum(1, keepdim=True), q @ self.queue.clone().T), 1)
        if self.training:
            self.enqueue(k)
        return F.cross_entropy(
            logits / self.temperature, torch.zeros(len(q), device=q.device, dtype=torch.long)
        )


def state(
    path: Path, model: nn.Module, opt: torch.optim.Optimizer, sched, scaler, step: int | None = None
) -> int:
    """Only resume trusted, local training state."""
    from safetensors.torch import load_model, save_model

    path.mkdir(parents=True, exist_ok=True)
    weights = str(path / "weights.safetensors")
    file = path / "training.pt"
    gpu = next(model.parameters()).is_cuda
    if step is not None:
        save_model(model, weights)
        torch.save(
            dict(
                step=step,
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                amp=scaler.state_dict(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if gpu else None,
            ),
            file,
        )
        return step
    load_model(model, weights)
    data = torch.load(file, map_location="cpu", weights_only=True)
    opt.load_state_dict(data["opt"])
    sched.load_state_dict(data["sched"])
    scaler.load_state_dict(data["amp"])
    torch.set_rng_state(data["rng"])
    if gpu and data["cuda"] is not None:
        torch.cuda.set_rng_state(data["cuda"])
    return data["step"]


class SSLTrainer:
    def __init__(self, model: SimCLR):
        self.model = model

    def fit(
        self,
        data,
        steps: int = 100,
        batch: int = 64,
        path: str = "runs/demo",
        seed: int = 7,
        lr: float = 0.001,
        optimizer: str = "adamw",
        amp: bool = False,
        color: bool = False,
        resume: bool = False,
        until: int | None = None,
    ) -> dict:
        torch.manual_seed(seed)
        m = self.model.train()
        dev = next(m.parameters()).device
        opt = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[optimizer](m.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        scaler = torch.amp.GradScaler(dev.type, enabled=amp and dev.type == "cuda")
        folder = Path(path)
        start = state(folder, m, opt, sched, scaler) if resume else 0
        end = until or steps
        if not start < end <= steps or batch < 2 or batch > len(data):
            raise ValueError("Invalid budget or batch")
        data = Unlabeled(data)
        rows = []
        with Meter(dev) as meter:
            for i in range(start, end):
                x = torch.stack([data[j] for j in torch.randperm(len(data))[:batch].tolist()]).to(
                    dev
                )
                opt.zero_grad()
                with torch.autocast(dev.type, enabled=amp):
                    loss = m(view(x, color), view(x, color))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    m.eval()
                    h = m.encode(prepare(x))
                    m.train()
                    rows.append(
                        dict(
                            step=i + 1,
                            loss=loss.item(),
                            lr=sched.get_last_lr()[0],
                            norm=h.norm(dim=1).mean().item(),
                            variance=h.var(0).mean().item(),
                        )
                    )
                if scaler.get_scale() >= scale:
                    sched.step()
                if i % 20 == 0:
                    logging.info("%s", rows[-1])
        state(folder, m, opt, sched, scaler, end)
        result = dict(
            history=rows, images_s=len(rows) * batch / meter.stats["seconds"], **meter.stats
        )
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        return result
