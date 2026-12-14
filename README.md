![ContrastKit](docs/logo.svg)

# ContrastKit

A lightweight self-supervised learning toolkit featuring contrastive representation learning, SimCLR, momentum contrast, linear probing, and embedding quality evaluation.

## Installation

Use Python 3.10–3.12. Local measurements used Windows 11 x64, CPython 3.12.16, torch 2.8.0+cu128, i7-12700H, two CPU threads and RTX 3060 Laptop 6 GB. Other platforms require independent verification.

```sh
pip install git+https://github.com/waybe123/ContrastKit.git@v1.0.0
# For examples and benchmarks, clone the repository and run from its root
pip install -e ".[dev]"
contrastkit --help
```

## Representation learning

```mermaid
flowchart LR
 X[Image] --> A[Crop and jitter A]
 X --> B[Crop and jitter B]
 A --> Q[Online CNN]
 B --> K[Shared or EMA encoder]
 Q --> P[Projection]
 K --> R[Key projection]
 P --> L[Contrastive loss]
 R --> L
 R --> M[MoCo FIFO negatives]
 M --> L
 Q --> F[Frozen features for probes]
```

SimCLR concatenates two batches of N normalized projections. For row i the target is (i+N) mod 2N. NT-Xent minimizes negative log softmax of cosine similarities divided by temperature, excluding the diagonal. MoCo uses a separate key network updated by θk ← mθk + (1−m)θq, then contrasts a matched key against a circular bank of earlier keys. Defaults are m=0.99, 512 negatives, temperature 0.2 and 32 projection dimensions.

```python
from contrastkit import dataset, MoCo, SSLTrainer, embed, evaluate
parts = dataset()
model = MoCo()
SSLTrainer(model).fit(parts[0], steps=120)
feature = embed(model, parts[2][0][0], normalize=True)
scores = evaluate(model, parts)
```

Use SimCLR or MoCo with architecture="resnet18" for the small-input ResNet variant or custom=(module, width) for a batch-to-vector encoder. Set mlp=False for linear projection. Pass RGB float tensors in [0,1] to embed, optionally with path ending in .npy or .safetensors. encode expects already prepared inputs. Training samples two independent resized crops, intensity jitter and occasional blur. Set color=true for flips, channel jitter and grayscale on suitable images. Inference uses deterministic resize to 16×16 and normalization.

## CLI

```sh
contrastkit train --until 60
contrastkit resume
contrastkit inspect
contrastkit embed --output features.npy
contrastkit probe
contrastkit evaluate
contrastkit benchmark --device cuda
python benchmarks/report.py
```

Use --config with a copy of [demo.json](configs/demo.json). Choose method simclr or moco, optimizer adamw or sgd, optional amp, model constructor options in model, and k, metric (cosine or euclidean) and weighted in evaluation. Keep config and --path fixed for resume. dataset accepts digits, MNIST, FashionMNIST, CIFAR10 or folder (ImageFolder class directories under root). Downloads require explicit download=true. Only digits was benchmarked. For outside data ensure independent train, validation and test samples. Subset overlap checks cannot identify copied images across folders. Benchmark always runs the digits comparison.

## Measured label efficiency

[UCI digits attribution and license](THIRD_PARTY.md). Fixed random split seed 19, 1,258 training, 180 validation, 359 test. No writer grouping. Each trained encoder used 120 CUDA updates of 64 images, seed 7 and the same initial CNN. SSL receives images only. The supervised reference sees full training labels even in the low-label columns. Each frozen 64-D representation gets a new logistic classifier fitted on nested training prefixes. Validation chooses C from 0.1 and 1 using all validation labels. Test labels are reserved for metrics and visualization. kNN uses five distance-weighted cosine neighbors from training only.

Encoder | 10% | 25% | 50% | 100% | Macro F1 (100%) | kNN | Effective rank | Embeddings/s
---|---:|---:|---:|---:|---:|---:|---:|---:
random|0.8524|0.9331|0.9582|0.9749|0.9737|0.9805|45.5|47643
simclr|0.9304|0.9666|0.9721|0.9749|0.9733|0.9777|33.6|146926
moco|0.9081|0.9526|0.9777|0.9805|0.9795|0.9805|33.3|150885
supervised|0.9777|0.9833|0.9721|0.9749|0.9739|0.9889|20.4|183961

SimCLR ended at loss 1.702 (4,194 images/s), MoCo at 3.491 (7,159 images/s). Different negative sets make these losses incomparable. Extraction includes transfers but excludes loading. SimCLR matched random features with full labels and did slightly worse on kNN. These single-seed runs include startup effects. See JSON for class errors, per-axis variance, cosine similarity, covariance and singular spectra. Effective rank is exp(entropy of normalized centered singular values), defined here as zero for constant features. No one statistic establishes collapse.

![Held-out SimCLR PCA](docs/pca.png)
![Test queries and neighbors](docs/neighbors.png)

The plots illustrate local structure only. No BYOL or large-scale validation is claimed.

## Measurement notes

[Machine-readable results](benchmarks/summary.json) use seconds and bytes. RAM is sampled process RSS at 5 ms intervals including runtime overhead and may miss short peaks. VRAM is peak PyTorch allocation where CUDA is used. Null means unmeasured or CPU only. These are short local runs with no statistical guarantee. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 2. See [security](SECURITY.md) before loading external data and [third-party notices](THIRD_PARTY.md) for dependencies.

