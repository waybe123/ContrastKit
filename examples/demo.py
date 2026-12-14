import torch

from contrastkit import SimCLR, SSLTrainer, dataset, evaluate

torch.manual_seed(7)
m = SimCLR()
parts = dataset()
SSLTrainer(m).fit(parts[0], steps=10)
print(evaluate(m, parts)["knn"]["accuracy"])
