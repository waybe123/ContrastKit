import json
import math
import sys

import pytest
import torch

from contrastkit import (
    MoCo,
    SimCLR,
    SSLTrainer,
    Unlabeled,
    collapse,
    dataset,
    embed,
    evaluate,
    main,
    nt_xent,
    view,
)


def test_pairs():
    x = Unlabeled(dataset()[0])[0]
    assert x.shape == (3, 8, 8)
    batch = x.repeat(6, 1, 1, 1)
    assert not torch.equal(view(batch), view(batch))
    m = SimCLR(dim=9)
    h = m.encode(view(batch, True))
    assert h.shape == (6, 64) and m.projector(h).shape == (6, 9)
    m(view(batch), view(batch)).backward()
    assert all(p.grad is not None for p in m.parameters())


def test_nt():
    x = torch.eye(2)
    assert nt_xent(x, x, 1).item() == pytest.approx(math.log(1 + 2 / math.e))
    assert nt_xent(x, x.flip(0), 1) > nt_xent(x, x, 1)
    with pytest.raises(ValueError):
        nt_xent(x, x, 0)


def test_moco():
    m = MoCo(dim=2, queue_size=3, momentum=0.5)
    p = next(m.encoder.parameters())
    old = p.detach().clone()
    with torch.no_grad():
        p.add_(2)
    m.update()
    torch.testing.assert_close(next(m.key.parameters()), old + 1)
    m.enqueue(torch.eye(2))
    m.enqueue(torch.eye(2))
    assert m.pointer == 1
    torch.testing.assert_close(m.queue, torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]))
    m(torch.rand(4, 3, 16, 16), torch.rand(4, 3, 16, 16)).backward()
    assert p.grad is not None and all(q.grad is None for q in m.key.parameters())


def test_eval(tmp_path):
    parts = dataset()
    m = SimCLR()
    z = embed(m, parts[0][0][0], True, str(tmp_path / "z.npy"))
    assert z.norm().item() == pytest.approx(1.0)
    assert collapse(torch.ones(4, 5))["effective_rank"] == 0
    assert collapse(torch.eye(4))["effective_rank"] == pytest.approx(3)
    with pytest.raises(ValueError):
        evaluate(m, (parts[0], parts[1], parts[0]))
    r = evaluate(m, parts)
    assert 0 <= r["linear"]["1.0"]["macro_f1"] <= 1 and 0 <= r["knn"]["accuracy"] <= 1


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_train(tmp_path, dev):
    tr = dataset()[0]
    kw = dict(path=str(tmp_path), batch=8, steps=2, amp=dev == "cuda")
    SSLTrainer(MoCo().to(dev)).fit(tr, until=1, **kw)
    m = MoCo().to(dev)
    SSLTrainer(m).fit(tr, resume=True, **kw)
    assert m.pointer == 16


def test_cli(tmp_path, monkeypatch, capsys):
    f = tmp_path / "cfg.json"
    f.write_text('{"method":"simclr","steps":2}')
    for a in ["train", "resume", "inspect", "embed", "probe", "evaluate", "benchmark"]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "contrastkit",
                a,
                "--config",
                str(f),
                "--path",
                str(tmp_path),
                "--output",
                str(tmp_path / "out.safetensors"),
            ]
            + (["--until", "1"] if a == "train" else []),
        )
        main()
        assert json.loads(capsys.readouterr().out)
