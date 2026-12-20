import torch

from bagshift.instance_masking import InstanceMasking, mhim_mask, mi_dropout_hidden
from bagshift.panda.model import PandaMIL


def test_mhim_masks_only_top_attention_instances():
    attention = torch.tensor([[0.05, 0.4, 0.3, 0.1, 0.15, 0.0]])
    mask = torch.tensor([[True, True, True, True, True, False]])
    new = mhim_mask(attention, mask, high_fraction=0.4, high_mask_fraction=1.0)
    # top 40% of 5 valid -> 2 instances (indices 1, 2), all masked
    assert new.tolist() == [[True, False, False, True, True, False]]
    half = mhim_mask(attention, mask, 0.4, 0.5, torch.Generator().manual_seed(0))
    assert int((mask & ~half).sum()) == 1 and not (half & ~mask).any()
    assert set((mask & ~half).nonzero()[:, 1].tolist()) <= {1, 2}


def test_mi_dropout_zeros_top_instance_and_neighbours_and_rescales():
    hidden = torch.tensor([[[5.0, 5.0], [4.9, 5.2], [0.0, 1.0], [0.1, 0.9], [-1.0, 0.0], [9.0, 9.0]]])
    mask = torch.tensor([[True, True, True, True, True, False]])  # last row is padding (would rank first)
    out = mi_dropout_hidden(hidden, mask, topk=1, kernel=1)
    assert out[0, :2].abs().sum() == 0                       # top instance + its nearest neighbour
    assert torch.allclose(out[0, 2:5], hidden[0, 2:5] * 5 / 3)  # rescaled by N / (N - dropped)
    assert torch.equal(out[0, 5], hidden[0, 5])               # padding untouched


def test_masking_never_empties_a_bag():
    attention = torch.softmax(torch.randn(2, 4), dim=1)
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    assert mhim_mask(attention, mask, 1.0, 1.0).any(dim=1).all()
    hidden = torch.randn(2, 4, 8)
    assert torch.equal(mi_dropout_hidden(hidden, mask, 10, 10), hidden)  # would drop all: left unchanged


def test_instance_masking_runs_on_model():
    torch.manual_seed(0)
    model = PandaMIL(visual_dim=8, hidden_dim=8, embedding_dim=4, attention_dim=4, dropout=0.0)
    batch = {"view_full": torch.randn(2, 20, 8), "mask_full": torch.ones(2, 20, dtype=torch.bool)}
    teacher_embedding, _, teacher_attention = model.encode(batch["view_full"], batch["mask_full"])
    mhim = InstanceMasking({"name": "mhim", "high_fraction": 0.1, "high_mask_fraction": 0.5,
                            "consistency_weight": 0.5})
    new = mhim.mask(model, batch, teacher_attention)
    assert (new.sum(1) == 19).all()
    losses = mhim.add_consistency({"total": torch.tensor(1.0)}, model.encode(batch["view_full"], new)[0],
                                  teacher_embedding.detach())
    assert "mhim_consistency" in losses

    drop = InstanceMasking({"name": "mi_dropout", "topk": 3, "kernel": 4})
    drop.attach(model)
    assert torch.equal(drop.mask(model, batch, teacher_attention), batch["mask_full"])
    model.eval()
    eval_logits = model.encode(batch["view_full"], batch["mask_full"])[1]
    assert torch.allclose(eval_logits, model.encode(batch["view_full"], batch["mask_full"])[1])
    model.train()
    hidden = []
    handle = model.pool.register_forward_hook(lambda m, i, o: hidden.append(i[0]))
    model.encode(batch["view_full"], batch["mask_full"])
    handle.remove()
    zero_rows = (hidden[0].abs().sum(-1) == 0).sum(1)
    assert ((zero_rows >= 3) & (zero_rows <= 15)).all()
    assert not torch.allclose(model.encode(batch["view_full"], batch["mask_full"])[1], eval_logits)
