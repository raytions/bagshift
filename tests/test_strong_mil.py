import torch

from bagshift.strong_mil import StrongMILLoss, build_strong_mil


def make_batch():
    bag = torch.randn(3, 10, 16)
    mask = torch.tensor([
        [1] * 10,
        [1] * 7 + [0] * 3,
        [1] * 4 + [0] * 6,
    ], dtype=torch.bool)
    labels = torch.tensor([0, 1, 2])
    return bag, mask, labels


def test_clam_sb_forward_auxiliary_backward():
    bag, mask, labels = make_batch()
    model = build_strong_mil("clam_sb", {
        "visual_dim": 16, "hidden_dim": 24, "embedding_dim": 8,
        "attention_dim": 12, "num_classes": 3, "dropout": 0.0, "k_sample": 2,
    })
    output = model.forward_bag(bag, mask, labels)
    loss = StrongMILLoss("clam_sb", {"bag_weight": 0.7}, torch.ones(3))(output, labels)
    assert output["logits"].shape == (3, 3)
    assert torch.allclose(output["attention"].sum(1), torch.ones(3))
    loss["total"].backward()


def test_dsmil_forward_auxiliary_backward():
    bag, mask, labels = make_batch()
    model = build_strong_mil("dsmil", {
        "visual_dim": 16, "hidden_dim": 24, "embedding_dim": 8,
        "query_dim": 6, "num_classes": 3, "dropout": 0.0,
    })
    output = model.forward_bag(bag, mask, labels)
    loss = StrongMILLoss("dsmil", {"bag_weight": 0.5}, torch.ones(3))(output, labels)
    assert output["logits"].shape == (3, 3)
    assert output["max_instance_logits"].shape == (3, 3)
    assert torch.allclose(output["attention"].sum(1), torch.ones(3))
    loss["total"].backward()


def test_transmil_forward_backward_with_variable_bags():
    bag, mask, labels = make_batch()
    model = build_strong_mil("transmil", {
        "visual_dim": 16, "hidden_dim": 32, "embedding_dim": 8,
        "num_classes": 3, "heads": 4, "num_landmarks": 8, "dropout": 0.0,
    })
    output = model.forward_bag(bag, mask, labels)
    loss = StrongMILLoss("transmil", {"bag_weight": 1.0}, torch.ones(3))(output, labels)
    assert output["logits"].shape == (3, 3)
    assert torch.allclose(output["attention"].sum(1), torch.ones(3))
    assert torch.isfinite(loss["total"])
    loss["total"].backward()


def test_transmil_ppeg_off_forward_backward():
    bag, mask, labels = make_batch()
    model = build_strong_mil("transmil", {
        "visual_dim": 16, "hidden_dim": 32, "embedding_dim": 8,
        "num_classes": 3, "heads": 4, "num_landmarks": 8, "dropout": 0.0,
        "use_ppeg": False,
    })
    output = model.forward_bag(bag, mask, labels)
    loss = StrongMILLoss("transmil", {"bag_weight": 1.0}, torch.ones(3))(output, labels)
    assert model.position is None
    assert output["logits"].shape == (3, 3)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
