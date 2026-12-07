import pytest
import torch

from src.merge import AdapterBank, dense_delta, materialize, merge_coeffs

MODS = {"layers.0.q_proj": (12, 10), "layers.0.down_proj": (8, 14)}  # name -> (out, in)
R = 4


def rand_adapter(g):
    return {m: (torch.randn(R, i, generator=g, dtype=torch.float64), torch.randn(o, R, generator=g, dtype=torch.float64))
            for m, (o, i) in MODS.items()}


def lora_delta(ad):
    return {m: b @ a for m, (a, b) in ad.items()}


def play(lam, rounds=4, seed=0):
    """Run the coefficient bookkeeping and, in parallel, the dense reference
    W_X' = lam * (W_X + d_X) + (1 - lam) * (W_Y + d_Y), starting from W_A = W_B = 0 (deltas from base)."""
    g = torch.Generator().manual_seed(seed)
    bank = AdapterBank()
    c_a, c_b = [], []
    dense_a = {m: torch.zeros(o, i, dtype=torch.float64) for m, (o, i) in MODS.items()}
    dense_b = {m: v.clone() for m, v in dense_a.items()}
    for t in range(rounds):
        da, db = rand_adapter(g), rand_adapter(g)
        ia, ib = bank.add(da, f"r{t}_A"), bank.add(db, f"r{t}_B")
        c_a, c_b = merge_coeffs(c_a, c_b, ia, ib, len(bank.adapters), lam)
        DA, DB = lora_delta(da), lora_delta(db)
        new_a = {m: lam * (dense_a[m] + DA[m]) + (1 - lam) * (dense_b[m] + DB[m]) for m in MODS}
        new_b = {m: lam * (dense_b[m] + DB[m]) + (1 - lam) * (dense_a[m] + DA[m]) for m in MODS}
        dense_a, dense_b = new_a, new_b
    return bank, c_a, c_b, dense_a, dense_b


@pytest.mark.parametrize("lam", [0.5, 0.6, 0.75, 0.9, 1.0])
def test_coeff_merge_matches_dense_merge(lam):
    bank, c_a, c_b, dense_a, dense_b = play(lam)
    for coeffs, ref in ((c_a, dense_a), (c_b, dense_b)):
        got = dense_delta(bank, coeffs)
        cat = materialize(bank, coeffs)
        for m in MODS:
            assert torch.allclose(got[m], ref[m], atol=1e-10)
            a, b = cat[m]
            assert torch.allclose(b @ a, ref[m], atol=1e-10)  # the served concatenated adapter is exact


def test_forward_pass_matches():
    bank, c_a, _, dense_a, _ = play(0.8, seed=1)
    w0 = torch.randn(12, 10, dtype=torch.float64)
    x = torch.randn(5, 10, dtype=torch.float64)
    a, b = materialize(bank, c_a)["layers.0.q_proj"]
    assert torch.allclose(x @ (w0 + dense_a["layers.0.q_proj"]).T, x @ w0.T + (x @ a.T) @ b.T, atol=1e-10)


def test_lam_one_keeps_only_own_adapters():
    bank, c_a, c_b, _, _ = play(1.0)
    assert c_a == [1.0, 0.0] * 4 and c_b == [0.0, 1.0] * 4
    assert materialize(bank, c_a)["layers.0.q_proj"][0].shape[0] == 4 * R  # opponent's adapters dropped


def test_lam_half_makes_agents_identical():
    _, c_a, c_b, _, _ = play(0.5)
    assert c_a == c_b


def test_rank_grows_linearly():
    bank, c_a, _, _, _ = play(0.75, rounds=4)
    assert materialize(bank, c_a)["layers.0.q_proj"][0].shape[0] == 2 * 4 * R  # 2 adapters per round
