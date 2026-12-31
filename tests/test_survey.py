"""The scheme rao_wu_philox: exact identities, the exact law, and kernels equal to the reference.

Run with: .venv/bin/python -m pytest tests/test_survey.py. The tests of the
Apple GPU ("mps") and of an NVIDIA GPU ("cuda") skip when the device is absent.
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from gpu_bootstrap import survey as gb


def _wls_pinv(X, y, w):
    sw = np.sqrt(np.maximum(w, 0.0))
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def _ht_variance(sample):
    out = 0.0
    for h, (lo, hi) in enumerate(zip(sample.offset[:-1], sample.offset[1:], strict=True)):
        yh = sample.y[lo:hi]
        n_h, N_h = yh.size, int(sample.N_h[h])
        out += N_h**2 * (1.0 - n_h / N_h) * float(np.var(yh, ddof=1)) / n_h
    return out

KEY = gb.stream_key(0)


def make_sample(n_h, N_h, seed=0):
    """A synthetic stratified sample with positive, skewed y."""

    rng = np.random.default_rng(seed)
    offset = np.concatenate([[0], np.cumsum(n_h)]).astype(np.int64)
    y = rng.gamma(3.0, 50.0, size=offset[-1]) + 600.0
    return gb.StratifiedSample(y, offset, np.asarray(N_h, dtype=np.int64))


def all_counts(sample, B, start=0):
    """m_bi of every unit, strata side by side, from the scheme's draws."""

    parts = [
        gb.counts_from_indices(gb.draw_indices(n_h, B, h, KEY, start), n_h)
        for h, n_h in enumerate(sample.n_h)
    ]
    return np.hstack(parts)


def test_philox_equals_the_random123_known_answers():
    vectors = [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ]
    for counter, key, expected in vectors:
        words = gb.philox4x32([np.array([c]) for c in counter], key)
        assert tuple(int(w[0]) for w in words) == expected


def test_lemire_rejection_is_exactly_uniform_where_modulo_and_multiply_shift_are_not():
    def lemire8(x, n):  # the 8-bit analogue of draw_indices' rule; None means rejected
        m = x * n
        return None if (m & 0xFF) < (256 - n) % n else m >> 8

    n = 6
    accepted = [i for i in (lemire8(x, n) for x in range(256)) if i is not None]
    assert np.bincount(accepted, minlength=n).tolist() == [256 // n] * n
    assert np.bincount([x % n for x in range(256)]).tolist() == [43, 43, 43, 43, 42, 42]
    assert np.bincount([(x * n) >> 8 for x in range(256)]).tolist() == [43, 43, 42, 43, 43, 42]


def test_draws_lie_in_range_and_the_factors_sum_to_n_h():
    sample = make_sample([7, 40, 2, 513], [50, 400, 9, 2_000])
    B = 50
    for h, n_h in enumerate(sample.n_h):
        indices = gb.draw_indices(n_h, B, h, KEY)
        assert indices.shape == (B, n_h - 1) and indices.dtype == np.uint32
        assert indices.max() < n_h
        assert (gb.counts_from_indices(indices, n_h).sum(axis=1) == n_h - 1).all()
    g = gb.weights_from_counts(all_counts(sample, B), sample) / sample.weights
    sums = np.add.reduceat(g, sample.offset[:-1], axis=1)
    np.testing.assert_allclose(sums, np.broadcast_to(sample.n_h, sums.shape), rtol=1e-12)


def test_a_rejected_draw_retries_at_the_next_r():
    n_h, h = 300_001, 0  # 2^32 mod n_h = 152,980: about 11 rejected words in 300,000
    indices = gb.draw_indices(n_h, 1, h, KEY)[0]
    threshold = (2**32 - n_h) % n_h
    words = np.stack(gb.philox4x32((np.arange(75_000), 0, h, 0), KEY), axis=-1).ravel()
    product = words[: n_h - 1].astype(np.uint64) * np.uint64(n_h)
    rejected = np.flatnonzero((product & gb.MASK) < threshold)
    assert rejected.size > 0
    accepted = np.setdiff1d(np.arange(n_h - 1), rejected)
    assert np.array_equal(indices[accepted], (product[accepted] >> np.uint64(32)).astype(np.uint32))
    for j in rejected:  # the rule, one Python integer at a time
        r, m = 0, 0
        while (m & 0xFFFFFFFF) < threshold:
            r += 1
            m = int(gb.philox4x32((j // 4, 0, h, r), KEY)[j % 4]) * n_h
        assert indices[j] == m >> 32


def test_index_form_equals_weight_form():
    sample = make_sample([7, 40, 2, 1, 120], [50, 400, 9, 30, 600])
    B = 200
    index_form = gb.deviations_reference(sample, B, KEY)
    W = gb.weights_from_counts(all_counts(sample, B), sample)
    weight_form = W @ sample.y - sample.estimate
    assert np.max(np.abs(index_form - weight_form)) <= 1e-12 * np.max(np.abs(weight_form))
    totals = gb.replicate_totals(W, sample)
    assert np.max(np.abs(totals - W @ sample.y)) <= 1e-12 * np.max(np.abs(W @ sample.y))


def test_draws_do_not_depend_on_the_batch():
    sample = make_sample([7, 40, 2, 120], [50, 400, 9, 600])
    for h, n_h in enumerate(sample.n_h):
        split = [gb.draw_indices(n_h, 10, h, KEY, start) for start in (0, 10)]
        assert np.array_equal(np.vstack(split), gb.draw_indices(n_h, 20, h, KEY))
    both = np.concatenate([gb.deviations_reference(sample, 10, KEY, s) for s in (0, 10)])
    assert np.array_equal(both, gb.deviations_reference(sample, 20, KEY))


def test_a_census_has_no_bootstrap_variation():
    sample = make_sample([7, 40, 2], [7, 40, 2])
    assert (gb.deviations_reference(sample, 100, KEY) == 0.0).all()
    assert sample.exact_variance == 0.0


def test_the_exact_law_by_enumeration():
    """n = 4 in one stratum: all 4^3 equally likely draw sequences, in exact fractions."""

    n, N = 4, 10
    one_minus_f = 1 - Fraction(n, N)
    y = [3, 7, 8, 15]
    a_general = [Fraction(2), Fraction(-5), Fraction(1, 3), Fraction(11)]
    a_total = [Fraction(N, n) * v for v in y]

    def bootstrap_variance(a):  # Var* sum_i a_i g_i = (1 - f) Var* sum_i a_i n m_i / (n - 1)
        values = []
        for draws in itertools.product(range(n), repeat=n - 1):
            m = [draws.count(i) for i in range(n)]
            values.append(
                sum(a_i * Fraction(n * m_i, n - 1) for a_i, m_i in zip(a, m, strict=True))
            )
        mean = sum(values) / len(values)
        return one_minus_f * sum((v - mean) ** 2 for v in values) / len(values)

    def quadratic_form(a):  # (1 - f) n / (n - 1) sum_i (a_i - abar)^2
        abar = sum(a) / n
        return one_minus_f * Fraction(n, n - 1) * sum((a_i - abar) ** 2 for a_i in a)

    ybar = Fraction(sum(y), n)
    s2 = sum((v - ybar) ** 2 for v in y) / (n - 1)
    assert bootstrap_variance(a_total) == N**2 * one_minus_f * s2 / n
    assert bootstrap_variance(a_general) == quadratic_form(a_general)
    sample = gb.StratifiedSample(np.array(y, dtype=float), np.array([0, n]), np.array([N]))
    assert sample.exact_variance == pytest.approx(float(bootstrap_variance(a_total)), rel=1e-12)


def test_the_bootstrap_variance_matches_its_exact_value_in_monte_carlo():
    stratified = make_sample([12, 25, 18, 30], [120, 300, 150, 500], seed=7)
    exact = _ht_variance(stratified)
    assert stratified.exact_variance == pytest.approx(exact, rel=1e-12)
    assert stratified.estimate == pytest.approx(float(np.sum(stratified.weights * stratified.y)))
    B = 20_000
    ratio = gb.deviations_reference(stratified, B, KEY).var(ddof=1) / exact
    assert abs(ratio - 1) < 4 * np.sqrt(2 / (B - 1))


def test_the_bootstrap_variance_equals_the_stratified_variance_in_closed_form():
    """Var* t* exactly, from the module's weights and scales, against closed-form HT variance."""

    stratified = make_sample([12, 25, 18, 30], [120, 300, 150, 500], seed=7)
    exact = _ht_variance(stratified)
    n_h, n = stratified.n_h, stratified.y.size
    zero = gb.weights_from_counts(np.zeros((1, n)), stratified) @ stratified.y
    J = gb.weights_from_counts(np.eye(n), stratified) @ stratified.y - zero
    strata = np.split(J, stratified.offset[1:-1])
    weight_form = sum((k - 1) * np.var(a) for a, k in zip(strata, n_h, strict=True))
    assert weight_form == pytest.approx(exact, rel=1e-12)
    square = np.bincount(stratified.stratum, weights=stratified.centred**2) / n_h
    index_form = np.sum(stratified.scale**2 * (n_h - 1) * square)
    assert index_form == pytest.approx(exact, rel=1e-12)


def refit_case(B=40, duplicate=True, seed=1):
    """A population with an intercept and p = 10 columns, a sample of 300, and Rao-Wu W."""

    rng = np.random.default_rng(seed)
    N, n = 3_000, 300
    X_U = np.column_stack([np.ones(N), rng.normal(size=(N, 8)) * [1, 2, 3, 1, 1, 5, 1, 1] + 4])
    X_U = np.column_stack([X_U, X_U[:, 3] if duplicate else rng.normal(size=N)])
    y_U = X_U @ rng.normal(size=10) + rng.normal(size=N)
    s = np.sort(rng.choice(N, n, replace=False))
    sample = gb.StratifiedSample(y_U[s], np.array([0, n]), np.array([N]))
    W = gb.weights_from_counts(all_counts(sample, B), sample)
    return X_U, y_U, s, W


def test_batched_wls_equals_the_learner_fitted_per_replicate():
    X_U, y_U, s, W = refit_case()
    beta = gb.batched_wls(W, X_U[s], y_U[s])
    for b in range(W.shape[0]):
        expected = _wls_pinv(X_U[s], y_U[s], W[b])
        assert np.max(np.abs(beta[b] - expected)) <= 1e-10 * np.max(np.abs(expected))
    assert np.allclose(beta[:, 3], beta[:, 9])  # pinv splits a duplicated column evenly


def test_model_assisted_replicates_equal_the_difference_estimator_per_replicate():
    X_U, y_U, s, W = refit_case()
    totals = gb.model_assisted_replicates(W, X_U[s], y_U[s], X_U.sum(axis=0))
    for b in range(W.shape[0]):
        d = np.zeros(y_U.size)
        d[s] = W[b]
        h = X_U @ _wls_pinv(X_U[s], y_U[s], W[b])
        diff_total = float(np.sum(h) + np.sum(d * (y_U - h)))
        assert totals[b] == pytest.approx(diff_total, rel=1e-10)


def test_the_one_product_refit_equals_the_batched_refit():
    """One product W M and batched LU solves give the totals of the pinv refit to 1e-10."""

    X_U, y_U, s, W = refit_case(duplicate=False)
    t_x = X_U.sum(axis=0)
    totals = gb.model_assisted_replicates(W, X_U[s], y_U[s], t_x)
    one_product = gb.model_assisted_replicates_one_product(W, X_U[s], y_U[s], t_x)
    assert np.max(np.abs(one_product - totals)) <= 1e-10 * np.max(np.abs(totals))
    full = gb.model_assisted_replicates_full_products(W, X_U[s], y_U[s], t_x)
    assert np.max(np.abs(full - totals)) <= 1e-10 * np.max(np.abs(totals))


# The GPUs. Inside this machine's sandbox, "mps" is hidden: run outside it to cover them.


def device_available(device):
    try:
        import torch
    except ImportError:
        return False
    if device == "mps":
        return torch.backends.mps.is_available()
    try:
        import cupy
    except ImportError:
        return False
    return cupy.cuda.runtime.getDeviceCount() > 0


def cuda_variant(variant):
    def fused(sample, B, key, start=0, group_size=256, record=0):
        return gb.fused_deviations_cuda(sample, B, key, start, group_size, record, variant)

    return fused


FUSED = {"mps": gb.fused_deviations_mps} | {
    f"cuda {variant}": cuda_variant(variant) for variant in gb.CUDA_VARIANTS
}
DEVICES = [
    pytest.param(name, marks=pytest.mark.skipif(not device_available(name[:4]), reason=name))
    for name in FUSED
]
CUDA = pytest.mark.skipif(not device_available("cuda"), reason="cuda")


@pytest.mark.parametrize("device", DEVICES)
def test_the_kernel_draws_equal_the_reference_bit_for_bit(device):
    sample = make_sample([7, 40, 2, 1, 513], [50, 400, 9, 30, 5_000])
    B = 64
    result = FUSED[device](sample, B, KEY, record=B)
    expected = np.hstack([gb.draw_indices(n_h, B, h, KEY) for h, n_h in enumerate(sample.n_h)])
    assert np.array_equal(result.indices, expected)
    reference = gb.deviations_reference(sample, B, KEY)
    with pytest.warns(UserWarning, match="one unit"):  # the stratum of one unit is flagged
        se = np.sqrt(sample.exact_variance)
    assert np.max(np.abs(result.deviations - reference)) < 1e-5 * se
    # One large stratum, where Lemire's rejection retries about 11 of 300,000 draws a replicate,
    # at the smallest and the largest group size.
    large = make_sample([300_001], [3_000_000])
    expected = gb.draw_indices(300_001, 2, 0, KEY, start=5)
    reference = gb.deviations_reference(large, 2, KEY, start=5)
    for group_size in (32, 1_024):
        result = FUSED[device](large, 2, KEY, start=5, group_size=group_size, record=2)
        assert np.array_equal(result.indices, expected)
        assert np.max(np.abs(result.deviations - reference)) < 1e-5 * np.sqrt(large.exact_variance)


@pytest.mark.parametrize("device", DEVICES)
def test_the_kernel_replicates_do_not_depend_on_the_start(device):
    sample = make_sample([7, 40, 2, 513], [50, 400, 9, 5_000])
    whole = FUSED[device](sample, 20, KEY).deviations
    assert np.array_equal(whole[10:], FUSED[device](sample, 10, KEY, start=10).deviations)


@CUDA
@pytest.mark.parametrize("variant", gb.CUDA_VARIANTS)
def test_the_resident_call_and_its_graph_equal_the_standard_launch(variant):
    sample = make_sample([7, 40, 2, 513], [50, 400, 9, 5_000])
    standard = gb.fused_deviations_cuda(sample, 100, KEY, start=3, variant=variant).deviations
    launch = gb.ResidentLaunch(sample, 100, KEY, start=3, variant=variant)
    assert np.array_equal(launch().astype(np.float64), standard)
    assert np.array_equal(launch.capture().replay().astype(np.float64), standard)


@pytest.mark.parametrize("variant", gb.CPU_VARIANTS)
def test_the_c_kernel_equals_the_reference_in_float64(variant):
    """The strong CPU baseline: the same draws bit for bit, and float64 sums to 1e-12 SE.

    The stratum of 513 units fills whole steps of 16 Philox blocks in the vector form
    ("simd"); the others leave a tail. The stratum of 300,001 units has steps with a rejected
    draw.
    """

    with pytest.warns(UserWarning, match="one unit"):
        sample = make_sample([7, 40, 2, 1, 513, 3_001], [50, 400, 9, 30, 5_000, 9_000])
        se = np.sqrt(sample.exact_variance)
    B = 64
    result = gb.fused_deviations_cpu(sample, B, KEY, start=3, record=B, variant=variant)
    expected = np.hstack(
        [gb.draw_indices(n_h, B, h, KEY, start=3) for h, n_h in enumerate(sample.n_h)]
    )
    assert np.array_equal(result.indices, expected)
    reference = gb.deviations_reference(sample, B, KEY, start=3)
    assert np.max(np.abs(result.deviations - reference)) < 1e-12 * se
    large = make_sample([300_001], [3_000_000])
    result = gb.fused_deviations_cpu(large, 2, KEY, start=5, threads=2, record=2, variant=variant)
    assert np.array_equal(result.indices, gb.draw_indices(300_001, 2, 0, KEY, start=5))
    reference = gb.deviations_reference(large, 2, KEY, start=5)
    assert np.max(np.abs(result.deviations - reference)) < 1e-12 * np.sqrt(large.exact_variance)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("solve", ["pinv", "solve"])
def test_the_device_refit_equals_numpy_in_float64(device, solve, one_torch_thread):
    """Both solve paths on a full-rank X; the pinv path also where a column is duplicated."""

    import torch

    for duplicate in (False, True) if solve == "pinv" else (False,):
        X_U, y_U, s, W = refit_case(duplicate=duplicate)
        Wd = torch.as_tensor(W, dtype=torch.float64, device=device)
        beta = gb.batched_wls(W, X_U[s], y_U[s])
        beta_device = gb.batched_wls_device(Wd, X_U[s], y_U[s], solve).cpu().numpy()
        assert np.max(np.abs(beta_device - beta)) <= 1e-10 * np.max(np.abs(beta))
        beta_numpy = gb.batched_wls(W, X_U[s], y_U[s], solve)  # NumPy's own solve path
        assert np.max(np.abs(beta_numpy - beta)) <= 1e-10 * np.max(np.abs(beta))
        t_x = X_U.sum(axis=0)
        totals = gb.model_assisted_replicates(W, X_U[s], y_U[s], t_x)
        on_device = gb.model_assisted_replicates_device(Wd, X_U[s], y_U[s], t_x, solve)
        assert np.max(np.abs(on_device - totals)) <= 1e-10 * np.max(np.abs(totals))


@pytest.mark.parametrize(
    "library",
    [
        "numpy",
        pytest.param("mps", marks=pytest.mark.skipif(not device_available("mps"), reason="mps")),
    ],
)
def test_float32_refits_match_float64_after_centring(library):
    X_U, y_U, s, W = refit_case(B=100, duplicate=False)
    t_x = X_U.sum(axis=0)
    if library == "numpy":
        W32 = W.astype(np.float32)
    else:
        import torch

        W32 = torch.tensor(W, dtype=torch.float32, device="mps")
    beta64 = gb.batched_wls(W, X_U[s], y_U[s])
    beta32 = gb.batched_wls(W32, X_U[s], y_U[s])
    assert np.max(np.abs(beta32 - beta64)) < 1e-4 * np.max(np.abs(beta64))
    totals64 = gb.model_assisted_replicates(W, X_U[s], y_U[s], t_x)
    totals32 = gb.model_assisted_replicates(W32, X_U[s], y_U[s], t_x)
    assert np.max(np.abs(totals32 - totals64)) < 1e-3 * totals64.std(ddof=1)
