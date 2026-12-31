"""The iid bootstrap of ``iid``: the draws, the kernels against the reference, the intervals
against SciPy, and the ports' standard errors against the kernels' within Monte Carlo error.

Run with: .venv/bin/python -m pytest tests/test_iid.py. The CUDA tests skip without
an NVIDIA GPU; the H100 runs them through ``run_on_modal.py --mode v4-check``.
"""

import hashlib
import numpy as np
import pytest
from scipy import stats

from gpu_bootstrap import iid, ports
from gpu_bootstrap import survey as gb

KEY = iid.key(0)
KIDNEY = iid.centre(iid.kidney())  # (157, 2), float32


def agree(a, b, k=4.0):
    """Whether two bootstrap standard errors agree within k Monte Carlo standard errors."""

    gap = abs(np.std(a, ddof=1) - np.std(b, ddof=1))
    return gap <= k * np.hypot(iid.monte_carlo_se(a), iid.monte_carlo_se(b))


def test_the_kidney_data_are_casis():
    path = iid.DATA / "kidney.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "85ab42ff67af1ab314cfa767127bdaa9faf73b6ceac0458f24e813994f7a5e2d"
    data = iid.kidney()
    assert data.shape == (157, 2)
    assert round(np.corrcoef(data.T)[0, 1], 3) == -0.572  # CASI p. 157


def test_the_correlation_from_five_sums_equals_numpys():
    rng = iid.stream(0)
    pairs = iid.bivariate_normal(500, 0.6, rng) + [3.0, -2.0]
    S = iid.five_sums(pairs[:, 0], pairs[:, 1], np.stack)  # uncentred: the formula centres
    assert abs(iid.correlation(S, 500) - np.corrcoef(pairs.T)[0, 1]) < 1e-12
    F = iid.centre(pairs)
    assert abs(F.astype(np.float64).mean(axis=0)).max() < 1e-6


def test_the_draws_are_the_survey_rule_with_n_draws():
    n, B = 157, 40
    indices = iid.draw_indices(n, B, KEY, dataset=3, start=7)
    assert indices.shape == (B, n) and indices.max() < n
    q = np.arange((n + 3) // 4, dtype=np.uint64)
    b = np.arange(7, 7 + B, dtype=np.uint64)[:, None]
    words = np.stack(gb.philox4x32((q, b, 3, 0), KEY), axis=-1).reshape(B, -1)[:, :n]
    product = words.astype(np.uint64) * np.uint64(n)
    accepted = (product & gb.MASK) >= (2**32 - n) % n
    expected = (product >> np.uint64(32)).astype(np.uint32)
    assert np.array_equal(indices[accepted], expected[accepted])
    split = [iid.draw_indices(n, 20, KEY, 3, s) for s in (7, 27)]
    assert np.array_equal(np.vstack(split), indices)


@pytest.mark.parametrize("variant", iid.CPU_VARIANTS)
def test_the_c_kernel_equals_the_reference(variant):
    """Draws bit for bit and float64 sums to 1e-12, for pairs and one column, several datasets.

    n = 157 leaves a tail after the vector steps of 64 draws, n = 192 does not, n = 158, 159
    and 3 end on a Philox block of 2, 3 and 3 draws, and n = 300,001 has steps with a
    rejected draw.
    """

    rng = iid.stream(1)
    for n, R, B in ((157, 3, 24), (192, 2, 8), (158, 2, 8), (159, 2, 8), (3, 2, 8),
                    (300_001, 1, 2)):  # fmt: skip
        F = iid.centre(iid.bivariate_normal(n, -0.5, rng, R))
        for data in (F, F[..., :1]):
            result = iid.moments_cpu(data, B, KEY, start=5, record=B, threads=2, variant=variant)
            for r in range(R):
                assert np.array_equal(result.indices[r], iid.draw_indices(n, B, KEY, r, 5))
            reference = iid.moments_reference(data, B, KEY, start=5)
            scale = np.abs(reference).max()
            assert np.abs(result.sums - reference).max() <= 1e-12 * scale


def test_the_mean_has_the_ideal_bootstrap_standard_error():
    """CASI (10.70): the ideal bootstrap variance of a mean is sum (x_i - xbar)^2 / n^2."""

    x = KIDNEY[:, :1]
    B = 20_000
    means = iid.moments_cpu(x, B, KEY).sums[0, :, 0] / 157
    d = x.astype(np.float64) - x.astype(np.float64).mean()
    exact = np.sqrt(np.sum(d**2) / 157**2)
    assert abs(means.std(ddof=1) - exact) <= 4 * iid.monte_carlo_se(means)


def test_the_jackknife_from_sums_equals_leaving_each_unit_out():
    F = KIDNEY.astype(np.float64)
    direct = [np.corrcoef(np.delete(F, i, axis=0).T)[0, 1] for i in range(157)]
    assert np.abs(iid.jackknife(KIDNEY[None])[0] - direct).max() < 1e-12


def scipy_statistic(F):
    x, y = F[:, 0].astype(np.float64), F[:, 1].astype(np.float64)

    def statistic(i, axis=-1):
        return iid.correlation(iid.five_sums(x[i], y[i], np.stack, axis), i.shape[axis])

    return statistic


def test_the_intervals_equal_scipys_on_the_same_replicates():
    """BCa against SciPy 1.18.1's ``_bca_interval`` and quantile; the percentile against its
    quantile; the standard interval by its formula."""

    import inspect
    from scipy._lib._array_api import array_namespace
    from scipy.stats._resampling import _bca_interval

    B = 2_000
    replicates = iid.correlation(iid.moments_cpu(KIDNEY, B, KEY).sums[0], 157)
    ordered = np.sort(replicates)
    theta = iid.correlation(iid.moments(KIDNEY[None]), 157)[0]
    kwargs = {"xp": array_namespace(replicates)} if "xp" in inspect.signature(_bca_interval).parameters else {}
    a1, a2, _ = _bca_interval([np.arange(157)], scipy_statistic(KIDNEY), -1, 0.025, replicates,
                              None, **kwargs)  # fmt: skip
    quantile_fn = getattr(stats, "quantile", np.quantile)
    expected = quantile_fn(replicates, np.stack([a1, a2]), axis=-1)
    found = iid.bca(theta, ordered, iid.jackknife(KIDNEY[None])[0])
    assert np.abs(np.array(found) - expected).max() < 1e-12
    expected = quantile_fn(replicates, np.array([0.025, 0.975]))
    assert np.abs(np.array(iid.percentile(ordered)) - expected).max() < 1e-15
    low, high = iid.standard(theta, ordered)
    assert abs(high - theta - 1.959963984540054 * replicates.std(ddof=1)) < 1e-15
    p = iid.stream(2).uniform(size=50)
    assert np.abs(iid.quantile(ordered, p) - quantile_fn(replicates, p)).max() < 1e-15


def test_the_study_pipeline_gives_each_datasets_intervals():
    rng = iid.stream(3)
    F = iid.centre(iid.resample(iid.kidney(), 6, rng))
    B, truth = 400, float(np.corrcoef(iid.kidney().T)[0, 1])
    sums = iid.moments_cpu(F, B, KEY).sums
    counts, limits, covered = iid.coverage(F, sums, truth)
    for r in range(6):
        ordered = np.sort(iid.correlation(sums[r], 157))
        theta = iid.correlation(iid.moments(F[r : r + 1]), 157)[0]
        jack = iid.jackknife(F[r : r + 1])[0]
        for name, (lo, hi) in (("percentile", iid.percentile(ordered)),
                               ("BCa", iid.bca(theta, ordered, jack))):  # fmt: skip
            assert limits[name][0][r] == lo and limits[name][1][r] == hi
    lo, hi = limits["BCa"]
    assert np.array_equal(covered["BCa"], (lo <= truth) & (truth <= hi))
    assert counts["BCa"] == int(covered["BCa"].sum())


def test_the_paired_difference_has_the_standard_error_of_a_mean_of_differences():
    a, b = iid.stream(9).uniform(size=(2, 1_000)) < [[0.95], [0.93]]
    found = iid.paired_difference(a, b)
    d = a.astype(np.float64) - b
    assert found["a_only"] - found["b_only"] == d.sum()
    assert abs(found["difference"] - d.mean()) < 1e-15
    assert abs(found["se"] - d.std() / np.sqrt(d.size)) < 1e-15


def test_the_poisson_weights_have_the_law_of_poisson_one():
    k = np.arange(12)
    exact = stats.poisson.cdf(k, 1.0) * 2.0**32
    assert np.abs(iid.POISSON.astype(np.float64) - exact).max() < 1.0
    w = iid.poisson_weights(1_000, 1_000, KEY, dataset=2, start=8)
    assert w.shape == (1_000, 1_000) and w.max() <= 12
    assert abs(w.mean() - 1) < 4e-3 and abs(w.var() - 1) < 8e-3  # 4 SE at 10^6 weights
    first = iid.poisson_weights(1_000, 4, KEY, dataset=2, start=12)
    assert np.array_equal(first, w[4:8])


def test_the_poisson_bootstrap_agrees_with_the_multinomial_to_first_order():
    B = 4_000
    S = iid.poisson_reference(KIDNEY, B, KEY)[0]
    poisson = iid.statistic(S[:, 1:], S[:, 0])
    multinomial = iid.correlation(iid.moments_cpu(KIDNEY, B, KEY).sums[0], 157)
    assert agree(poisson, multinomial)


def test_the_cpu_ports_agree_with_the_kernel(one_torch_thread):
    import torch

    B = 4_000
    kernel = iid.correlation(iid.moments_cpu(KIDNEY, B, KEY).sums[0], 157)
    x, y = KIDNEY[:, 0].astype(np.float64), KIDNEY[:, 1].astype(np.float64)
    assert agree(ports.numpy_index(x, y, B, iid.stream(4)), kernel)
    assert agree(ports.scipy_bootstrap(x, y, B, iid.stream(5), "percentile").bootstrap_distribution,
                 kernel)  # fmt: skip
    xt, yt = torch.as_tensor(KIDNEY[:, 0]), torch.as_tensor(KIDNEY[:, 1])
    torch.manual_seed(6)
    for port in (
        lambda: ports.torch_index(xt, yt, B),
        lambda: ports.torch_index(xt, yt, B, torch.int32),
        lambda: ports.torch_index(xt, yt, B, torch.int32, gather="select"),
        lambda: ports.torch_poisson(xt, yt, B),
        lambda: ports.torch_counts(xt, yt, B),
    ):
        assert agree(port().numpy(), kernel)
    means = ports.torch_counts(xt, None, B).numpy()
    d = KIDNEY[:, 0].astype(np.float64) - KIDNEY[:, 0].astype(np.float64).mean()
    exact = np.sqrt(np.sum(d**2) / 157**2)
    assert abs(means.std(ddof=1) - exact) <= 4 * iid.monte_carlo_se(means)


# NVIDIA GPU only.


def cuda_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 (no CuPy, or no driver)
        return False


CUDA = pytest.mark.skipif(not cuda_available(), reason="cuda")


@CUDA
@pytest.mark.parametrize("variant", ["plain", "unrolled"])
@pytest.mark.parametrize("shared", [False, True])
def test_the_cuda_kernel_equals_the_reference(variant, shared):
    rng = iid.stream(7)
    for n, R, B in ((157, 3, 20), (158, 2, 8), (159, 2, 8), (3, 2, 8), (300_001, 1, 2)):
        F = iid.centre(iid.bivariate_normal(n, -0.5, rng, R))  # n mod 4 = 1, 2, 3, 3 (n < 4), 1
        for data in (F, F[..., :1]):
            if shared and 4 * data.shape[-1] * n > 200_000:
                continue
            result = iid.moments_cuda(data, B, KEY, start=3, record=B, variant=variant,
                                      shared=shared)  # fmt: skip
            for r in range(R):
                assert np.array_equal(result.indices[r], iid.draw_indices(n, B, KEY, r, 3))
            reference = iid.moments_reference(data, B, KEY, start=3)
            assert np.abs(result.sums - reference).max() <= 1e-5 * np.abs(reference).max()
            timed = iid.moments_cuda(data, B, KEY, start=3, variant=variant, shared=shared)
            assert np.array_equal(timed.sums, result.sums)  # the kernel without the record


@CUDA
def test_the_poisson_kernel_equals_the_reference():
    F = iid.centre(iid.bivariate_normal(1_000, -0.5, iid.stream(8), 2))
    for data in (F, F[..., :1]):
        found = iid.poisson_cuda(data, 36, KEY, start=4)
        reference = iid.poisson_reference(data, 36, KEY, start=4)
        assert np.array_equal(found[..., 0], reference[..., 0])  # the total weights, exactly
        assert np.abs(found - reference).max() <= 1e-5 * np.abs(reference).max()


@CUDA
def test_the_resident_call_and_its_graph_equal_the_standard_launch():
    standard = iid.moments_cuda(KIDNEY, 2_000, KEY).sums
    launch = iid.Resident(KIDNEY, 2_000, KEY)
    assert np.array_equal(launch(), standard)
    assert np.array_equal(launch.capture().replay(), standard)
