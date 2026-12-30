import io
import os
import contextlib

import numpy as np
import pytest

from symwannier.wannierize import Wannierize


def _ready(material, tmp_path, copy_inputs, **kw):
    """A Wannierize at the start of the spread minimization."""
    copy_inputs(material, tmp_path)
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        with contextlib.redirect_stdout(io.StringIO()):
            wann = Wannierize(prefix=material, lsym=True, log_level="ERROR", **kw)
            if wann.disentangle:
                wann.dis_window()
                wann.dis_project()
                wann.dis_extract()
            wann.init_Umat_and_Mmn()
            wann._reset_minimizer()
    finally:
        os.chdir(cwd)
    return wann


def _random_tangent(shape, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return (a - np.conj(np.swapaxes(a, 1, 2))) / 2


def test_slope_along_the_descent_direction(tmp_path, copy_inputs):
    """The line search takes the slope of Omega along d as -<dw, d>.

    That holds only if calc_dw returns the gradient with its 1/N, which a finite
    difference checks.
    """
    wann = _ready("diamond", tmp_path, copy_inputs)
    omega0 = wann.calc_omega(wann.mmn)
    dw = wann.calc_dw()
    eps = 1e-4
    fd = (wann._omega_along(dw, eps)[0] - wann._omega_along(dw, -eps)[0]) / (2 * eps)
    assert fd == pytest.approx(-wann._ip(dw, dw), rel=1e-6)
    assert omega0 == pytest.approx(wann.calc_omega(wann.mmn))


@pytest.mark.parametrize("material", ["diamond", "GaAs"])
def test_tangent_symmetrizer_is_an_orthogonal_projection(tmp_path, copy_inputs, material):
    """Idempotent and self-adjoint, so a projected descent direction stays one."""
    wann = _ready(material, tmp_path, copy_inputs, lsite_sym=True)
    shape = wann.Umat.shape[:1] + (wann.num_wann, wann.num_wann)
    a, b = _random_tangent(shape, 0), _random_tangent(shape, 1)
    P = wann._symmetrize_tangent
    pa = P(a)
    norm = lambda x: np.sqrt(wann._ip(x, x))

    assert norm(P(pa) - pa) < 1e-12 * norm(pa)
    assert abs(wann._ip(pa, b) - wann._ip(a, P(b))) < 1e-12 * norm(a) * norm(b)
    assert norm(pa + np.conj(np.swapaxes(pa, 1, 2))) < 1e-12 * norm(pa)
    # a random direction is mostly not symmetric
    assert norm(pa) < 0.5 * norm(a)


@pytest.mark.parametrize("material", ["diamond", "GaAs"])
def test_gradient_at_a_symmetric_point_is_symmetric(tmp_path, copy_inputs, material):
    """The gradient at symmetric rotations is itself symmetric, which the
    projection must leave alone; a wrong transformation rule would not."""
    wann = _ready(material, tmp_path, copy_inputs, lsite_sym=True)
    wann.calc_omega(wann.mmn)
    dw = wann.calc_dw()
    p = wann._symmetrize_tangent(dw)
    assert np.sqrt(wann._ip(p - dw, p - dw)) < 1e-5 * np.sqrt(wann._ip(dw, dw))


@pytest.mark.parametrize("material, omega", [("diamond", 2.33178045), ("GaAs", 7.16057671)])
def test_both_minimizers_reach_the_same_minimum(tmp_path, copy_inputs, material, omega):
    """Steepest descent (5 and 18 iterations here), conjugate gradients (4 and 8)
    and L-BFGS (4 and 9) agree."""
    found = {}
    for minimizer in ("sd", "cg", "lbfgs"):
        work = tmp_path / minimizer
        work.mkdir()
        wann = _ready(material, work, copy_inputs, minimizer=minimizer)
        cwd = os.getcwd()
        try:
            os.chdir(work)
            with contextlib.redirect_stdout(io.StringIO()):
                wann.wannierization()
        finally:
            os.chdir(cwd)
        found[minimizer] = np.sum(wann.spreads)
    for minimizer, value in found.items():
        assert value == pytest.approx(omega, abs=2e-8), minimizer


def test_default_minimizer_and_a_wrong_one(tmp_path, copy_inputs):
    assert _ready("diamond", tmp_path, copy_inputs).minimizer == "cg"
    other = tmp_path / "wrong"
    other.mkdir()
    with pytest.raises(ValueError, match="minimizer must be 'sd', 'cg' or 'lbfgs'"):
        _ready("diamond", other, copy_inputs, minimizer="newton")


def test_only_site_symmetry_constrains_the_directions(tmp_path, copy_inputs):
    """-s builds the inputs from symmetry but leaves the Wannier functions free;
    the directions are restricted only for symmetry-adapted ones (-S)."""
    wann = _ready("GaAs", tmp_path, copy_inputs)
    assert not wann.lsite_sym
    d = _random_tangent(wann.Umat.shape[:1] + (wann.num_wann, wann.num_wann), 2)
    assert wann._symmetrize_tangent(d) is d


def test_gradient_matches_separate_r_and_t(tmp_path, copy_inputs):
    wann = _ready("GaAs", tmp_path, copy_inputs)
    wann.calc_omega(wann.mmn)
    diag = wann.mmn.diagonal(axis1=2, axis2=3)
    q = wann._imln_mnn(diag) + (wann.bvec @ wann.r.T)[None, :, :]
    r = wann.mmn * diag.conj()[:, :, None, :]
    t = wann.mmn * (q / diag)[:, :, None, :]
    ar = (r - r.conj().swapaxes(2, 3)) / 2
    st = (t + t.conj().swapaxes(2, 3)) / (2j)
    expected = 4 / wann.nk * np.einsum("b,kbmn->kmn", wann.wb, ar - st)
    np.testing.assert_allclose(wann.calc_dw(), expected, atol=1e-13, rtol=1e-12)


def test_reuse_direction_in_line_search(tmp_path, copy_inputs, monkeypatch):
    wann = _ready("diamond", tmp_path, copy_inputs)
    d = _random_tangent(wann.Umat.shape, 7)
    eig = np.linalg.eigh(1j * d)
    for a in (-0.2, 0., 0.5, 1.):
        _, u, _ = wann._omega_along(d, a, eig)
        np.testing.assert_allclose(u, wann.Umat @ wann.calc_expdw(a * d), atol=1e-13)

    calls = []
    eigh = np.linalg.eigh

    def counted(x):
        calls.append(x.shape)
        return eigh(x)

    monkeypatch.setattr(np.linalg, "eigh", counted)
    # A negative target forces backtracking, even after a parabolic trial.
    assert wann._parabolic_step(d, -1., -1.) is None
    assert calls == [d.shape]
    assert wann._armijo_step(-d, -1., -1.) is None
    assert calls == [d.shape, d.shape]


def test_accepted_trial_recovers_full_overlap(tmp_path, copy_inputs):
    wann = _ready("GaAs", tmp_path, copy_inputs)
    d = _random_tangent(wann.Umat.shape, 43)
    omega, u, m = wann._omega_along(d, 1.)
    # Negative curvature and an improved trial make the trial itself the step.
    value, umat, mmn, step = wann._parabolic_step(d, omega + 10., -1.)
    assert step == 1.
    assert value == pytest.approx(omega, abs=1e-12)
    np.testing.assert_allclose(umat, u, atol=1e-13)
    np.testing.assert_allclose(mmn, m, atol=1e-13)


@pytest.mark.parametrize("guided", [False, True])
def test_trial_at_log_cut_uses_full_overlap(tmp_path, copy_inputs, monkeypatch, guided):
    """Roundoff in just one of two opposite links can shift Im log by 2 pi."""
    wann = _ready("H", tmp_path, copy_inputs)
    wann.Umat[:] = 1
    b = wann.bvec[0]
    opposite = np.argmin(np.linalg.norm(wann.bvec + b, axis=1))
    wann.guide_centres = (b / (b @ b))[None] if guided else None
    phase = np.exp(-1j * (wann.bvec @ wann.guide_centres.T)) if guided else 1.
    # At step one the two phases are on opposite sides of the cut, relative
    # to the guide. Construct the starting overlaps by undoing that step.
    target = np.ones_like(wann.mmn1)
    target[:, 0] = -1 + 1e-14j
    target[:, opposite] = -1 - 1e-14j
    target *= np.asarray(phase).reshape(1, -1, 1, 1)
    d = np.zeros_like(wann.Umat)
    d[0] = 0.25j
    wann.mmn1 = wann.update_Mmn_by_Umat(target, np.exp(-d))
    wann.mmn = wann.mmn1.copy()
    omega = wann.calc_omega(wann.mmn)
    slope = -wann._ip(wann.calc_dw(), d)
    expected = wann._omega_along(d, 1.)[0]
    assert expected < omega

    # Model the diagonal contraction rounding to the other side. Do not
    # depend on the summation order of a particular BLAS implementation.
    evaluate = wann._omega_from_diagonal

    def rounded(diagonal):
        monkeypatch.setattr(wann, "_omega_from_diagonal", evaluate)
        diagonal = diagonal.copy()
        diagonal[:, opposite] = target[:, opposite, :, 0] * (1 - 2e-14j)
        return evaluate(diagonal)

    monkeypatch.setattr(wann, "_omega_from_diagonal", rounded)
    value, u, m, step = wann._parabolic_step(d, omega, slope)
    assert value == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(m, wann.update_Mmn_by_Umat(wann.mmn1, u), atol=1e-13, rtol=0)
    assert value == pytest.approx(wann.calc_omega(m), abs=1e-12)


def test_trial_rechecked_before_acceptance(tmp_path, copy_inputs, monkeypatch):
    """An optimistic estimate must not let a non-decreasing step through."""
    wann = _ready("diamond", tmp_path, copy_inputs)
    omega = wann.calc_omega(wann.mmn)
    dw = wann.calc_dw()
    wann._trial_step = 1000.
    assert wann._omega_along(dw, wann._trial_step)[0] > omega
    evaluate = wann._omega_from_diagonal

    def underestimate(diagonal):
        monkeypatch.setattr(wann, "_omega_from_diagonal", evaluate)
        evaluate(diagonal)
        return omega - 1.

    monkeypatch.setattr(wann, "_omega_from_diagonal", underestimate)
    value = wann.update_mmn(dw, omega)
    assert value < omega
    gradient = wann.calc_dw()
    full = wann.update_Mmn_by_Umat(wann.mmn1, wann.Umat)
    assert value == pytest.approx(wann.calc_omega(full), abs=1e-12)
    np.testing.assert_allclose(gradient, wann.calc_dw(), atol=1e-13, rtol=0)


def _check_step_cache(wann, omega):
    """Compare the state used by the next iteration with a fresh full evaluation."""
    centres, spreads = wann.r.copy(), wann.spreads.copy()
    gradient = wann.calc_dw()
    parts = wann.calc_omega_detail(wann.mmn)
    full = wann.update_Mmn_by_Umat(wann.mmn1, wann.Umat)
    np.testing.assert_allclose(wann.mmn, full, atol=1e-13, rtol=0)
    assert omega == pytest.approx(wann.calc_omega(full), abs=1e-12)
    np.testing.assert_allclose(centres, wann.r, atol=1e-13, rtol=0)
    np.testing.assert_allclose(spreads, wann.spreads, atol=1e-13, rtol=0)
    np.testing.assert_allclose(gradient, wann.calc_dw(), atol=1e-13, rtol=0)
    np.testing.assert_allclose(parts, wann.calc_omega_detail(full), atol=1e-12, rtol=0)


@pytest.mark.parametrize("method", ["cg", "sd", "lbfgs"])
def test_reuse_accepted_omega(tmp_path, copy_inputs, monkeypatch, method):
    wann = _ready("diamond", tmp_path, copy_inputs, minimizer=method)
    omega = wann.calc_omega(wann.mmn)
    evaluate = wann.calc_omega
    calls = []

    def counted(mmn):
        calls.append(mmn)
        return evaluate(mmn)

    monkeypatch.setattr(wann, "calc_omega", counted)
    # Exercise backtracking for SD and the second (Armijo) step for L-BFGS.
    if method == "sd":
        wann._trial_step = 1000.
    for _ in range(2):
        calls.clear()
        value = wann.update_mmn(wann.calc_dw(), omega)
        assert value < omega
        assert calls[-1] is wann.mmn
        assert sum(m is wann.mmn for m in calls) == 1
        _check_step_cache(wann, value)
        omega = value


def test_rejected_interpolation_restores_full_trial(tmp_path, copy_inputs, monkeypatch):
    """A full trial (MPI or near the cut) may win after a later evaluation."""
    wann = _ready("diamond", tmp_path, copy_inputs)
    omega = wann.calc_omega(wann.mmn)
    dw = wann.calc_dw()
    along = wann._omega_along
    trials = []

    def full_trial(u):
        m = wann.update_Mmn_by_Umat(wann.mmn1, u)
        trials.append(m)
        return wann.calc_omega(m), m

    def uphill(d, a, eig):
        # Leave the cache at a different point and force rejection.
        value, u, m = along(d, -1., eig)
        trials.append(m)
        return value, u, m

    monkeypatch.setattr(wann, "_parabolic_trial", full_trial)
    monkeypatch.setattr(wann, "_omega_along", uphill)
    value = wann.update_mmn(dw, omega)
    assert value < omega
    assert len(trials) == 2
    assert wann.mmn is trials[0]
    _check_step_cache(wann, value)


def test_failed_search_restores_initial_cache(tmp_path, copy_inputs, monkeypatch):
    wann = _ready("diamond", tmp_path, copy_inputs)
    omega = wann.calc_omega(wann.mmn)
    initial = wann.Umat.copy()

    def failed(d, omega, slope):
        wann._omega_along(d, 1.)
        return None

    monkeypatch.setattr(wann, "_parabolic_step", failed)
    assert wann.update_mmn(wann.calc_dw(), omega) == omega
    assert wann._stalled
    np.testing.assert_array_equal(wann.Umat, initial)
    _check_step_cache(wann, omega)
