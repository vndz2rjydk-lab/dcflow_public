import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import stationary_covariance_2d
from dcflow.model.quantum import (
    QuantumResetGenerator, annihilation, fock_state, coherent_state, cat_state,
    density, coherent_mixture, stationary_amplitude_q, stationary_number_q,
    amplitude_at_q, number_at_q, correlation_q, liouville_spectrum_q,
    damped_parity_q, stationary_parity_q, coherent_trace_distance_q,
    interference_factor_q,
)
from dcflow.solvers.lindblad import LindbladSolver
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PlanarPDMPSimulator, QuantumJumpSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import quantum as qa

N = 30
COH = QuantumResetGenerator(1.0, 3.0, 0.5, coherent_state(1.0, N))
FOCK = QuantumResetGenerator(1.0, 3.0, 0.5, fock_state(1, N))
CAT = QuantumResetGenerator(1.0, 0.0, 0.5, cat_state(1.5, N))
SMALL = QuantumResetGenerator(1.0, 3.0, 0.5, [1.0, 1.0, 1.0j, 0, 0, 0, 0, 0])


def dirac(z):
    return DiracMeasure(np.array([[z.real, z.imag]]), np.array([1.0]))


def test_solver_matches_matrix_exponential():
    """damp/stationary against the independently assembled Liouville operator."""
    s, L = LindbladSolver(SMALL), LindbladSolver(SMALL).liouvillian()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    for t in (0.0, 0.3, 2.0):
        assert np.allclose(s.evolve(X, t), (expm(L * t) @ X.ravel()).reshape(8, 8), atol=1e-10)
    assert np.abs(L @ s.stationary().ravel()).max() < 1e-12


def test_q2_state_stays_physical():
    for g in (COH, FOCK, CAT):
        s = LindbladSolver(g)
        for t in (0.0, 0.01, 1.0, 10.0, 60 / g.reset_rate):
            tr, low, herm = qa.state_defects(s.evolve(density(fock_state(4, N)), t))
            assert tr < 1e-10 and low > -1e-10 and herm < 1e-10


def test_q5_classical_limit():
    """Coherent reset: ρ_t = Σ w_i |z_i><z_i|, HS distance = MMD."""
    s, sg = LindbladSolver(COH), SemiGroupEvolution(COH.classical(1.0), n_nodes=512)
    z, zb = -0.3 + 0.4j, 0.8j
    for t in (0.5, 5.0, 20.0):
        mu, nu = sg.evolve(dirac(z), t), sg.evolve(dirac(zb), t)
        rho = s.evolve(density(coherent_state(z, N)), t)
        sig = s.evolve(density(coherent_state(zb, N)), t)
        assert qa.trace_distance(rho, coherent_mixture(mu, N)) < 1e-8
        assert abs(qa.hs_distance(rho, sig) - qa.coherent_mmd(mu, nu)) < 1e-7


def test_coherent_reset_covariance_has_vacuum_noise():
    rho, a = LindbladSolver(COH).stationary(), annihilation(N)
    X, Y = (a + a.T) / 2, (a - a.T) / 2j
    q = [X, Y]
    m = np.array([qa.expectation(rho, o).real for o in q])
    S = np.array([[qa.expectation(rho, (u @ v + v @ u) / 2).real for v in q] for u in q])
    expected = stationary_covariance_2d(COH.classical(1.0)) + np.eye(2) / 4
    assert np.allclose(S - np.outer(m, m), expected, atol=1e-10)
    assert np.allclose(m, [0.2 / 3, 0.4 / 3])


def test_moments_for_every_reset_state():
    a = annihilation(N)
    start = coherent_state(0.5 - 0.2j, N)
    for g in (COH, FOCK, CAT):
        s = LindbladSolver(g)
        for t in (0.4, 3.0):
            rho = s.evolve(density(start), t)
            assert abs(qa.expectation(rho, a) - amplitude_at_q(g, 0.5 - 0.2j, t)) < 1e-9
            assert abs(qa.expectation(rho, a.T @ a) - number_at_q(g, 0.29, t)) < 1e-9
        rho = s.stationary()
        assert abs(qa.expectation(rho, a) - stationary_amplitude_q(g)) < 1e-10
        assert abs(qa.expectation(rho, a.T @ a) - stationary_number_q(g)) < 1e-10
        assert abs(qa.parity(rho) - stationary_parity_q(g)) < 1e-9


def test_q4_quantum_regression():
    tau = np.linspace(0, 3, 13)
    for g in (COH, FOCK):
        C = LindbladSolver(g).correlation(tau)
        assert np.allclose(C, correlation_q(g, tau), rtol=1e-6, atol=1e-12)


def test_q6_spectrum():
    num, ex = LindbladSolver(SMALL).spectrum(), liouville_spectrum_q(SMALL)
    d = np.abs(num[:, None] - ex[None, :])
    assert d[linear_sum_assignment(d)].max() < 1e-8


def test_q7_trace_distance_and_husimi_w1():
    g = QuantumResetGenerator(1.0, 0.0, 0.5, coherent_state(1.0, 60))
    s = LindbladSolver(g)
    p, q = (density(coherent_state(z, 60)) for z in (3.0, -3.0))
    grid = np.arange(-7.5, 7.51, 0.1)
    for t in (0.2, 2.0, 6.0):
        rho, sig = s.evolve(p, t), s.evolve(q, t)
        assert qa.trace_distance(rho, sig) == pytest.approx(
            coherent_trace_distance_q(g, 6.0, t), rel=1e-6)
        wx, wy = qa.husimi_w1(rho, sig, grid)
        assert wx == pytest.approx(6 * np.exp(-1.5 * t), rel=1e-5)
        assert wy < 1e-8


def test_q8_fock_threshold_and_cat():
    for lam in (0.5, 2.0, 4.0):
        g = QuantumResetGenerator(1.0, 0.0, lam, fock_state(1, 4))
        w = lam / (lam + 2)
        rho = LindbladSolver(g).stationary()
        assert np.allclose(rho, np.diag([1 - w, w, 0, 0]))
        assert qa.wigner_origin(rho) == pytest.approx(2 / np.pi * (1 - 2 * w), abs=1e-12)
    s, al = LindbladSolver(CAT), 1.5
    cross = np.outer(coherent_state(al, N), coherent_state(-al, N).conj())
    for t in (0.1, 0.7):
        z = al * np.exp(-t)
        f = coherent_state(z, N).conj() @ s.damp(cross, t) @ coherent_state(-z, N)
        assert f == pytest.approx(interference_factor_q(CAT, al, t), abs=1e-9)
        eta = np.exp(-2 * t)
        for sgn, fn in ((1, np.cosh), (-1, np.sinh)):
            psi = cat_state(al, N, sgn)
            exact = fn((1 - 2 * eta) * al ** 2) / fn(al ** 2)
            assert qa.parity(s.damp(density(psi), t)) == pytest.approx(exact, abs=1e-8)
            assert damped_parity_q(CAT, psi, t) == pytest.approx(exact, abs=1e-8)


def test_wigner_and_husimi():
    x = np.linspace(-5, 5, 101)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    z = 0.8 - 0.5j
    r2 = (X - z.real) ** 2 + (Y - z.imag) ** 2
    rho = density(coherent_state(z, N))
    assert np.allclose(qa.wigner(rho, x, x), 2 / np.pi * np.exp(-2 * r2), atol=1e-9)
    assert np.allclose(qa.husimi(rho, x, x), np.exp(-r2) / np.pi, atol=1e-9)
    cat = density(cat_state(1.5, N, -1))
    W = qa.wigner(cat, x, x)
    assert W[50, 50] == pytest.approx(-2 / np.pi)
    assert qa.wigner_origin(cat) == pytest.approx(-2 / np.pi)
    assert W.sum() * h * h == pytest.approx(1.0, abs=1e-6)


def test_coherent_trajectory_is_classical_path():
    """a|z> = z|z>: losses do not change the state, <a> follows the PDMP path."""
    t = np.linspace(0, 30, 301)
    q = QuantumJumpSimulator(COH, seed=3, n_workers=1)
    c = PlanarPDMPSimulator(COH.classical(1.0), seed=3, n_workers=1)
    start, z0 = coherent_state(0.2 + 0.4j, N), np.array([0.2, 0.4])
    P = q.path(0, start, t)
    assert np.allclose(P[:, :2], c.path(0, z0, t), atol=1e-7)
    assert np.allclose(P[:, 2], np.sum(P[:, :2] ** 2, axis=1), atol=1e-7)
    T = np.array([4.0, 30.0])
    assert np.allclose(q.time_integral(0, start, T)[:, :2], c.time_integral(0, z0, T), atol=1e-7)


def test_jump_segments_number_integral_and_prefix():
    sim = QuantumJumpSimulator(CAT, seed=1, n_workers=1)
    start, psi, L = sim.segments(0, CAT.reset_state, 40.0)
    assert np.allclose(start + L, np.append(start[1:], 40.0))
    # d/ds ln‖ψ‖² = −2k<n>, hence ∫<n> ds = −ln S(L) / 2k
    S = np.sum(np.abs(sim._propagate(psi, L)) ** 2, axis=1)
    I = sim._segment_integral(psi, L)
    assert np.allclose(I[:, 2], -np.log(S) / (2 * CAT.k), atol=1e-9)
    assert np.allclose(np.abs(sim.path(0, CAT.reset_state, np.linspace(0, 40, 50))[:, 3]), 1.0)
    t = np.linspace(0, 10, 21)
    long = sim.path(0, CAT.reset_state, np.append(t, 40.0))[:-1]
    assert np.allclose(sim.path(0, CAT.reset_state, t), long, atol=1e-9)


def test_q1_q3_trajectories_match_master_equation():
    for g in (FOCK, CAT):
        sim = QuantumJumpSimulator(g, seed=5, n_workers=1)
        exact = np.array([stationary_number_q(g), stationary_parity_q(g)])
        t = np.array([0.0, 0.4, 20.0])
        E = sim.ensemble_paths(g.reset_state, t, 800)[..., 2:]
        m, se = erg.ensemble_mean(E)
        assert np.all(np.abs(m[-1] - exact) < 4 * se[-1])
        rho = LindbladSolver(g).evolve(density(g.reset_state), 0.4)
        early = [np.arange(N) @ np.diag(rho).real, qa.parity(rho)]
        assert np.all(np.abs(m[1] - early) < 4 * se[1])
        A = sim.ensemble_time_integrals(g.reset_state, [600.0], 16)[:, 0, 2:] / 600.0
        m, se = erg.ensemble_mean(A)
        assert np.all(np.abs(m - exact) < 4.5 * se + 2e-3)   # O(1/T) due to the start
    a = sim.ensemble_paths(CAT.reset_state, t, 8)
    b = QuantumJumpSimulator(CAT, seed=5, n_workers=2).ensemble_paths(CAT.reset_state, t, 8)
    assert np.array_equal(a, b)


def test_invalid_input():
    with pytest.raises(ValueError):
        coherent_state(5.0, 10)
    with pytest.raises(ValueError):
        QuantumResetGenerator(0.0, 0.0, 0.5, fock_state(1, 4))
    with pytest.raises(ValueError):
        LindbladSolver(FOCK).damp(np.eye(N), -1.0)
