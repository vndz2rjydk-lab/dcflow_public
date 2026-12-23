import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from dcflow.model.proton import (
    HBAR, ProtonDoubleWell, ProtonResetGenerator, superposition, superposition_bloch,
    free_bloch_tls, stationary_bloch_tls, bloch_at_tls, liouville_spectrum_tls,
)
from dcflow.model.quantum import density
from dcflow.solvers.proton import ProtonSolver
from dcflow.solvers.trajectories import PDMPSimulator, ProtonSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import proton as pa
from dcflow.analysis import quantum as qa

WELL = ProtonDoubleWell()
LEFT, RIGHT = WELL.localized_states()
DELTA = WELL.splitting / HBAR
G = ProtonResetGenerator.from_well(WELL, 0.3 * DELTA, 0.2 * DELTA,
                                   superposition(LEFT, RIGHT, np.pi / 2))
MIX = 0.5 * (density(LEFT) + density(RIGHT))


def tls(phi, gamma=0.4):
    return ProtonResetGenerator.two_level(1.0, 0.3, gamma, (1.0, np.exp(1j * phi)))


def test_dvr_converged_and_orthonormal():
    fine = ProtonDoubleWell(n_grid=361, width=3.3)
    assert np.allclose(WELL.energies, fine.energies, rtol=1e-8)
    assert WELL.splitting == pytest.approx(fine.splitting, rel=1e-7)
    assert np.allclose(WELL.matrix(np.ones_like(WELL.x)), np.eye(12), atol=1e-10)
    # Virialsatz im Grundzustand: 2<T> = <x V'>, unabhängig von der Diagonalisierung
    x, a = WELL.x, WELL.a
    xdV = 4 * WELL.barrier * (x / a) ** 2 * ((x / a) ** 2 - 1)
    T = WELL.energies[0] - WELL.matrix(WELL.potential(x))[0, 0]
    assert 2 * T == pytest.approx(WELL.matrix(xdV)[0, 0], rel=1e-8)


def test_localized_states_and_tilt():
    P = G.operators[0]
    assert (RIGHT.conj() @ P @ RIGHT).real > 0.95 and (LEFT.conj() @ P @ LEFT).real < 0.05
    assert abs(LEFT.conj() @ RIGHT) < 1e-12
    assert np.allclose(superposition(LEFT, RIGHT, 0.0), np.eye(12)[0], atol=1e-9)
    # Asymmetrie größer als die Aufspaltung: der Grundzustand sitzt in der tieferen Mulde
    w = ProtonDoubleWell(tilt=10 * WELL.splitting)
    assert w.matrix(w.x)[0, 0] < -0.5 * w.a


def test_heavier_particle_tunnels_less():
    assert ProtonDoubleWell(kinetic=WELL.kinetic / 2).splitting < 0.3 * WELL.splitting


def test_free_bloch_solves_the_bloch_equations():
    for Gamma in (0.0, 0.5, 2.0, 5.0):                   # unter-, aperiodisch, überdämpft
        A = np.array([[-Gamma, 0, 0], [0, -Gamma, -1.0], [0, 1.0, 0]])
        r0 = np.array([0.3, -0.5, 0.6])
        for t in (0.0, 0.7, 4.0):
            assert np.allclose(free_bloch_tls(1.0, Gamma, r0, t), expm(A * t) @ r0, atol=1e-10)


def test_two_level_solver_matches_exact_references():
    for gamma in (0.4, 3.0):
        for phi in (0.0, 0.8, np.pi / 2):
            g = tls(phi, gamma)
            s, r = ProtonSolver(g), superposition_bloch(phi)
            assert np.allclose(g.bloch(density(g.reset_state)), r)
            assert np.allclose(g.bloch(s.stationary()),
                               stationary_bloch_tls(1.0, g.dephasing, 0.3, r), atol=1e-12)
            for t in (0.5, 4.0):
                assert np.allclose(g.bloch(s.evolve(density(g.left), t)),
                                   bloch_at_tls(1.0, g.dephasing, 0.3, (0, 0, -1), r, t), atol=1e-10)
        d = np.abs(s.spectrum()[:, None] - liouville_spectrum_tls(1.0, g.dephasing, 0.3)[None])
        assert d[linear_sum_assignment(d)].max() < 1e-10


def test_superposition_differs_from_mixture():
    """Gleiche Anfangsbesetzung ½/½; nur die Phase verschiebt P_R."""
    s = ProtonSolver(G)
    rho, mix = s.stationary(), s.stationary(MIX)
    P = G.operators[0]
    assert qa.expectation(mix, P).real == pytest.approx(0.5, abs=1e-9)
    assert qa.expectation(rho, P).real > 0.57
    conj = ProtonSolver(ProtonResetGenerator.from_well(
        WELL, G.reset_rate, G.kick_rate, superposition(LEFT, RIGHT, -np.pi / 2))).stationary()
    assert qa.expectation(rho, P).real + qa.expectation(conj, P).real == pytest.approx(1.0, abs=1e-9)


def test_state_stays_physical_and_solver_matches_liouvillian():
    s, L = ProtonSolver(G), ProtonSolver(G).liouvillian()
    start = density(LEFT)
    for t in (0.0, 0.1 / DELTA, 3 / DELTA, 60 / G.reset_rate):
        rho = s.evolve(start, t)
        tr, low, herm = qa.state_defects(rho)
        assert tr < 1e-10 and low > -1e-10 and herm < 1e-10
    t = 3 / DELTA
    assert np.allclose(s.evolve(start, t).ravel(), expm(L * t) @ start.ravel(), atol=1e-9)


def test_phase_space_functions():
    x, p = WELL.x, np.linspace(-40, 40, 401)
    hp = p[1] - p[0]
    sup = density(superposition(LEFT, RIGHT))
    for rho in (sup, MIX):
        W = pa.position_wigner(rho, WELL.psi, x, p)
        assert W.sum() * WELL.h * hp == pytest.approx(1.0, abs=1e-6)
        assert np.allclose(W.sum(axis=0) * hp, pa.position_density(rho, WELL.psi), atol=1e-6)
        assert np.allclose(W.sum(axis=1) * WELL.h, pa.momentum_density(rho, WELL.psi, x, p), atol=1e-6)
    neg = [pa.wigner_negativity(pa.position_wigner(r, WELL.psi, x, p), x, p) for r in (sup, MIX)]
    assert neg[0] > 3 * neg[1]


def test_trajectories_prefix_parallel_and_integral():
    sim = ProtonSimulator(G, seed=2, n_workers=1)
    T = 30 / DELTA
    t = np.linspace(0, T, 4001)
    path = sim.path(0, LEFT, t)
    assert np.allclose(path[:2000], sim.path(0, LEFT, t[:2000]), atol=1e-10)
    I = sim.time_integral(0, LEFT, [T])[0]
    assert np.allclose(I[0], np.trapezoid(path[:, 0], t), atol=3e-3 * T)
    assert np.array_equal(sim.resets(0, T), PDMPSimulator(G, seed=2).resets(0, T))
    assert np.allclose(np.linalg.norm(sim.segments(0, LEFT, T)[1], axis=1), 1.0)
    par = ProtonSimulator(G, seed=2, n_workers=2).ensemble_paths(LEFT, t[::400], 8)
    assert np.array_equal(par, sim.ensemble_paths(LEFT, t[::400], 8))


def test_ensemble_and_birkhoff_match_solver():
    s, sim = ProtonSolver(G), ProtonSimulator(G, seed=4, n_workers=1)
    expect = lambda rho: np.einsum("omn,nm->o", G.operators, rho).real
    t = np.array([0.0, 2 / DELTA, 30 / DELTA])
    m, se = erg.ensemble_mean(sim.ensemble_paths(LEFT, t, 1500))
    for j in (1, 2):
        assert np.all(np.abs(m[j] - expect(s.evolve(density(LEFT), t[j]))) < 4 * se[j])
    T = 1500 / DELTA
    A = sim.ensemble_time_integrals(G.reset_state, [T], 16)[:, 0] / T
    m, se = erg.ensemble_mean(A)
    assert np.all(np.abs(m - expect(s.stationary())) < 4.5 * se)


def test_invalid_input():
    with pytest.raises(ValueError):
        ProtonDoubleWell(barrier=-1.0)
    with pytest.raises(ValueError):
        ProtonResetGenerator.two_level(1.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        ProtonSolver(tls(0.0)).free(np.eye(2), -1.0)
