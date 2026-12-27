import numpy as np
from dcflow.model.measures import DiracMeasure
from dcflow.model.generators import DriftResetGenerator
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.analysis.observables import Observables


def make():
    g = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0, sign=-1)
    sg = SemiGroupEvolution(g, n_nodes=64, n_samples=200_000,
                            rng=np.random.default_rng(1))
    mu0 = DiracMeasure(np.array([0.3, 0.8]), np.array([0.4, 0.6]))
    return sg, mu0


def test_mass_conserved():
    sg, mu0 = make()
    assert abs(sg.evolve(mu0, 3.0).mass - 1.0) < 1e-12


def test_mass_relaxes_to_one():
    """Quelle mit fester Rate λ: M(t) = 1 + (M0 − 1) e^{−λt}."""
    sg, mu0 = make()
    lam = sg.g.reset_rate
    for M0 in (0.3, 2.0):
        mu = DiracMeasure(mu0.x, mu0.w * M0)
        for t in (1.0, 5.0, 80.0):
            M = sg.evolve(mu, t).mass
            assert abs(M - (1 + (M0 - 1) * np.exp(-lam * t))) < 1e-12
        mc = sg.evolve(mu, 3.0, method="mc").mass
        assert abs(mc - (1 + (M0 - 1) * np.exp(-3 * lam))) < 0.01


def test_stationary_measure_moments():
    from dcflow.model.generators import stationary_measure, stationary_moment
    sg, _ = make()
    mu = stationary_measure(sg.g)
    for p in (1.0, 2.0):
        assert abs(mu.integrate(lambda a: a ** p) - stationary_moment(sg.g, p)) < 1e-8


def test_stationary_measure_plus_sign():
    """sign=+1: Atome wachsen (α ≥ α0), früher fälschlich α0 e^{−kU}."""
    from dcflow.model.generators import stationary_measure
    g = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0, sign=+1)
    assert np.all(stationary_measure(g).x >= 1.0)


def test_semigroup_property_affine():
    sg, mu0 = make()
    mu = DiracMeasure(mu0.x, 2.5 * mu0.w)
    direct = sg.evolve(mu, 2.0)
    iterated = sg.evolve(sg.evolve(mu, 1.0), 1.0)
    assert abs(direct.mass - iterated.mass) < 1e-12
    assert abs(direct.integrate(np.sin) - iterated.integrate(np.sin)) < 1e-8


def test_semigroup_property():
    sg, mu0 = make()
    direct = sg.evolve(mu0, 2.0)
    iterated = sg.evolve(sg.evolve(mu0, 1.0), 1.0)
    assert Observables().mmd(direct, iterated) < 1e-6


def test_mc_matches_quadrature():
    sg, mu0 = make()
    mc = sg.evolve(mu0, 2.0, method="mc")
    assert Observables().wasserstein1(mc, sg.evolve(mu0, 2.0)) < 0.01
