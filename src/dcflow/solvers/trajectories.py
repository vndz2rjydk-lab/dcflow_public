"""Lagrangian simulation of individual PDMP trajectories.

A particle follows the flow φ_t and jumps to α0 at rate λ.
Between resets the path is known exactly. The solver only draws the
reset times (Poisson process with rate λ). It evaluates the path on arbitrary
time grids or integrates α^p exactly over time (Birkhoff integrals).

Reproducibility: trajectory i uses SeedSequence(seed, spawn_key=(i,)).
The result of trajectory i therefore does not depend on the number of processes,
the split into blocks or the end time T (prefix stability).
The same index i with different x0 means the same reset times
(synchronous coupling).
"""
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from dcflow.model.generators import DriftResetGenerator

_BLOCK = 1024   # fixed block size, so that the random stream is prefix-stable


class PDMPSimulator:
    """Lagrangian simulator for DriftResetGenerator (1D).

    Parameters
    ----------
    generator : DriftResetGenerator
        Model; exact time integrals additionally use `k` and `sign`.
    seed : int, default 0
        Root of all random streams. Trajectory i uses SeedSequence(seed, spawn_key=(i,)).
    n_workers : int, optional
        Number of processes for ensembles. Default: os.cpu_count().
        The results do not depend on it.
    """

    def __init__(self, generator: DriftResetGenerator, seed: int = 0,
                 n_workers: int | None = None):
        self.g = generator
        self.seed = seed
        self.n_workers = n_workers if n_workers is not None else (os.cpu_count() or 1)

    # -- single trajectory -------------------------------------------------------

    def rng(self, i: int) -> np.random.Generator:
        """Independent, reproducible random generator of trajectory i."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i,)))

    def resets(self, i: int, T: float) -> np.ndarray:
        """Ascending reset times of trajectory i in (0, T].

        The waiting times are drawn in fixed blocks (1024), so
        the reset times are prefix-stable: resets(i, T1) is an initial segment of
        resets(i, T2) for T1 < T2.
        """
        rng = self.rng(i)
        scale = 1.0 / self.g.reset_rate
        chunks, t_last = [], 0.0
        while t_last <= T:
            r = t_last + np.cumsum(rng.exponential(scale, size=_BLOCK))
            chunks.append(r)
            t_last = r[-1]
        r = np.concatenate(chunks)
        return r[r <= T]

    def path(self, i: int, x0: float, times) -> np.ndarray:
        """α(t) of trajectory i on an ascending time grid.

        Parameters
        ----------
        i : int
            Trajectory index (determines the reset times).
        x0 : float
            Starting point α(0).
        times : array_like
            Ascending evaluation times ≥ 0.

        Returns
        -------
        np.ndarray
            α(t) on `times`, exact (no time-step discretization).
        """
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")          # resets ≤ t
        last = np.concatenate([[0.0], r])[n]                  # last reset (0 if none)
        with np.errstate(over="ignore"):
            return np.where(n > 0,
                            self.g.flow(self.g.reset_point, times - last),
                            self.g.flow(x0, times))

    def _segment_integral(self, a, L, p):
        """∫_0^L φ_s(a)^p ds = a^p (e^{s p k L} − 1) / (s p k), exact.

        Affine drift (generator with attribute c ≠ 0, e.g. AffineDriftResetGenerator):
        ∫_0^L φ_s(a) ds = (a + c)(e^{kL} − 1)/k − cL, only for p = 1 (otherwise p = 0).
        """
        if p == 0:
            return np.asarray(L, dtype=float)
        c = getattr(self.g, "c", 0.0)
        if c != 0.0:
            if p != 1:
                raise NotImplementedError("affine drift: exact time integrals only for p = 1")
            k = self.g.k
            with np.errstate(over="ignore", invalid="ignore"):
                return (np.asarray(a, dtype=float) + c) * np.expm1(k * L) / k - c * L
        rate = self.g.sign * p * self.g.k
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(a, dtype=float) ** p * np.expm1(rate * L) / rate

    def time_integral(self, i: int, x0: float, T_check, p: float = 1.0) -> np.ndarray:
        """∫_0^T α_s^p ds exactly for all T in T_check (ascending).

        Parameters
        ----------
        i : int
            Trajectory index.
        x0 : float
            Starting point α(0).
        T_check : array_like
            Ascending end times T.
        p : float, default 1.0
            Exponent of the observable α^p.

        Returns
        -------
        np.ndarray
            Time integrals, shape (len(T_check),). Divided by T this gives
            the Birkhoff average (see analysis.ergodicity.birkhoff_average).
        """
        T_check = np.asarray(T_check, dtype=float)
        r = self.resets(i, T_check[-1])
        b = np.concatenate([[0.0], r])                        # segment starts
        a = np.concatenate([[x0], np.full(r.size, self.g.reset_point)])
        full = self._segment_integral(a[:-1], np.diff(b), p)
        cum = np.concatenate([[0.0], np.cumsum(full)])
        j = np.searchsorted(b, T_check, side="right") - 1
        return cum[j] + self._segment_integral(a[j], T_check - b[j], p)

    # -- ensembles, parallel -------------------------------------------------------

    def _map(self, task, n_traj, args):
        """Runs method `task` for trajectories 0..n_traj−1, in blocks distributed over processes."""
        idx = np.arange(n_traj)
        n_chunks = min(n_traj, 4 * self.n_workers)
        chunks = [c for c in np.array_split(idx, n_chunks) if c.size]
        jobs = [(self, task, c, args) for c in chunks]
        if self.n_workers <= 1 or len(chunks) == 1:
            parts = [_run_chunk(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=self.n_workers) as ex:
                parts = list(ex.map(_run_chunk, jobs))
        return np.concatenate(parts, axis=0)

    def ensemble_paths(self, x0: float, times, n_traj: int) -> np.ndarray:
        """Array (n_traj, len(times)) with α_i(t), in parallel over `n_workers` processes.

        Row i is identical to path(i, x0, times).
        """
        return self._map("path", n_traj, (x0, np.asarray(times, dtype=float)))

    def ensemble_time_integrals(self, x0: float, T_check, n_traj: int,
                                p: float = 1.0) -> np.ndarray:
        """Array (n_traj, len(T_check)) with ∫_0^T α_i^p ds, in parallel.

        Row i is identical to time_integral(i, x0, T_check, p).
        """
        return self._map("time_integral", n_traj,
                         (x0, np.asarray(T_check, dtype=float), p))


class PlanarPDMPSimulator(PDMPSimulator):
    """Lagrangian trajectories for LinearDriftResetGenerator2D (x ∈ R²).

    Same random streams as PDMPSimulator (reset times depend only on λ,
    seed and index). Paths have shape (n_t, 2), ensembles (n_traj, n_t, 2).
    """

    def path(self, i: int, x0, times) -> np.ndarray:
        """x(t) of trajectory i, shape (len(times), 2). x0 has shape (2,)."""
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")
        last = np.concatenate([[0.0], r])[n]
        start = np.where((n > 0)[:, None], self.g.reset_point, np.asarray(x0, dtype=float))
        return self.g.flow(start, times - last)

    def _segment_integral(self, a, L):
        """∫_0^L e^{As} a ds = A^{-1}(e^{AL} − I) a, exact."""
        return np.linalg.solve(self.g.A, (self.g.flow(a, L) - a).T).T

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T x_s ds exactly for all T in T_check, shape (len(T_check), 2)."""
        T_check = np.asarray(T_check, dtype=float)
        r = self.resets(i, T_check[-1])
        b = np.concatenate([[0.0], r])
        a = np.vstack([np.asarray(x0, dtype=float), np.tile(self.g.reset_point, (r.size, 1))])
        full = self._segment_integral(a[:-1], np.diff(b))
        cum = np.vstack([np.zeros(2), np.cumsum(full, axis=0)])
        j = np.searchsorted(b, T_check, side="right") - 1
        return cum[j] + self._segment_integral(a[j], T_check - b[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Array (n_traj, len(T_check), 2) with ∫_0^T x_i ds."""
        return self._map("time_integral", n_traj,
                         (np.asarray(x0, dtype=float), np.asarray(T_check, dtype=float)))


class QuantumJumpSimulator(PDMPSimulator):
    """Quantum trajectories (quantum jumps) for QuantumResetGenerator.

    At rate λ the state is reset to φ0 (same reset times as
    PDMPSimulator), at rate 2k<n> a quantum is lost, ψ → aψ/‖aψ‖.
    In between, ψ(s) ∝ e^{(−k+iω)ns} ψ. The average over trajectories is ρ_t.
    Loss times come from the exact survival function Σ|ψ_m|² e^{−2kms}
    (bisection), no time step. Their random stream has spawn_key (i, 2) and
    uses N numbers per reset cycle, so it is prefix-stable.

    The output are the expectation values in the order of `OBSERVABLES`:
    Re<a>, Im<a>, <n>, <Π>. Initial states are vectors of shape (N,).
    """

    OBSERVABLES = ("re_a", "im_a", "n", "parity")
    _PANEL_CHUNK = 2000

    def loss_rng(self, i: int) -> np.random.Generator:
        """Random generator of the loss times of trajectory i."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 2)))

    def _loss_times(self, p, u, L):
        """Solves Σ_m p_m e^{−2kms} = u on [0, L]. Returns (s, lost?), otherwise s = L."""
        rate = 2 * self.g.k * np.arange(p.shape[1])
        survival = lambda q, s: np.sum(q * np.exp(-rate * s[:, None]), axis=1)
        lost = survival(p, L) < u
        s = L.copy()
        if lost.any():
            q, v = p[lost], u[lost]
            lo, hi = np.zeros(v.size), L[lost]
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                above = survival(q, mid) >= v
                lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
            s[lost] = 0.5 * (lo + hi)
        return s, lost

    def segments(self, i: int, psi0, T: float):
        """Jump-free segments of trajectory i on [0, T].

        Returns
        -------
        tuple of np.ndarray
            (start, psi, length) with shapes (n,), (n, N), (n,), ordered in time;
            psi is the normalized state at the start of the segment.
        """
        N = self.g.dim
        start = np.concatenate([[0.0], self.resets(i, T)])
        rest = np.diff(np.append(start, T))
        psi = np.tile(self.g.reset_state, (start.size, 1))
        psi0 = np.asarray(psi0, dtype=complex)
        psi[0] = psi0 / np.linalg.norm(psi0)
        U = self.loss_rng(i).random((start.size, N))
        root = np.sqrt(np.arange(1.0, N))
        out = []
        for wave in range(N):                    # at most N − 1 losses per cycle
            s, lost = self._loss_times(np.abs(psi) ** 2, U[:, wave], rest)
            out.append((start, psi, s))
            if not lost.any():
                break
            start, rest, U = (start + s)[lost], (rest - s)[lost], U[lost]
            phi = self._propagate(psi[lost], s[lost])
            psi = np.zeros_like(phi)
            psi[:, :-1] = phi[:, 1:] * root
            psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        start, psi, length = (np.concatenate(c) for c in zip(*out))
        order = np.argsort(start, kind="stable")
        return start[order], psi[order], length[order]

    def _propagate(self, psi, s):
        """Unnormalized e^{(−k+iω)ns} ψ; psi (..., N), s (...)."""
        rate = (-self.g.k + 1j * self.g.omega) * np.arange(self.g.dim)
        return psi * np.exp(rate * np.asarray(s)[..., None])

    def _observe(self, psi, s):
        """Expectation values at time s after the segment start, shape s.shape + (4,)."""
        phi = self._propagate(psi, s)
        m = np.arange(self.g.dim)
        p = np.abs(phi) ** 2
        a = np.sum(phi[..., :-1].conj() * phi[..., 1:] * np.sqrt(m[1:]), axis=-1)
        vals = np.stack([a.real, a.imag, p @ m, p @ (-1.0) ** m], axis=-1)
        return vals / p.sum(axis=-1)[..., None]

    def _segment_integral(self, psi, L):
        """∫_0^L <O>(s) ds per segment, shape (n, 4).

        12-point Gauss on subintervals of length ≤ 1/max(k, |ω|/3). The
        integrands are analytic; the error is close to rounding.
        """
        x, w = np.polynomial.legendre.leggauss(12)
        x, w = 0.5 * (x + 1), 0.5 * w
        n_sub = np.maximum(1, np.ceil(L * max(self.g.k, abs(self.g.omega) / 3))).astype(int)
        idx = np.repeat(np.arange(L.size), n_sub)
        pos = np.arange(idx.size) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
        h = (L / n_sub)[idx]
        out = np.zeros((L.size, len(self.OBSERVABLES)))
        for c in range(0, idx.size, self._PANEL_CHUNK):
            j = slice(c, c + self._PANEL_CHUNK)
            vals = self._observe(psi[idx[j], None, :], (pos[j, None] + x) * h[j, None])
            np.add.at(out, idx[j], np.einsum("pqo,q->po", vals, w) * h[j, None])
        return out

    def path(self, i: int, x0, times) -> np.ndarray:
        """Expectation values along trajectory i, shape (len(times), 4). x0: initial vector ψ."""
        times = np.asarray(times, dtype=float)
        start, psi, _ = self.segments(i, x0, times[-1])
        j = np.searchsorted(start, times, side="right") - 1
        return self._observe(psi[j], times - start[j])

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T <ψ_s|O|ψ_s> ds for all T in T_check (ascending), shape (n_T, 4)."""
        T_check = np.asarray(T_check, dtype=float)
        start, psi, length = self.segments(i, x0, T_check[-1])
        full = self._segment_integral(psi, length)
        cum = np.vstack([np.zeros(full.shape[1]), np.cumsum(full, axis=0)])
        j = np.searchsorted(start, T_check, side="right") - 1
        return cum[j] + self._segment_integral(psi[j], T_check - start[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Array (n_traj, len(T_check), 4) of the time integrals, in parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float)))


class ProtonSimulator(PDMPSimulator):
    """Quantum trajectories for ProtonResetGenerator: a PDMP in Hilbert space.

    Between events ψ(s) = e^{−iωs} ψ. At rate γ a
    momentum kick ψ → K_± ψ hits (each sign with probability ½), at rate λ ψ is reset to φ0
    (same reset times as PDMPSimulator). The average over trajectories is ρ_t.
    Kick times and signs come in blocks from the stream spawn_key=(i, 3),
    so they are prefix-stable. No time step; time integrals are exact.

    The output are the expectation values of `generator.operators`
    (P_R, coherence 2Re ρ_LR, excitation energy). Initial states have shape (N,).
    """

    def kicks(self, i: int, T: float):
        """(times, signs ±1) of the momentum kicks of trajectory i in (0, T]."""
        if self.g.kick_rate == 0:
            return np.empty(0), np.empty(0, dtype=int)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 3)))
        times, signs, last = [], [], 0.0
        while last <= T:
            times.append(last + np.cumsum(rng.exponential(1 / self.g.kick_rate, _BLOCK)))
            signs.append(2 * rng.integers(0, 2, _BLOCK) - 1)
            last = times[-1][-1]
        times, signs = np.concatenate(times), np.concatenate(signs)
        return times[times <= T], signs[times <= T]

    def segments(self, i: int, psi0, T: float):
        """Event-free segments: (start, psi at the start, length), shapes (n,), (n, N), (n,)."""
        r = self.resets(i, T)
        tk, sk = self.kicks(i, T)
        times = np.concatenate([r, tk])
        order = np.argsort(times, kind="stable")
        kind = np.concatenate([np.zeros(r.size, dtype=int), sk])[order]
        start = np.concatenate([[0.0], times[order]])
        length = np.diff(np.append(start, T))
        phase = np.exp(-1j * np.outer(length, self.g.omegas))
        # K_− = K_+†
        kick = {1: self.g.kick, -1: self.g.kick.conj().T}
        psi = np.empty((start.size, self.g.dim), dtype=complex)
        psi0 = np.asarray(psi0, dtype=complex)
        psi[0] = psi0 / np.linalg.norm(psi0)
        for n, e in enumerate(kind):
            psi[n + 1] = self.g.reset_state if e == 0 else kick[e] @ (phase[n] * psi[n])
        return start, psi, length

    def _observe(self, psi, s):
        """Expectation values at time s after the segment start, shape (n, 3)."""
        phi = psi * np.exp(-1j * np.outer(s, self.g.omegas))
        return np.einsum("tm,omn,tn->to", phi.conj(), self.g.operators, phi, optimize=True).real

    def _segment_integral(self, psi, L):
        """∫_0^L <O>(s) ds, exact: Σ ψ_m* O_mn ψ_n ∫e^{i(ω_m−ω_n)s} ds, shape (n, 3)."""
        d = np.subtract.outer(self.g.omegas, self.g.omegas)
        half = 0.5 * L[:, None, None] * d
        F = L[:, None, None] * np.exp(1j * half) * np.sinc(half / np.pi)
        return np.einsum("tm,tmn,omn,tn->to", psi.conj(), F, self.g.operators, psi,
                         optimize=True).real

    def path(self, i: int, x0, times) -> np.ndarray:
        """Expectation values along trajectory i, shape (len(times), 3). x0: initial vector ψ."""
        times = np.asarray(times, dtype=float)
        start, psi, _ = self.segments(i, x0, times[-1])
        j = np.searchsorted(start, times, side="right") - 1
        return self._observe(psi[j], times - start[j])

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T <ψ_s|O|ψ_s> ds for all T in T_check (ascending), shape (n_T, 3)."""
        T_check = np.asarray(T_check, dtype=float)
        start, psi, length = self.segments(i, x0, T_check[-1])
        full = self._segment_integral(psi, length)
        cum = np.vstack([np.zeros(full.shape[1]), np.cumsum(full, axis=0)])
        j = np.searchsorted(start, T_check, side="right") - 1
        return cum[j] + self._segment_integral(psi[j], T_check - start[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Array (n_traj, len(T_check), 3) of the time integrals, in parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float)))


class LogDiffusionSimulator(PDMPSimulator):
    """Lagrangian trajectories for LogDiffusionResetGenerator (diffusion in x = ln α).

    Same reset times as PDMPSimulator. The Brownian noise comes from a
    separate stream, spawn_key=(i, 1). The same index and the same time grid therefore mean
    the same resets and the same noise (synchronous coupling).

    On the grid the paths are exact in distribution. They are prefix-stable only
    for the same grid, because every grid step consumes one normal variate.
    """

    def log_path(self, i: int, x0: float, times) -> np.ndarray:
        """ln α(t) of trajectory i on an ascending time grid.
        Per grid step only the time s since the last reset within the step counts
        (without a reset the whole step): increment μs + √(2Ds) Z.

        Parameters
        ----------
        i : int
            Trajectory index (determines reset times and noise).
        x0 : float
            Starting point α(0) > 0, in α and not in ln α.
        times : array_like
            Ascending evaluation times ≥ 0.
        """
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")           # resets ≤ t
        last = np.concatenate([[0.0], r])[n]
        prev = np.concatenate([[0.0], times[:-1]])
        s = times - np.maximum(prev, last)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 1)))
        C = np.cumsum(self.g.mu * s + np.sqrt(2 * self.g.D * s) * rng.standard_normal(times.size))
        # Sum of the increments from step m on, in which the last reset occurred
        m = np.searchsorted(times, last, side="left")
        before = np.concatenate([[0.0], C])[m]
        return np.where(n > 0, self.g.x0 + (C - before), np.log(x0) + C)

    def path(self, i: int, x0: float, times) -> np.ndarray:
        """α(t) = exp(log_path) of trajectory i."""
        return np.exp(self.log_path(i, x0, times))

    def time_integral(self, i: int, x0: float, T_check, p: float | None = 1.0,
                      dt: float = 0.01) -> np.ndarray:
        """∫_0^T α^p ds, with p=None ∫_0^T ln α ds, by the trapezoidal rule with step dt.

        Not exact as in the PDMP: between the grid points the path is random.

        Raises
        ------
        ValueError
            If T_check does not consist of multiples of dt.
        """
        T_check = np.asarray(T_check, dtype=float)
        j = np.rint(T_check / dt).astype(int)
        if not np.allclose(j * dt, T_check, rtol=1e-9, atol=1e-9):
            raise ValueError("T_check must consist of multiples of dt")
        x = self.log_path(i, x0, dt * np.arange(j[-1] + 1))
        f = x if p is None else np.exp(p * x)
        return np.concatenate([[0.0], np.cumsum(0.5 * dt * (f[1:] + f[:-1]))])[j]

    def ensemble_log_paths(self, x0: float, times, n_traj: int) -> np.ndarray:
        """Array (n_traj, len(times)) with ln α_i(t), in parallel."""
        return self._map("log_path", n_traj, (x0, np.asarray(times, dtype=float)))

    def ensemble_time_integrals(self, x0: float, T_check, n_traj: int,
                                p: float | None = 1.0, dt: float = 0.01) -> np.ndarray:
        """Array (n_traj, len(T_check)) with the time integrals from time_integral, in parallel."""
        return self._map("time_integral", n_traj,
                         (x0, np.asarray(T_check, dtype=float), p, dt))


class PlanarDiffusionSimulator(PDMPSimulator):
    """Lagrangian trajectories for PlanarDiffusionResetGenerator (x ∈ R², additive noise).

    Same reset times as PDMPSimulator and PlanarPDMPSimulator. Noise and scatter at the
    reset come from the stream spawn_key=(i, 4), four normal variates per grid step.
    The same index and the same time grid mean the same resets and the same noise
    (synchronous coupling). On the grid the paths are exact in distribution, prefix-stable
    only for the same grid.
    """

    def path(self, i: int, x0, times) -> np.ndarray:
        """x(t) of trajectory i on an ascending time grid, shape (len(times), 2)."""
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")           # resets ≤ t
        last = np.concatenate([[0.0], r])[n]
        prev = np.concatenate([[0.0], times[:-1]])
        fresh = np.diff(np.concatenate([[0], n])) > 0         # reset in this step
        s = times - np.maximum(prev, last)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 4)))
        Z = rng.standard_normal((times.size, 4))
        g = self.g
        factor = np.exp((g.sign * g.k + 1j * g.omega) * s)
        noise = np.sqrt(g.variance(0.0, s)) * (Z[:, 0] + 1j * Z[:, 1])
        start = complex(*g.reset_point) + np.sqrt(g.reset_var) * (Z[:, 2] + 1j * Z[:, 3])
        z, out = complex(*np.asarray(x0, dtype=float)), []
        # Recursion instead of a cumulative sum: otherwise e^{kt} would overflow
        for a, b, c, new in zip(factor.tolist(), noise.tolist(), start.tolist(), fresh.tolist()):
            z = a * (c if new else z) + b
            out.append(z)
        out = np.array(out)
        return np.stack([out.real, out.imag], axis=-1)

    def time_integral(self, i: int, x0, T_check, dt: float = 0.01) -> np.ndarray:
        """∫_0^T x ds by the trapezoidal rule with step dt, shape (len(T_check), 2).

        Raises
        ------
        ValueError
            If T_check does not consist of multiples of dt.
        """
        T_check = np.asarray(T_check, dtype=float)
        j = np.rint(T_check / dt).astype(int)
        if not np.allclose(j * dt, T_check, rtol=1e-9, atol=1e-9):
            raise ValueError("T_check must consist of multiples of dt")
        x = self.path(i, x0, dt * np.arange(j[-1] + 1))
        steps = np.cumsum(0.5 * dt * (x[1:] + x[:-1]), axis=0)
        return np.vstack([np.zeros(2), steps])[j]

    def ensemble_time_integrals(self, x0, T_check, n_traj: int, dt: float = 0.01) -> np.ndarray:
        """Array (n_traj, len(T_check), 2) of the time integrals, in parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float), dt))


class ModulatedPDMPSimulator(PDMPSimulator):
    """Lagrangian simulator for ModulatedAffineGenerator: rates (k_j, λ_j) switch with the environment.

    Exact, without time step. The environment J_t (Markov chain with generator Q) comes from the
    stream spawn_key=(i, 6): first one uniform variate for the initial state (from π if
    no j0 is given), then holding times and jump targets in blocks. The resets are the
    times at which the cumulative rate Λ(t) = ∫_0^t λ_{J_s} ds crosses the points of a
    Poisson process with rate 1 (stream spawn_key=(i,), as in PDMPSimulator).
    Between events, α_t + c = (α_start + c) exp(K(t) − K(t_start)) with
    K(t) = ∫_0^t k_{J_s} ds.

    Both are prefix-stable. The same index means the same environment and the same reset times,
    even for different starting points (synchronous coupling).

    Parameters
    ----------
    generator : ModulatedAffineGenerator
        Model.
    seed : int, default 0
        Root of all random streams.
    n_workers : int, optional
        Number of processes for ensembles (the result does not depend on it).
    """

    def environment(self, i: int, T: float, j0: int | None = None):
        """Switching times s_0 = 0 < s_1 < … ≤ T and states j_m on [s_m, s_{m+1}).

        Returns
        -------
        s : np.ndarray
            Switching times, starting with 0.
        states : np.ndarray of int
            Environment state from the respective switching time on.
        """
        g = self.g
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 6)))
        u0 = rng.random()
        if j0 is None:
            j0 = int(min(np.searchsorted(np.cumsum(g.pi), u0, side="right"), g.n_states - 1))
        rates = -np.diag(g.Q)
        jump = np.where(rates[:, None] > 0,
                        (g.Q - np.diag(np.diag(g.Q))) / np.where(rates > 0, rates, 1.0)[:, None],
                        0.0)
        cum_jump = np.cumsum(jump, axis=1)
        s, states, t, j = [0.0], [j0], 0.0, j0
        while t <= T:
            E = rng.exponential(size=_BLOCK)
            U = rng.random(size=_BLOCK)
            for e, u in zip(E, U):
                if rates[j] <= 0:
                    t = np.inf
                    break
                t += e / rates[j]
                if t > T:
                    break
                j = int(min(np.searchsorted(cum_jump[j], u, side="right"), g.n_states - 1))
                s.append(t)
                states.append(j)
        return np.asarray(s), np.asarray(states, dtype=int)

    def _unit_points(self, i: int, L_max: float) -> np.ndarray:
        """Poisson points with rate 1 in (0, L_max], in blocks (prefix-stable)."""
        rng = self.rng(i)
        chunks, last = [], 0.0
        while last <= L_max:
            r = last + np.cumsum(rng.exponential(1.0, size=_BLOCK))
            chunks.append(r)
            last = r[-1]
        r = np.concatenate(chunks)
        return r[r <= L_max]

    @staticmethod
    def _cumulative(s, rates_seg, t):
        """∫_0^t rate ds for piecewise constant rates on [s_m, s_{m+1})."""
        knots = np.concatenate([[0.0], np.cumsum(rates_seg[:-1] * np.diff(s))])
        m = np.searchsorted(s, t, side="right") - 1
        return knots[m] + rates_seg[m] * (t - s[m]), knots

    def resets(self, i: int, T: float, j0: int | None = None) -> np.ndarray:
        """Reset times in (0, T] (time change of the rate via Λ(t))."""
        s, js = self.environment(i, T, j0)
        lam = self.g.lam[js]
        L_T, knots = self._cumulative(s, lam, np.asarray(T, dtype=float))
        e = self._unit_points(i, float(L_T))
        m = np.searchsorted(knots, e, side="right") - 1
        return s[m] + (e - knots[m]) / lam[m]

    def path(self, i: int, x0: float, times, j0: int | None = None) -> np.ndarray:
        """α(t) on an ascending time grid, exact."""
        times = np.asarray(times, dtype=float)
        T = float(times[-1])
        s, js = self.environment(i, T, j0)
        r = self.resets(i, T, j0)
        K_t, _ = self._cumulative(s, self.g.k[js], times)
        n = np.searchsorted(r, times, side="right")
        last = np.concatenate([[0.0], r])[n]
        K_last, _ = self._cumulative(s, self.g.k[js], last)
        start = np.where(n > 0, self.g.reset_point, x0)
        with np.errstate(over="ignore"):
            return (start + self.g.c) * np.exp(K_t - K_last) - self.g.c

    def environment_path(self, i: int, times, j0: int | None = None) -> np.ndarray:
        """Environment state J_t on a time grid (same stream as `path`)."""
        times = np.asarray(times, dtype=float)
        s, js = self.environment(i, float(times[-1]), j0)
        return js[np.searchsorted(s, times, side="right") - 1]

    def time_integral(self, i, x0, T_check, p=1.0):
        """Not implemented (compute time averages from `path` on a fine grid)."""
        raise NotImplementedError("time integrals for the modulated environment are not implemented yet")


def _run_chunk(job):
    """Worker function of the processes (module level, so that it can be pickled)."""
    sim, task, idx, args = job
    fn = getattr(sim, task)
    return np.stack([fn(int(i), *args) for i in idx])
