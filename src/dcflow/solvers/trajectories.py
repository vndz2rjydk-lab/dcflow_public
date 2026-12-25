"""Lagrange-Simulation einzelner PDMP-Trajektorien.

Ein Teilchen folgt dem Fluss φ_t und springt mit Rate λ nach α0.
Zwischen den Resets ist die Bahn exakt bekannt. Der Löser zieht nur die
Resetzeiten (Poisson-Prozess mit Rate λ). Er wertet die Bahn auf beliebigen
Zeitgittern aus oder integriert α^p exakt über die Zeit (Birkhoff-Integrale).

Reproduzierbarkeit: Trajektorie i nutzt SeedSequence(seed, spawn_key=(i,)).
Das Ergebnis von Trajektorie i hängt deshalb nicht von der Zahl der Prozesse,
der Aufteilung in Blöcke oder dem Endzeitpunkt T ab (Präfixstabilität).
Gleicher Index i bei verschiedenem x0 heißt gleiche Resetzeiten
(synchrone Kopplung).
"""
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from dcflow.model.generators import DriftResetGenerator

_BLOCK = 1024   # feste Blockgröße, damit der Zufallsstrom präfixstabil ist


class PDMPSimulator:
    """Lagrange-Simulator für DriftResetGenerator (1D).

    Parameters
    ----------
    generator : DriftResetGenerator
        Modell; für exakte Zeitintegrale werden zusätzlich `k` und `sign` benutzt.
    seed : int, default 0
        Wurzel aller Zufallsströme. Trajektorie i nutzt SeedSequence(seed, spawn_key=(i,)).
    n_workers : int, optional
        Zahl der Prozesse für Ensembles. Standard: os.cpu_count().
        Die Ergebnisse hängen nicht davon ab.
    """

    def __init__(self, generator: DriftResetGenerator, seed: int = 0,
                 n_workers: int | None = None):
        self.g = generator
        self.seed = seed
        self.n_workers = n_workers if n_workers is not None else (os.cpu_count() or 1)

    # -- einzelne Trajektorie -------------------------------------------------

    def rng(self, i: int) -> np.random.Generator:
        """Unabhängiger, reproduzierbarer Zufallsgenerator der Trajektorie i."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i,)))

    def resets(self, i: int, T: float) -> np.ndarray:
        """Aufsteigende Resetzeiten von Trajektorie i in (0, T].

        Die Wartezeiten werden in festen Blöcken (1024) gezogen, deshalb sind
        die Resetzeiten präfixstabil: resets(i, T1) ist ein Anfangsstück von
        resets(i, T2) für T1 < T2.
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
        """α(t) von Trajektorie i auf einem aufsteigenden Zeitgitter.

        Parameters
        ----------
        i : int
            Trajektorienindex (bestimmt die Resetzeiten).
        x0 : float
            Startpunkt α(0).
        times : array_like
            Aufsteigende Auswertungszeiten ≥ 0.

        Returns
        -------
        np.ndarray
            α(t) auf `times`, exakt (keine Zeitschrittdiskretisierung).
        """
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")          # Resets ≤ t
        last = np.concatenate([[0.0], r])[n]                  # letzter Reset (0 falls keiner)
        with np.errstate(over="ignore"):
            return np.where(n > 0,
                            self.g.flow(self.g.reset_point, times - last),
                            self.g.flow(x0, times))

    def _segment_integral(self, a, L, p):
        """∫_0^L φ_s(a)^p ds = a^p (e^{s p k L} − 1) / (s p k), exakt.

        Affine Drift (Generator mit Attribut c ≠ 0, z. B. AffineDriftResetGenerator):
        ∫_0^L φ_s(a) ds = (a + c)(e^{kL} − 1)/k − cL, nur für p = 1 (sonst p = 0).
        """
        if p == 0:
            return np.asarray(L, dtype=float)
        c = getattr(self.g, "c", 0.0)
        if c != 0.0:
            if p != 1:
                raise NotImplementedError("affine Drift: exakte Zeitintegrale nur für p = 1")
            k = self.g.k
            with np.errstate(over="ignore", invalid="ignore"):
                return (np.asarray(a, dtype=float) + c) * np.expm1(k * L) / k - c * L
        rate = self.g.sign * p * self.g.k
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(a, dtype=float) ** p * np.expm1(rate * L) / rate

    def time_integral(self, i: int, x0: float, T_check, p: float = 1.0) -> np.ndarray:
        """∫_0^T α_s^p ds exakt für alle T in T_check (aufsteigend).

        Parameters
        ----------
        i : int
            Trajektorienindex.
        x0 : float
            Startpunkt α(0).
        T_check : array_like
            Aufsteigende Endzeiten T.
        p : float, default 1.0
            Exponent der Observablen α^p.

        Returns
        -------
        np.ndarray
            Zeitintegrale, Form (len(T_check),). Geteilt durch T ergibt sich
            das Birkhoff-Mittel (siehe analysis.ergodicity.birkhoff_average).
        """
        T_check = np.asarray(T_check, dtype=float)
        r = self.resets(i, T_check[-1])
        b = np.concatenate([[0.0], r])                        # Segmentanfänge
        a = np.concatenate([[x0], np.full(r.size, self.g.reset_point)])
        full = self._segment_integral(a[:-1], np.diff(b), p)
        cum = np.concatenate([[0.0], np.cumsum(full)])
        j = np.searchsorted(b, T_check, side="right") - 1
        return cum[j] + self._segment_integral(a[j], T_check - b[j], p)

    # -- Ensembles, parallel --------------------------------------------------

    def _map(self, task, n_traj, args):
        """Führt Methode `task` für Trajektorien 0..n_traj−1 aus, in Blöcken über Prozesse verteilt."""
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
        """Feld (n_traj, len(times)) mit α_i(t), parallel über `n_workers` Prozesse.

        Zeile i ist identisch mit path(i, x0, times).
        """
        return self._map("path", n_traj, (x0, np.asarray(times, dtype=float)))

    def ensemble_time_integrals(self, x0: float, T_check, n_traj: int,
                                p: float = 1.0) -> np.ndarray:
        """Feld (n_traj, len(T_check)) mit ∫_0^T α_i^p ds, parallel.

        Zeile i ist identisch mit time_integral(i, x0, T_check, p).
        """
        return self._map("time_integral", n_traj,
                         (x0, np.asarray(T_check, dtype=float), p))


class PlanarPDMPSimulator(PDMPSimulator):
    """Lagrange-Trajektorien für LinearDriftResetGenerator2D (x ∈ R²).

    Gleiche Zufallsströme wie PDMPSimulator (Resetzeiten hängen nur von λ,
    seed und Index ab). Pfade haben Form (n_t, 2), Ensembles (n_traj, n_t, 2).
    """

    def path(self, i: int, x0, times) -> np.ndarray:
        """x(t) von Trajektorie i, Form (len(times), 2). x0 hat Form (2,)."""
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")
        last = np.concatenate([[0.0], r])[n]
        start = np.where((n > 0)[:, None], self.g.reset_point, np.asarray(x0, dtype=float))
        return self.g.flow(start, times - last)

    def _segment_integral(self, a, L):
        """∫_0^L e^{As} a ds = A^{-1}(e^{AL} − I) a, exakt."""
        return np.linalg.solve(self.g.A, (self.g.flow(a, L) - a).T).T

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T x_s ds exakt für alle T in T_check, Form (len(T_check), 2)."""
        T_check = np.asarray(T_check, dtype=float)
        r = self.resets(i, T_check[-1])
        b = np.concatenate([[0.0], r])
        a = np.vstack([np.asarray(x0, dtype=float), np.tile(self.g.reset_point, (r.size, 1))])
        full = self._segment_integral(a[:-1], np.diff(b))
        cum = np.vstack([np.zeros(2), np.cumsum(full, axis=0)])
        j = np.searchsorted(b, T_check, side="right") - 1
        return cum[j] + self._segment_integral(a[j], T_check - b[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Feld (n_traj, len(T_check), 2) mit ∫_0^T x_i ds."""
        return self._map("time_integral", n_traj,
                         (np.asarray(x0, dtype=float), np.asarray(T_check, dtype=float)))


class QuantumJumpSimulator(PDMPSimulator):
    """Quantentrajektorien (Quantensprünge) für QuantumResetGenerator.

    Mit Rate λ wird der Zustand auf φ0 gesetzt (gleiche Resetzeiten wie
    PDMPSimulator), mit Rate 2k<n> geht ein Quant verloren, ψ → aψ/‖aψ‖.
    Dazwischen gilt ψ(s) ∝ e^{(−k+iω)ns} ψ. Das Mittel über Trajektorien ist ρ_t.
    Verlustzeiten kommen aus der exakten Überlebensfunktion Σ|ψ_m|² e^{−2kms}
    (Bisektion), kein Zeitschritt. Ihr Zufallsstrom hat spawn_key (i, 2) und
    verbraucht N Zahlen je Resetzyklus, ist also präfixstabil.

    Ausgegeben werden die Erwartungswerte in der Reihenfolge `OBSERVABLES`:
    Re<a>, Im<a>, <n>, <Π>. Startzustände sind Vektoren der Form (N,).
    """

    OBSERVABLES = ("re_a", "im_a", "n", "parity")
    _PANEL_CHUNK = 2000

    def loss_rng(self, i: int) -> np.random.Generator:
        """Zufallsgenerator der Verlustzeiten von Trajektorie i."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 2)))

    def _loss_times(self, p, u, L):
        """Löst Σ_m p_m e^{−2kms} = u auf [0, L]. Liefert (s, Verlust?), sonst s = L."""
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
        """Sprungfreie Abschnitte von Trajektorie i auf [0, T].

        Returns
        -------
        tuple of np.ndarray
            (start, psi, length) mit Formen (n,), (n, N), (n,), zeitlich geordnet;
            psi ist der normierte Zustand am Abschnittsanfang.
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
        for wave in range(N):                    # höchstens N − 1 Verluste je Zyklus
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
        """Nicht normiertes e^{(−k+iω)ns} ψ; psi (..., N), s (...)."""
        rate = (-self.g.k + 1j * self.g.omega) * np.arange(self.g.dim)
        return psi * np.exp(rate * np.asarray(s)[..., None])

    def _observe(self, psi, s):
        """Erwartungswerte zur Zeit s nach Abschnittsanfang, Form s.shape + (4,)."""
        phi = self._propagate(psi, s)
        m = np.arange(self.g.dim)
        p = np.abs(phi) ** 2
        a = np.sum(phi[..., :-1].conj() * phi[..., 1:] * np.sqrt(m[1:]), axis=-1)
        vals = np.stack([a.real, a.imag, p @ m, p @ (-1.0) ** m], axis=-1)
        return vals / p.sum(axis=-1)[..., None]

    def _segment_integral(self, psi, L):
        """∫_0^L <O>(s) ds je Abschnitt, Form (n, 4).

        12-Punkt-Gauß auf Teilstücken der Länge ≤ 1/max(k, |ω|/3). Die
        Integranden sind analytisch, der Fehler liegt nahe der Rundung.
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
        """Erwartungswerte längs Trajektorie i, Form (len(times), 4). x0: Startvektor ψ."""
        times = np.asarray(times, dtype=float)
        start, psi, _ = self.segments(i, x0, times[-1])
        j = np.searchsorted(start, times, side="right") - 1
        return self._observe(psi[j], times - start[j])

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T <ψ_s|O|ψ_s> ds für alle T in T_check (aufsteigend), Form (n_T, 4)."""
        T_check = np.asarray(T_check, dtype=float)
        start, psi, length = self.segments(i, x0, T_check[-1])
        full = self._segment_integral(psi, length)
        cum = np.vstack([np.zeros(full.shape[1]), np.cumsum(full, axis=0)])
        j = np.searchsorted(start, T_check, side="right") - 1
        return cum[j] + self._segment_integral(psi[j], T_check - start[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Feld (n_traj, len(T_check), 4) der Zeitintegrale, parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float)))


class ProtonSimulator(PDMPSimulator):
    """Quantentrajektorien für ProtonResetGenerator: ein PDMP im Hilbertraum.

    Zwischen den Ereignissen gilt ψ(s) = e^{−iωs} ψ. Mit Rate γ trifft ein
    Impulsstoß ψ → K_± ψ (Vorzeichen je ½), mit Rate λ wird ψ auf φ0 gesetzt
    (gleiche Resetzeiten wie PDMPSimulator). Das Mittel über Trajektorien ist ρ_t.
    Stoßzeiten und Vorzeichen kommen blockweise aus dem Strom spawn_key=(i, 3),
    sind also präfixstabil. Kein Zeitschritt, Zeitintegrale sind exakt.

    Ausgegeben werden die Erwartungswerte von `generator.operators`
    (P_R, Kohärenz 2Re ρ_LR, Anregungsenergie). Startzustände haben Form (N,).
    """

    def kicks(self, i: int, T: float):
        """(Zeiten, Vorzeichen ±1) der Impulsstöße von Trajektorie i in (0, T]."""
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
        """Ereignisfreie Abschnitte: (start, psi am Anfang, length), Formen (n,), (n, N), (n,)."""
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
        """Erwartungswerte zur Zeit s nach Abschnittsanfang, Form (n, 3)."""
        phi = psi * np.exp(-1j * np.outer(s, self.g.omegas))
        return np.einsum("tm,omn,tn->to", phi.conj(), self.g.operators, phi, optimize=True).real

    def _segment_integral(self, psi, L):
        """∫_0^L <O>(s) ds, exakt: Σ ψ_m* O_mn ψ_n ∫e^{i(ω_m−ω_n)s} ds, Form (n, 3)."""
        d = np.subtract.outer(self.g.omegas, self.g.omegas)
        half = 0.5 * L[:, None, None] * d
        F = L[:, None, None] * np.exp(1j * half) * np.sinc(half / np.pi)
        return np.einsum("tm,tmn,omn,tn->to", psi.conj(), F, self.g.operators, psi,
                         optimize=True).real

    def path(self, i: int, x0, times) -> np.ndarray:
        """Erwartungswerte längs Trajektorie i, Form (len(times), 3). x0: Startvektor ψ."""
        times = np.asarray(times, dtype=float)
        start, psi, _ = self.segments(i, x0, times[-1])
        j = np.searchsorted(start, times, side="right") - 1
        return self._observe(psi[j], times - start[j])

    def time_integral(self, i: int, x0, T_check) -> np.ndarray:
        """∫_0^T <ψ_s|O|ψ_s> ds für alle T in T_check (aufsteigend), Form (n_T, 3)."""
        T_check = np.asarray(T_check, dtype=float)
        start, psi, length = self.segments(i, x0, T_check[-1])
        full = self._segment_integral(psi, length)
        cum = np.vstack([np.zeros(full.shape[1]), np.cumsum(full, axis=0)])
        j = np.searchsorted(start, T_check, side="right") - 1
        return cum[j] + self._segment_integral(psi[j], T_check - start[j])

    def ensemble_time_integrals(self, x0, T_check, n_traj: int) -> np.ndarray:
        """Feld (n_traj, len(T_check), 3) der Zeitintegrale, parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float)))


class LogDiffusionSimulator(PDMPSimulator):
    """Lagrange-Trajektorien für LogDiffusionResetGenerator (Diffusion in x = ln α).

    Gleiche Resetzeiten wie PDMPSimulator. Das Brownsche Rauschen kommt aus einem
    eigenen Strom, spawn_key=(i, 1). Gleicher Index und gleiches Zeitgitter heißt
    also gleiche Resets und gleiches Rauschen (synchrone Kopplung).

    Auf dem Gitter sind die Pfade exakt in Verteilung. Präfixstabil sind sie nur
    bei gleichem Gitter, weil jeder Gitterschritt eine Normalvariable verbraucht.
    """

    def log_path(self, i: int, x0: float, times) -> np.ndarray:
        """ln α(t) von Trajektorie i auf einem aufsteigenden Zeitgitter.
        Pro Gitterschritt zählt nur die Zeit s seit dem letzten Reset im Schritt
        (ohne Reset der ganze Schritt): Zuwachs μs + √(2Ds) Z.
 
        Parameters
        ----------
        i : int
            Trajektorienindex (bestimmt Resetzeiten und Rauschen).
        x0 : float
            Startpunkt α(0) > 0, in α und nicht in ln α.
        times : array_like
            Aufsteigende Auswertungszeiten ≥ 0.
        """
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")           # Resets ≤ t
        last = np.concatenate([[0.0], r])[n]
        prev = np.concatenate([[0.0], times[:-1]])
        s = times - np.maximum(prev, last)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 1)))
        C = np.cumsum(self.g.mu * s + np.sqrt(2 * self.g.D * s) * rng.standard_normal(times.size))
        # Summe der Zuwächse ab dem Schritt m, in dem der letzte Reset lag
        m = np.searchsorted(times, last, side="left")
        before = np.concatenate([[0.0], C])[m]
        return np.where(n > 0, self.g.x0 + (C - before), np.log(x0) + C)
 
    def path(self, i: int, x0: float, times) -> np.ndarray:
        """α(t) = exp(log_path) von Trajektorie i."""
        return np.exp(self.log_path(i, x0, times))

    def time_integral(self, i: int, x0: float, T_check, p: float | None = 1.0,
                      dt: float = 0.01) -> np.ndarray:
        """∫_0^T α^p ds, mit p=None ∫_0^T ln α ds, per Trapezregel mit Schritt dt.

        Nicht exakt wie im PDMP: Zwischen den Gitterpunkten ist die Bahn zufällig.

        Raises
        ------
        ValueError
            Falls T_check nicht aus Vielfachen von dt besteht.
        """
        T_check = np.asarray(T_check, dtype=float)
        j = np.rint(T_check / dt).astype(int)
        if not np.allclose(j * dt, T_check, rtol=1e-9, atol=1e-9):
            raise ValueError("T_check muss aus Vielfachen von dt bestehen")
        x = self.log_path(i, x0, dt * np.arange(j[-1] + 1))
        f = x if p is None else np.exp(p * x)
        return np.concatenate([[0.0], np.cumsum(0.5 * dt * (f[1:] + f[:-1]))])[j]
 
    def ensemble_log_paths(self, x0: float, times, n_traj: int) -> np.ndarray:
        """Feld (n_traj, len(times)) mit ln α_i(t), parallel."""
        return self._map("log_path", n_traj, (x0, np.asarray(times, dtype=float)))

    def ensemble_time_integrals(self, x0: float, T_check, n_traj: int,
                                p: float | None = 1.0, dt: float = 0.01) -> np.ndarray:
        """Feld (n_traj, len(T_check)) mit den Zeitintegralen aus time_integral, parallel."""
        return self._map("time_integral", n_traj,
                         (x0, np.asarray(T_check, dtype=float), p, dt))
 

class PlanarDiffusionSimulator(PDMPSimulator):
    """Lagrange-Trajektorien für PlanarDiffusionResetGenerator (x ∈ R², additives Rauschen).

    Gleiche Resetzeiten wie PDMPSimulator und PlanarPDMPSimulator. Rauschen und Streuung beim
    Reset kommen aus dem Strom spawn_key=(i, 4), vier Normalvariablen je Gitterschritt.
    Gleicher Index und gleiches Zeitgitter heißt gleiche Resets und gleiches Rauschen
    (synchrone Kopplung). Auf dem Gitter sind die Pfade exakt in Verteilung, präfixstabil
    nur bei gleichem Gitter.
    """

    def path(self, i: int, x0, times) -> np.ndarray:
        """x(t) von Trajektorie i auf einem aufsteigenden Zeitgitter, Form (len(times), 2)."""
        times = np.asarray(times, dtype=float)
        r = self.resets(i, times[-1])
        n = np.searchsorted(r, times, side="right")           # Resets ≤ t
        last = np.concatenate([[0.0], r])[n]
        prev = np.concatenate([[0.0], times[:-1]])
        fresh = np.diff(np.concatenate([[0], n])) > 0         # Reset in diesem Schritt
        s = times - np.maximum(prev, last)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 4)))
        Z = rng.standard_normal((times.size, 4))
        g = self.g
        factor = np.exp((g.sign * g.k + 1j * g.omega) * s)
        noise = np.sqrt(g.variance(0.0, s)) * (Z[:, 0] + 1j * Z[:, 1])
        start = complex(*g.reset_point) + np.sqrt(g.reset_var) * (Z[:, 2] + 1j * Z[:, 3])
        z, out = complex(*np.asarray(x0, dtype=float)), []
        # Rekursion statt Kumulativsumme: e^{kt} liefe sonst über
        for a, b, c, new in zip(factor.tolist(), noise.tolist(), start.tolist(), fresh.tolist()):
            z = a * (c if new else z) + b
            out.append(z)
        out = np.array(out)
        return np.stack([out.real, out.imag], axis=-1)

    def time_integral(self, i: int, x0, T_check, dt: float = 0.01) -> np.ndarray:
        """∫_0^T x ds per Trapezregel mit Schritt dt, Form (len(T_check), 2).

        Raises
        ------
        ValueError
            Falls T_check nicht aus Vielfachen von dt besteht.
        """
        T_check = np.asarray(T_check, dtype=float)
        j = np.rint(T_check / dt).astype(int)
        if not np.allclose(j * dt, T_check, rtol=1e-9, atol=1e-9):
            raise ValueError("T_check muss aus Vielfachen von dt bestehen")
        x = self.path(i, x0, dt * np.arange(j[-1] + 1))
        steps = np.cumsum(0.5 * dt * (x[1:] + x[:-1]), axis=0)
        return np.vstack([np.zeros(2), steps])[j]

    def ensemble_time_integrals(self, x0, T_check, n_traj: int, dt: float = 0.01) -> np.ndarray:
        """Feld (n_traj, len(T_check), 2) der Zeitintegrale, parallel."""
        return self._map("time_integral", n_traj, (x0, np.asarray(T_check, dtype=float), dt))


class ModulatedPDMPSimulator(PDMPSimulator):
    """Lagrange-Simulator für ModulatedAffineGenerator: Raten (k_j, λ_j) wechseln mit der Umgebung.

    Exakt, ohne Zeitschritt. Die Umgebung J_t (Markov-Kette mit Generator Q) kommt aus dem
    Strom spawn_key=(i, 6): erst eine Gleichverteilte für den Startzustand (aus π, falls
    kein j0 gegeben ist), dann blockweise Haltezeiten und Sprungziele. Die Resets sind die
    Zeitpunkte, an denen die kumulierte Rate Λ(t) = ∫_0^t λ_{J_s} ds die Punkte eines
    Poisson-Prozesses mit Rate 1 überschreitet (Strom spawn_key=(i,), wie bei PDMPSimulator).
    Zwischen den Ereignissen gilt α_t + c = (α_start + c) exp(K(t) − K(t_start)) mit
    K(t) = ∫_0^t k_{J_s} ds.

    Beides ist präfixstabil. Gleicher Index heißt gleiche Umgebung und gleiche Resetzeiten,
    auch bei verschiedenem Startpunkt (synchrone Kopplung).

    Parameters
    ----------
    generator : ModulatedAffineGenerator
        Modell.
    seed : int, default 0
        Wurzel aller Zufallsströme.
    n_workers : int, optional
        Zahl der Prozesse für Ensembles (Ergebnis unabhängig davon).
    """

    def environment(self, i: int, T: float, j0: int | None = None):
        """Wechselzeiten s_0 = 0 < s_1 < … ≤ T und Zustände j_m auf [s_m, s_{m+1}).

        Returns
        -------
        s : np.ndarray
            Wechselzeiten, beginnend mit 0.
        states : np.ndarray of int
            Umgebungszustand ab der jeweiligen Wechselzeit.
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
        """Poisson-Punkte mit Rate 1 in (0, L_max], blockweise (präfixstabil)."""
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
        """∫_0^t rate ds für stückweise konstante Raten auf [s_m, s_{m+1})."""
        knots = np.concatenate([[0.0], np.cumsum(rates_seg[:-1] * np.diff(s))])
        m = np.searchsorted(s, t, side="right") - 1
        return knots[m] + rates_seg[m] * (t - s[m]), knots

    def resets(self, i: int, T: float, j0: int | None = None) -> np.ndarray:
        """Resetzeiten in (0, T] (Zeitwechsel der Rate über Λ(t))."""
        s, js = self.environment(i, T, j0)
        lam = self.g.lam[js]
        L_T, knots = self._cumulative(s, lam, np.asarray(T, dtype=float))
        e = self._unit_points(i, float(L_T))
        m = np.searchsorted(knots, e, side="right") - 1
        return s[m] + (e - knots[m]) / lam[m]

    def path(self, i: int, x0: float, times, j0: int | None = None) -> np.ndarray:
        """α(t) auf einem aufsteigenden Zeitgitter, exakt."""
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
        """Umgebungszustand J_t auf einem Zeitgitter (gleicher Strom wie `path`)."""
        times = np.asarray(times, dtype=float)
        s, js = self.environment(i, float(times[-1]), j0)
        return js[np.searchsorted(s, times, side="right") - 1]

    def time_integral(self, i, x0, T_check, p=1.0):
        """Nicht implementiert (Zeitmittel über `path` auf feinem Gitter bilden)."""
        raise NotImplementedError("Zeitintegrale für die modulierte Umgebung fehlen noch")


def _run_chunk(job):
    """Arbeitsfunktion der Prozesse (modulweit, damit sie picklebar ist)."""
    sim, task, idx, args = job
    fn = getattr(sim, task)
    return np.stack([fn(int(i), *args) for i in idx])
