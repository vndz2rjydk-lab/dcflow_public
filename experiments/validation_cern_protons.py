# experiments/validation_cern_protons.py
"""Ensemble comparison: stationary measure μ∞ (sign = +1, Pareto) against proton p_T spectra.

Plan from validation-chat.txt (section 3, tests 1–7). Only the shape of a
single-time distribution is tested, not the dynamics: only r = λ/k is observable (and k·t with
truncation), neither k nor λ separately, neither ergodicity nor coherence.

Part A (always, synthetic): checks the pipeline.
  - Model ensemble: PDMPSimulator with sign = +1 and Dirac start at p0, long time.
    Must pass (Hill estimator hits λ/k, bootstrap p-values uniformly distributed).
  - Negative control: Tsallis sample (n = 7, C = 0.18 GeV, like LHC protons).
    Must fail (Hill index drifts with p0, AD/moments reject).
Part B (with --table, HEPData): binned, corrected spectrum.
  - Pareto (μ∞), Pareto with truncation (μ_t, finite time) and Tsallis via χ²
    with covariance (stat + syst, correlation --syst-corr), AIC comparison on the same
    range, local index r(p_T,min).
Part C (with --tracks): unbinned p_T values of single tracks (one column, .npy/.txt/.csv),
  same tests as part A. Without efficiency correction only as a plausibility check.

Data live in data/validation/cern/ (only tables 5 and 6 below are committed). Example ALICE pp 13 TeV
(HEPData ins1784041, p + p̄ in ten V0M classes, tables 5 and 6, values d²N/(dy dp_T),
"unc. syst." is part of "full syst." and must not be counted additionally):
  python experiments/validation_cern_protons.py --list data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
  python experiments/validation_cern_protons.py \
      --table data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml \
              data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml \
      --column all --syst-label "full syst." --ptmin 3
CMS (ins1608166, ins1123117) only reaches p_T ≈ 1.7 GeV: no tail, only the full range
with a small --ptmin (e.g. 0.8).

Output: results/validation_cern_protons.png, results/validation_cern_protons_summary.txt
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dcflow.model.generators import (
    DriftResetGenerator, stationary_measure, stationary_mean,
)
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis import spectra as sp
from dcflow.analysis.observables import Observables

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "results" / "validation_cern_protons.png"
OUT_TXT = ROOT / "results" / "validation_cern_protons_summary.txt"

R_TRUE, P0 = 1.7, 3.0          # λ/k and threshold (GeV) for part A
N_SYN, N_BOOT = 20_000, 200
PARETO_STARTS = [[1.0], [3.0], [4.5], [6.0], [9.0]]   # against side minima with correlated systematics


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def empty(ax, title, text):
    style(ax, title)
    ax.text(0.5, 0.5, text, ha="center", va="center", color=INK2, fontsize=9,
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


# -- part A: samples ----------------------------------------------------------------

def model_sample(n=N_SYN, r=R_TRUE, p0=P0, seed=11):
    """p_T ensemble of the sign = +1 model at time T = 40/λ (practically stationary)."""
    g = DriftResetGenerator(k=1.0, lam=r, alpha0=p0, sign=+1)
    T = 40.0 / r
    return PDMPSimulator(g, seed=seed).ensemble_paths(p0, [T], n)[:, 0]


def tsallis_sample(n=N_SYN, nn=7.0, C=0.18, p0=P0, seed=12):
    """Inverse transform sampling for dN/dp_T ∝ p_T [1 + (m_T − m)/(nC)]^(−n), p_T ≥ p0."""
    grid = np.geomspace(p0, 1e4, 200_001)
    mt = np.sqrt(grid ** 2 + sp.M_PROTON ** 2)
    f = grid * (1 + (mt - sp.M_PROTON) / (nn * C)) ** (-nn)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(grid))])
    u = np.random.default_rng(seed).uniform(size=n) * cdf[-1]
    return np.interp(u, cdf, grid)


def unbinned_tests(p, p0, label, thresholds):
    """Tests 2–5 and 7 for an unbinned sample."""
    gof = sp.pareto_gof(p, p0, n_boot=N_BOOT)
    alpha = p0 / p[p >= p0]
    # W1 in z = arctan α against μ∞ of the sign = −1 model with α0 = 1, λ/k = r̂
    g = DriftResetGenerator(k=1.0, lam=gof["r"], alpha0=1.0, sign=-1)
    emp = DiracMeasure(alpha, np.full(alpha.size, 1.0 / alpha.size))
    w1 = Observables().wasserstein1(emp, stationary_measure(g, 400))
    mean_ref = stationary_mean(g)
    mean_z = (alpha.mean() - mean_ref) / (alpha.std(ddof=1) / np.sqrt(alpha.size))
    hill = sp.hill_plot(p, thresholds)
    return dict(label=label, gof=gof, w1=w1, mean=alpha.mean(), mean_ref=mean_ref,
                mean_z=mean_z, hill=hill, thresholds=thresholds)


def report_unbinned(res):
    g = res["gof"]
    z = ", ".join(f"{v:+.2f}" for v in g["z"])
    return [f"[{res['label']}]  n = {g['n']},  r̂ = λ/k = {g['r']:.4f} ± {g['se']:.4f}",
            f"  E[α] = {res['mean']:.5f}  against r/(r+1) = {res['mean_ref']:.5f}  (z = {res['mean_z']:+.2f})",
            f"  moments z(q=1..4) = {z}",
            f"  KS = {g['ks']:.4f} (p = {g['p_ks']:.3f}),  AD = {g['ad']:.3f} (p = {g['p_ad']:.3f}),"
            f"  Σz² = {g['moment_chi2']:.2f} (p = {g['p_moment']:.3f})",
            f"  W1(empirical, μ∞) in arctan α = {res['w1']:.2e}",
            ""]


def plot_hill(ax, results, r_true):
    style(ax, "Hill index r(p0): constant only for μ∞")
    for res, c in zip(results, (C1, C2, C3)):
        r, se, _ = res["hill"]
        ax.errorbar(res["thresholds"], r, yerr=se, color=c, marker="o", ms=3, lw=1,
                    capsize=2, label=res["label"])
    if r_true is not None:
        ax.axhline(r_true, **REF, label=f"λ/k = {r_true}")
    ax.set_xscale("log")
    ax.set_xlabel("threshold p0 [GeV]")
    ax.set_ylabel("r̂ = λ/k")
    ax.legend(fontsize=8, frameon=False)


def plot_pp(ax, results):
    style(ax, "P-P plot: F∞(α) = α^r̂ against empirical")
    for res, c in zip(results, (C1, C2, C3)):
        g = res["gof"]
        u = np.sort(res["alpha"] ** g["r"])
        e = (np.arange(1, u.size + 1) - 0.5) / u.size
        ax.plot(e, u - e, color=c, lw=1.2, label=res["label"])
    band = 1.36 / np.sqrt(min(r["gof"]["n"] for r in results))
    ax.axhspan(-band, band, color=INK2, alpha=0.12, lw=0, label="KS 95 % (without refit)")
    ax.axhline(0, **REF)
    ax.set_xlabel("empirical distribution function")
    ax.set_ylabel("F∞ − F_emp")
    ax.legend(fontsize=8, frameon=False)


# -- part B: HEPData ------------------------------------------------------------------

def list_table(path):
    t = sp.load_hepdata_table(path)
    print(f"{path}: x = {t['x_name']}, {t['lo'].size} bins, "
          f"[{np.nanmin(t['lo'])}, {np.nanmax(t['hi'])}]")
    for i, c in enumerate(t["columns"]):
        ok = np.isfinite(c["y"])
        print(f"  column {i}: {c['name']}  ({ok.sum()} values, p_T ∈ "
              f"[{t['lo'][ok].min() if ok.any() else np.nan}, {t['hi'][ok].max() if ok.any() else np.nan}])")
        for k, v in c["qualifiers"].items():
            print(f"      {k}: {v}")
        print(f"      error labels: {', '.join(c['errors']) or '–'}")


def binned_tests(path, column, args):
    """Tests 2, 3, 5, 6 for one column of a HEPData table."""
    t = sp.load_hepdata_table(path, syst_labels=args.syst_label)
    c = t["columns"][column]
    lo, hi, y, st, sy = t["lo"], t["hi"], c["y"], c["stat"], c["syst"]
    if args.invariant:
        y, st, sy = sp.invariant_to_dndpt(lo, hi, y, st, sy)
    ok = np.isfinite(y) & (y > 0) & (lo >= args.ptmin) & (hi <= args.ptmax)
    full = np.isfinite(y) & (y > 0) & (hi <= args.ptmax)
    if ok.sum() < 4:
        raise SystemExit(f"{path}, column {column}: fewer than 4 bins in the tail range")
    label = c["qualifiers"].get("Mutliplicity") or c["qualifiers"].get("Multiplicity") \
        or c["qualifiers"].get("MULTBIN") or f"column {column}"
    out = dict(source=f"{path}, column {column}", label=str(label), name=c["name"],
               qualifiers=c["qualifiers"], lo=lo, hi=hi, y=y,
               err=np.hypot(st, sy), tail=ok, full=full)

    def fits(m):
        cov = sp.spectrum_covariance(st[m], sy[m], args.syst_corr)
        par = sp.fit_binned(lo[m], hi[m], y[m], cov, sp.pareto_shape, [2.0], [(0.05, 30)],
                            starts=PARETO_STARTS)
        r0 = par["theta"][0]
        top = np.log(hi[m].max())
        trunc = sp.fit_binned(lo[m], hi[m], y[m], cov, sp.truncated_pareto_shape,
                              [r0, top + 1.0], [(0.05, 30), (np.log(lo[m].min()) + 1e-3, top + 10)])
        ts = sp.fit_binned(lo[m], hi[m], y[m], cov, sp.tsallis_shape, [7.0, 0.2],
                           [(2.05, 200), (0.01, 3.0)])
        return dict(pareto=par, truncated=trunc, tsallis=ts)

    out["fit_tail"] = fits(ok)
    out["fit_full"] = fits(full)
    # local index: Pareto fit for increasing p_T,min (binned counterpart of the Hill plot)
    edges = np.unique(lo[full])
    scan = []
    for pmin in edges:
        m = full & (lo >= pmin)
        if m.sum() < 4:
            break
        cov = sp.spectrum_covariance(st[m], sy[m], args.syst_corr)
        f = sp.fit_binned(lo[m], hi[m], y[m], cov, sp.pareto_shape, [2.0], [(0.05, 30)],
                            starts=PARETO_STARTS)
        scan.append((pmin, f["theta"][0], f["theta_err"][0], f["p_value"]))
    out["scan"] = np.array(scan).reshape(-1, 4)
    # onset of the power law: from here on the Pareto fit passes permanently (p ≥ 0.05)
    s = out["scan"]
    out["onset"] = sp.power_law_onset(s[:, 0], s[:, 3]) if s.size else np.nan
    j = np.flatnonzero(s[:, 0] == out["onset"]) if s.size else []
    out["r_onset"] = (s[j[0], 1], s[j[0], 2]) if len(j) else (np.nan, np.nan)
    return out


def report_binned(b, args):
    lines = [f"HEPData: {b['source']}: {b['name']}"]
    lines += [f"  {k}: {v}" for k, v in b["qualifiers"].items()]
    lines.append(f"  invariant → dN/dp_T: {args.invariant},  syst correlation ρ = {args.syst_corr},"
                 f"  syst labels: {args.syst_label or 'all'}")
    for key, rng in (("fit_tail", f"p_T ∈ [{args.ptmin}, {args.ptmax}] GeV"),
                     ("fit_full", "full range")):
        lines.append(f"  {rng}:")
        for name, f in b[key].items():
            th = ", ".join(f"{v:.4g} ± {e:.2g}" for v, e in zip(f["theta"], f["theta_err"]))
            lines.append(f"    {name:9s} θ = ({th}),  χ²/ndf = {f['chi2']:.1f}/{f['ndf']}"
                         f"  (p = {f['p_value']:.3g}),  AIC = {f['aic']:.1f}")
        r = b[key]["pareto"]["theta"]
        lines.append(f"    Pareto index of the density p^(−r−1): r = λ/k = {r[0]:.3f}")
    lines.append("  Note: θ(Pareto) = (r,), θ(truncated) = (r, ln p_max),"
                 " θ(Tsallis) = (n, C/GeV); k·t = ln(p_max/p0).")
    lines.append("")
    return lines


def report_classes(bs, args):
    """Test of universality: same r = λ/k in all columns (Fermi's open question)."""
    r = np.array([b["fit_tail"]["pareto"]["theta"][0] for b in bs])
    e = np.array([b["fit_tail"]["pareto"]["theta_err"][0] for b in bs])
    w = 1 / e ** 2
    r_bar = np.sum(w * r) / np.sum(w)
    chi2 = float(np.sum(w * (r - r_bar) ** 2))
    from scipy.stats import chi2 as chi2_dist
    p = float(chi2_dist.sf(chi2, r.size - 1))
    lines = [f"Universality of r = λ/k over {r.size} columns (tail p_T ∈ [{args.ptmin}, {args.ptmax}] GeV):"]
    for b, ri, ei in zip(bs, r, e):
        f = b["fit_tail"]["pareto"]
        lines.append(f"  {b['label']:18s} r = {ri:.3f} ± {ei:.3f}   χ²/ndf = {f['chi2']:.1f}/{f['ndf']}"
                     f"   n_Tsallis = {b['fit_tail']['tsallis']['theta'][0]:.2f}"
                     f"   power-law onset ≥ {b['onset']:.2f} GeV"
                     f" (r there {b['r_onset'][0]:.3f} ± {b['r_onset'][1]:.3f})")
    lines.append(f"  weighted mean r = {r_bar:.3f},  χ²(constant) = {chi2:.1f}/{r.size - 1}"
                 f"  (p = {p:.3g}; depends on the error assumptions, rather too large with 'full syst.')")
    lines.append("  Onset = smallest threshold p_T,min from which the Pareto fit reaches p ≥ 0.05 for this and all"
                 " larger thresholds (same error assumptions as above).")
    lines.append("")
    return lines, r, e


def plot_onset(ax, bs):
    style(ax, "Onset of the power law per column (p ≥ 0.05)")
    x = np.arange(len(bs))
    ax.plot(x, [b["onset"] for b in bs], "s", color=C2, ms=5)
    ax.set_xticks(x, [b["label"].replace("V0M Class ", "") for b in bs], fontsize=8)
    ax.set_ylabel("p_T,min [GeV]")
    ax.set_xlabel("column / multiplicity class")


def plot_classes(ax, bs, r, e):
    style(ax, "r = λ/k per column (tail fit)")
    x = np.arange(len(bs))
    ax.errorbar(x, r, yerr=e, fmt="o", color=C1, ms=4, capsize=2)
    ax.set_xticks(x, [b["label"].replace("V0M Class ", "") for b in bs], fontsize=8)
    ax.set_ylabel("r = λ/k")
    ax.set_xlabel("column / multiplicity class")


def plot_spectrum(ax, b):
    style(ax, f"Spectrum dN/dp_T with fits (tail), {b['label']}")
    lo, hi, y, err = b["lo"], b["hi"], b["y"], b["err"]
    x = 0.5 * (lo + hi)
    m = b["full"]
    ax.errorbar(x[m], y[m], yerr=err[m], xerr=0.5 * (hi - lo)[m], fmt="o", ms=3,
                color=INK, lw=0.8, label="data")
    t = b["tail"]
    for (name, f), c in zip(b["fit_tail"].items(), (C1, C2, C3)):
        ax.plot(x[t], f["model"], color=c, lw=1.4, label=f"{name}  χ²/ndf = {f['chi2']:.0f}/{f['ndf']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p_T [GeV]")
    ax.set_ylabel("dN/dp_T")
    ax.legend(fontsize=8, frameon=False)


def plot_pulls(ax, b):
    style(ax, "Pulls (data − fit)/σ and local index")
    x = 0.5 * (b["lo"] + b["hi"])[b["tail"]]
    for (name, f), c, mk in zip(b["fit_tail"].items(), (C1, C2, C3), "osd"):
        ax.plot(x, f["pulls"], mk, color=c, ms=3.5, label=name)
    ax.axhspan(-1, 1, color=INK2, alpha=0.12, lw=0)
    ax.axhline(0, **REF)
    ax.set_xscale("log")
    ax.set_xlabel("p_T [GeV]")
    ax.set_ylabel("pull")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    if b["scan"].size:
        ax2 = ax.twinx()
        s = b["scan"]
        ax2.errorbar(s[:, 0], s[:, 1], yerr=s[:, 2], color=INK2, marker=".", lw=0.8, capsize=2)
        ax2.set_ylabel("r(p_T,min)", color=INK2)
        ax2.spines["top"].set_visible(False)


# -- main program -------------------------------------------------------------------

def load_tracks(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False).astype(float).ravel()
    return np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None,
                      comments="#", usecols=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", metavar="YAML", help="show the columns of a HEPData table")
    ap.add_argument("--table", metavar="YAML", nargs="+",
                    help="HEPData table(s) (YAML); several with --column all")
    ap.add_argument("--column", default="0",
                    help="dependent variable (column) or 'all' for all columns of all tables")
    ap.add_argument("--syst-label", action="append", metavar="LABEL",
                    help="use only these systematic errors (repeatable; labels via --list)")
    ap.add_argument("--show", type=int, default=0,
                    help="index of the column (in evaluation order) for spectrum and pulls")
    ap.add_argument("--invariant", action="store_true",
                    help="values are 1/(2π p_T) d²N/(dp_T dy)")
    ap.add_argument("--ptmin", type=float, default=3.0, help="start of the tail range [GeV]")
    ap.add_argument("--ptmax", type=float, default=np.inf)
    ap.add_argument("--syst-corr", type=float, default=0.0,
                    help="correlation ρ of the systematic errors between bins")
    ap.add_argument("--tracks", metavar="FILE", help="unbinned p_T values (.npy/.txt/.csv)")
    ap.add_argument("--p0", type=float, default=P0, help="threshold for --tracks [GeV]")
    args = ap.parse_args()

    if args.list:
        list_table(args.list)
        return

    lines = ["Validation: μ∞ (sign = +1, Pareto) against proton p_T spectra", ""]

    # part A
    th = np.geomspace(P0, 4 * P0, 10)
    syn = []
    for p, label in ((model_sample(), "model (PDMP, sign = +1)"),
                     (tsallis_sample(), "control: Tsallis n = 7")):
        res = unbinned_tests(p, P0, label, th)
        res["alpha"] = P0 / p[p >= P0]
        syn.append(res)
        lines += report_unbinned(res)

    # part C
    if args.tracks:
        p = load_tracks(args.tracks)
        res = unbinned_tests(p, args.p0, f"tracks: {Path(args.tracks).name}",
                             np.geomspace(args.p0, 4 * args.p0, 10))
        res["alpha"] = args.p0 / p[p >= args.p0]
        syn.append(res)
        lines += report_unbinned(res)

    # part B
    bs = []
    for path in args.table or []:
        if args.column == "all":
            n_col = len(sp.load_hepdata_table(path)["columns"])
            bs += [binned_tests(path, j, args) for j in range(n_col)]
        else:
            bs.append(binned_tests(path, int(args.column), args))
    for b in bs:
        lines += report_binned(b, args)
    if len(bs) > 1:
        cls_lines, r_cls, e_cls = report_classes(bs, args)
        lines += cls_lines
    if not bs:
        lines.append("No HEPData table given (--table). See docs/experiments.md.")

    fig, axes = plt.subplots(2, 3 if len(bs) > 1 else 2,
                             figsize=(16, 8.5) if len(bs) > 1 else (11, 8.5))
    plot_hill(axes[0, 0], syn, R_TRUE)
    plot_pp(axes[0, 1], syn)
    if bs:
        shown = bs[min(args.show, len(bs) - 1)]
        plot_spectrum(axes[1, 0], shown)
        plot_pulls(axes[1, 1], shown)
    else:
        empty(axes[1, 0], "Spectrum dN/dp_T with fits", "no HEPData table (--table)")
        empty(axes[1, 1], "Pulls and local index", "no HEPData table (--table)")
    if len(bs) > 1:
        plot_classes(axes[0, 2], bs, r_cls, e_cls)
        plot_onset(axes[1, 2], bs)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {OUT_PNG}\n→ {OUT_TXT}")


if __name__ == "__main__":
    main()
