# experiments/plot_circle.py
import numpy as np
import matplotlib.pyplot as plt

from dcflow.model.generators import DriftResetGenerator


def to_circle(alpha):
    """R̂ ≅ S¹: α ↦ θ = 2·arctan(α), ∞ ↦ π."""
    return 2.0 * np.arctan(alpha)


def main(k=1.0, lam=0.5, alpha0=1.0, t_max=12.0):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=+1)
    ts = np.linspace(0.0, t_max, 300)

    alpha_atom = g.flow(alpha0, ts)            # α0·e^{kt}, Atom wandert nach ∞
    theta = to_circle(alpha_atom)
    mass = np.exp(-lam * ts)                   # Atommasse

    fig = plt.figure(figsize=(12, 5.5))
    fig.suptitle(f"Atome auf R̂ ≅ S¹  (sign=+1, λ={lam}, k={k})", fontsize=12)

    # Links: Zylinder, Zeit als Höhe
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    phi = np.linspace(0, 2 * np.pi, 200)
    for z in (0.0, t_max):
        ax1.plot(np.cos(phi), np.sin(phi), z, color="0.7", lw=0.8)
    ax1.plot(np.cos(theta), np.sin(theta), ts, color="0.4", lw=1)
    sc = ax1.scatter(np.cos(theta), np.sin(theta), ts,
                     c=mass, s=10 + 120 * mass, cmap="magma", vmin=0, vmax=1)
    ax1.scatter([-1], [0], [t_max], marker="*", s=120, color="C0",
                label="δ∞ (θ=π)")
    ax1.set_xlabel("cos θ")
    ax1.set_ylabel("sin θ")
    ax1.set_zlabel("t")
    ax1.set_title("Atomtrajektorie auf dem Kreis")
    ax1.view_init(elev=22, azim=-60)
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    fig.colorbar(sc, ax=ax1, shrink=0.5, pad=0.1, label="Atommasse")

    # Rechts: Winkel gegen Zeit, Grenzwert als Asymptote
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(ts, theta, color="C1", lw=2, label="θ(t) des Atoms")
    ax2.axhline(np.pi, ls="--", color="0.5", label="θ = π  (∞)")
    ax2.set_xlabel("t")
    ax2.set_ylabel("θ")
    ax2.set_title("Atom nähert sich ∞")
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig("results/circle.png", dpi=200)


if __name__ == "__main__":
    main()
