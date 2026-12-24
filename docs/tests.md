# Tests

Ausführen mit `pytest -q` (läuft auch in der CI, `.github/workflows/ci.yml`).

## `tests/test_semigroup.py` – Euler-Sicht

| Test | Prüft |
|---|---|
| `test_mass_conserved` | Masse eines Wahrscheinlichkeitsmaßes bleibt 1 |
| `test_mass_relaxes_to_one` | \(M(t) = 1 + (M_0-1)e^{-\lambda t}\) für \(M_0\in\{0.3, 2\}\), Quadratur (1e−12) und MC (0.01) |
| `test_stationary_measure_moments` | Momente \(p=1,2\) des Gauß-Laguerre-Kamms gegen \(E_\infty[\alpha^p]\) |
| `test_stationary_measure_plus_sign` | `sign = +1`: alle Atome \(\ge\alpha_0\) (früherer Vorzeichenfehler) |
| `test_semigroup_property_affine` | Halbfluss \(S(2)=S(1)\circ S(1)\) bei Masse 2.5: Masse und \(\langle\mu,\sin\rangle\) |
| `test_semigroup_property` | Halbfluss für Wahrscheinlichkeitsmaße, MMD < 1e−6 |
| `test_mc_matches_quadrature` | Monte-Carlo-Evolution gegen Quadratur, \(W_1\) < 0.01 |

## `tests/test_ergodicity.py` – Lagrange-Sicht und Analyse

| Test | Prüft |
|---|---|
| `test_resets_prefix_stable_and_reproducible` | Resetzeiten präfixstabil und reproduzierbar |
| `test_path_without_reset_is_pure_flow` | Bahn vor dem ersten Reset ist \(\varphi_t(x_0)\) |
| `test_parallel_equals_serial` | Ergebnis unabhängig von `n_workers` |
| `test_time_integral_matches_quadrature_of_path` | Exakte Zeitintegrale gegen Quadratur der Bahn |
| `test_ensemble_mean_matches_stationary` | Kriterium 1 |
| `test_birkhoff_matches_ensemble` | Kriterium 3 |
| `test_autocorrelation_time` | Kriterium 4: \(\tau_\mathrm{int}\approx 1/(\lambda+k)\) |
| `test_w1_to_cdf_exact_cases` | Punktmaß \(\delta_{\alpha_0}\) gegen \(F_\infty\): \(W_1 = 1/(1+\lambda/k)\); Gleichverteilung gegen sich selbst ≈ 0 |
| `test_coupling_coalesces_at_first_reset` | Gekoppelte Bahnen: \(P(\text{getrennt}) \approx e^{-\lambda t}\) |

## `tests/test_planar.py` – 2D

| Test | Prüft |
|---|---|
| `test_flow_is_damped_rotation` | \(e^{At}\) der Spirale ist gedämpfte Rotation |
| `test_exact_moments_match_laguerre_comb` | \(m_\infty\), \(\Sigma\) gegen Gauß-Laguerre-Kamm |
| `test_autocovariance_and_tau_int_consistent` | \(C(0)=\Sigma\), \(\tau_{\mathrm{int},i}\) gegen numerisches Integral, \(S_{ii}(0) = 4\int_0^\infty C_{ii}\) |
| `test_semigroup_mass_and_mean_in_2d` | `SemiGroupEvolution` in 2D: Masse, Mittel gegen `mean_at`, MC-Form |
| `test_time_integral_matches_quadrature_of_path` | Exakte 2D-Zeitintegrale |
| `test_ensemble_mean_and_parallel` | Ensemble-Mittel und Parallelität in 2D |
| `test_riemann_sphere_and_rff` | Stereographische Projektion und `SphereRFF` |

## `tests/test_planar_diffusion.py` – 2D mit Diffusion

| Test | Prüft |
|---|---|
| `test_covariance_solves_lyapunov_equation` | \(\Sigma_D\) gegen die Lyapunov-Gleichung mit Diffusionsterm |
| `test_comb_matches_exact_moments` | Gauß-Kamm: Masse, Mittel, Kovarianz, \(E[x_t]\) |
| `test_comb_mass_and_semigroup` | \(M(t)\) für \(M_0=2\); Halbfluss |
| `test_density_solves_fokker_planck` | Stationäre Dichte erfüllt die Gleichung (finite Differenzen) |
| `test_wigner_equation_of_damped_oscillator` | \(D=k/4\), \(v_0=\tfrac14\) gegen die Wigner-Funktion aus `LindbladSolver` |
| `test_simulator_small_noise_prefix_parallel` | \(D\to0\) ergibt die PDMP-Bahn; Präfixstabilität, Parallelität |
| `test_simulator_distribution` | Mittel und \(\lvert x\rvert^2\) gegen den Kamm, unabhängig vom Zeitgitter |
| `test_coupling_is_exact_before_reset` | \(P(\text{getrennt})\) und mittlerer Abstand |
| `test_time_average_and_autocorrelation` | Zeitmittel; komplexe Autokorrelation |
| `test_autocovariance_and_tau_int` | \(\tau_{\mathrm{int},i}\) gegen numerisches Integral |
| `test_rff_embedding_of_comb_matches_samples` | Exakte Einbettung des Kamms gegen Stichprobe |
| `test_invalid_input` | Fehlermeldungen |

## `tests/test_log_diffusion.py` – Diffusion und Schrödinger-Form

| Test | Prüft |
|---|---|
| `test_moments_match_quadrature` | Masse, Log-Momente und \(E_\infty[\alpha^q]\) gegen Quadratur von \(p_\infty\), beide Vorzeichen |
| `test_plan_numbers` | Zahlenbeispiel aus `schroedinger.txt` (\(k=1,\lambda=0.5,D=0.1\)) |
| `test_infinite_moments_raise` | `ValueError` bei unendlicher Varianz oder unendlichem Mittel |
| `test_small_D_recovers_pdmp` | \(D=10^{-4}\) trifft die Referenzen aus `model/generators.py` |
| `test_w1_zero_diffusion_closed_form_and_limit` | \(W_1(\mu_D,\mu_0)\) gegen Quadratur; Quotient zu \(2D/(ek)\to1\) |
| `test_fermi_second_order_exponent` | Exponent für \(\mu=3D\): \(-\tfrac12+\sqrt{9/4+\lambda/D}\) |
| `test_potential_oscillator` | \(V(x)\) für \(\mu=-\kappa x\) ist der harmonische Oszillator |
| `test_simulator_parallel_and_shared_resets` | Unabhängig von `n_workers`; gleiche Resetzeiten wie `PDMPSimulator` |
| `test_simulator_prefix_stable_and_small_noise_limit` | Präfixstabil bei gleichem Gitter; \(D\to0\) ergibt die PDMP-Bahn |
| `test_simulator_means` | \(E[\alpha_t]\), \(E[\ln\alpha_t]\) gegen exakt, unabhängig vom Zeitgitter |
| `test_simulator_coupling` | \(P(\text{getrennt})\) und \(E\lvert\alpha_t-\alpha'_t\rvert\) bei synchroner Kopplung |
| `test_time_integral_trapezoid` | Zeitintegrale = Trapezregel auf der Bahn; `ValueError` bei unpassendem `T_check` |
| `test_box_spectrum_second_order` | Eigenwerte im Kasten, Ordnung 2 in \(h\) |
| `test_oscillator_spectrum_second_order` | Eigenwerte \(\lambda+n\kappa\), Ordnung 2; \(E_0=\lambda\) exakt |
| `test_solver_diagonal_is_consistent_with_potential` | Diagonale von \(H\) ist \(2D/h^2+V\) |
| `test_solver_mass_stationary_and_boundary` | Masse, stationäres Mittel, Randverlust im zu kleinen Kasten |
| `test_solver_stationary_density_second_order` | \(p_\infty\) des Lösers, Ordnung 2 in \(h\) |
| `test_p_form_and_psi_form_agree` | \(p=e^\Phi\psi\); \(\lVert\psi\rVert\) gegen `psi_distance_ld` |
| `test_distances_match_exact` | TV und \(W_1\) (in \(\alpha\) und \(\ln\alpha\)) gegen die exakten Formeln |
| `test_solver_guards` | Fehlermeldungen: Gitter zu grob, Quelle bei \(\gamma(x)\), \(\max\lvert\Phi\rvert>300\), Atom bei 0 |

## `tests/test_quantum.py` – Quantenmodell

| Test | Prüft |
|---|---|
| `test_solver_matches_matrix_exponential` | `LindbladSolver` gegen \(e^{Lt}\) mit unabhängig aufgebautem \(L\) |
| `test_q2_state_stays_physical` | Spur, Positivität, Hermitezität bis \(t=60/\lambda\) |
| `test_q5_classical_limit` | Kohärenter Reset gegen Dirac-Kamm, HS-Abstand gegen MMD |
| `test_coherent_reset_covariance_has_vacuum_noise` | Kovarianz = klassisch + \(1/4\) |
| `test_moments_for_every_reset_state` | \(\langle a\rangle,\langle n\rangle,\langle\Pi\rangle\) gegen exakte Formeln |
| `test_q4_quantum_regression` | Korrelation gegen `correlation_q` |
| `test_q6_spectrum` | Eigenwerte von \(L\) |
| `test_q7_trace_distance_and_husimi_w1` | Spurabstand und Husimi-\(W_1\) für \(\Delta=6\) |
| `test_q8_fock_threshold_and_cat` | Schwelle \(\lambda=2k\), Interferenzfaktor, Parität der Katzen |
| `test_wigner_and_husimi` | Gauß-Form für kohärente Zustände, \(W(0)=-2/\pi\) für die ungerade Katze |
| `test_coherent_trajectory_is_classical_path` | Quantentrajektorie = Bahn von `PlanarPDMPSimulator` |
| `test_jump_segments_number_integral_and_prefix` | \(\int\langle n\rangle ds = -\ln S/2k\), Parität ±1, Präfixstabilität |
| `test_q1_q3_trajectories_match_master_equation` | Ensemble- und Zeitmittel gegen exakt, Parallelität |
| `test_invalid_input` | Fehlermeldungen |

## `tests/test_spectra.py` – Ensemble-Vergleich mit Spektren

| Test | Prüft |
|---|---|
| `test_hill_recovers_index` | Hill-Schätzer trifft \(r\), Standardfehler \(r/\sqrt n\) |
| `test_hill_ignores_values_below_threshold` | Schwelle, `hill_plot` |
| `test_moments_match_model_references` | \(r/(r+q)\) = `stationary_moment` (sign = −1, \(\alpha_0=1\)) |
| `test_gof_accepts_pareto_and_rejects_lognormal` | Bootstrap-p-Werte von `pareto_gof` |
| `test_pdmp_plus_ensemble_is_pareto` | PDMP-Ensemble mit sign = +1: \(p_0/p\) folgt `stationary_cdf` |
| `test_binned_pareto_fit_exact` | `fit_binned` auf exakten Binmitteln: \(r\), \(A\), \(\chi^2=0\), Fehler |
| `test_multistart_keeps_lowest_chi2` | Mehrfachstart findet bei \(\rho=0.9\) das globale Minimum |
| `test_power_law_onset` | Einsatzpunkt: dauerhaftes Bestehen, Reihenfolge, NaN-Fälle |
| `test_truncated_pareto_reduces_to_pareto` | Abschneidung bei großem \(p_{\max}\) wirkungslos |
| `test_binned_tsallis_fit_and_pareto_rejection` | Tsallis-Fit trifft \((n, C)\), Pareto wird abgelehnt |
| `test_covariance_limits` | \(\rho=0\) und \(\rho=1\) |
| `test_load_hepdata_table` | YAML-Leser: Binränder, Qualifier, %-Fehler, asymmetrische Fehler, „-“, Auswahl der Fehlerlabels |
