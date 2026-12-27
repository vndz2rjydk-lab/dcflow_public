# Tests

Run with `pytest -q` (also runs in CI, `.github/workflows/ci.yml`).

## `tests/test_semigroup.py` – Euler view

| Test | Checks |
|---|---|
| `test_mass_conserved` | The mass of a probability measure stays 1 |
| `test_mass_relaxes_to_one` | \(M(t) = 1 + (M_0-1)e^{-\lambda t}\) for \(M_0\in\{0.3, 2\}\), quadrature (1e−12) and MC (0.01) |
| `test_stationary_measure_moments` | Moments \(p=1,2\) of the Gauss–Laguerre comb against \(E_\infty[\alpha^p]\) |
| `test_stationary_measure_plus_sign` | `sign = +1`: all atoms \(\ge\alpha_0\) (former sign bug) |
| `test_semigroup_property_affine` | Semiflow \(S(2)=S(1)\circ S(1)\) at mass 2.5: mass and \(\langle\mu,\sin\rangle\) |
| `test_semigroup_property` | Semiflow for probability measures, MMD < 1e−6 |
| `test_mc_matches_quadrature` | Monte Carlo evolution against quadrature, \(W_1\) < 0.01 |

## `tests/test_ergodicity.py` – Lagrange view and analysis

| Test | Checks |
|---|---|
| `test_resets_prefix_stable_and_reproducible` | Reset times are prefix-stable and reproducible |
| `test_path_without_reset_is_pure_flow` | The path before the first reset is \(\varphi_t(x_0)\) |
| `test_parallel_equals_serial` | Result independent of `n_workers` |
| `test_time_integral_matches_quadrature_of_path` | Exact time integrals against quadrature of the path |
| `test_ensemble_mean_matches_stationary` | Criterion 1 |
| `test_birkhoff_matches_ensemble` | Criterion 3 |
| `test_autocorrelation_time` | Criterion 4: \(\tau_\mathrm{int}\approx 1/(\lambda+k)\) |
| `test_w1_to_cdf_exact_cases` | Point mass \(\delta_{\alpha_0}\) against \(F_\infty\): \(W_1 = 1/(1+\lambda/k)\); uniform distribution against itself ≈ 0 |
| `test_coupling_coalesces_at_first_reset` | Coupled paths: \(P(\text{not merged}) \approx e^{-\lambda t}\) |

## `tests/test_planar.py` – 2D

| Test | Checks |
|---|---|
| `test_flow_is_damped_rotation` | \(e^{At}\) of the spiral is a damped rotation |
| `test_exact_moments_match_laguerre_comb` | \(m_\infty\), \(\Sigma\) against the Gauss–Laguerre comb |
| `test_autocovariance_and_tau_int_consistent` | \(C(0)=\Sigma\), \(\tau_{\mathrm{int},i}\) against a numerical integral, \(S_{ii}(0) = 4\int_0^\infty C_{ii}\) |
| `test_semigroup_mass_and_mean_in_2d` | `SemiGroupEvolution` in 2D: mass, mean against `mean_at`, MC form |
| `test_time_integral_matches_quadrature_of_path` | Exact 2D time integrals |
| `test_ensemble_mean_and_parallel` | Ensemble mean and parallelism in 2D |
| `test_riemann_sphere_and_rff` | Stereographic projection and `SphereRFF` |

## `tests/test_planar_diffusion.py` – 2D with diffusion

| Test | Checks |
|---|---|
| `test_covariance_solves_lyapunov_equation` | \(\Sigma_D\) against the Lyapunov equation with diffusion term |
| `test_comb_matches_exact_moments` | Gaussian comb: mass, mean, covariance, \(E[x_t]\) |
| `test_comb_mass_and_semigroup` | \(M(t)\) for \(M_0=2\); semiflow |
| `test_density_solves_fokker_planck` | The stationary density satisfies the equation (finite differences) |
| `test_wigner_equation_of_damped_oscillator` | \(D=k/4\), \(v_0=\tfrac14\) against the Wigner function from `LindbladSolver` |
| `test_simulator_small_noise_prefix_parallel` | \(D\to0\) gives the PDMP path; prefix stability, parallelism |
| `test_simulator_distribution` | Mean and \(\lvert x\rvert^2\) against the comb, independent of the time grid |
| `test_coupling_is_exact_before_reset` | \(P(\text{not merged})\) and mean distance |
| `test_time_average_and_autocorrelation` | Time average; complex autocorrelation |
| `test_autocovariance_and_tau_int` | \(\tau_{\mathrm{int},i}\) against a numerical integral |
| `test_rff_embedding_of_comb_matches_samples` | Exact embedding of the comb against a sample |
| `test_invalid_input` | Error messages |

## `tests/test_log_diffusion.py` – Diffusion and Schrödinger form

| Test | Checks |
|---|---|
| `test_moments_match_quadrature` | Mass, log moments and \(E_\infty[\alpha^q]\) against quadrature of \(p_\infty\), both signs |
| `test_plan_numbers` | Numerical example from `schroedinger.txt` (\(k=1,\lambda=0.5,D=0.1\)) |
| `test_infinite_moments_raise` | `ValueError` for infinite variance or infinite mean |
| `test_small_D_recovers_pdmp` | \(D=10^{-4}\) matches the references from `model/generators.py` |
| `test_w1_zero_diffusion_closed_form_and_limit` | \(W_1(\mu_D,\mu_0)\) against quadrature; ratio to \(2D/(ek)\to1\) |
| `test_fermi_second_order_exponent` | Exponent for \(\mu=3D\): \(-\tfrac12+\sqrt{9/4+\lambda/D}\) |
| `test_potential_oscillator` | \(V(x)\) for \(\mu=-\kappa x\) is the harmonic oscillator |
| `test_simulator_parallel_and_shared_resets` | Independent of `n_workers`; same reset times as `PDMPSimulator` |
| `test_simulator_prefix_stable_and_small_noise_limit` | Prefix-stable for the same grid; \(D\to0\) gives the PDMP path |
| `test_simulator_means` | \(E[\alpha_t]\), \(E[\ln\alpha_t]\) against exact, independent of the time grid |
| `test_simulator_coupling` | \(P(\text{not merged})\) and \(E\lvert\alpha_t-\alpha'_t\rvert\) under synchronous coupling |
| `test_time_integral_trapezoid` | Time integrals = trapezoidal rule on the path; `ValueError` for an unsuitable `T_check` |
| `test_box_spectrum_second_order` | Eigenvalues in the box, second order in \(h\) |
| `test_oscillator_spectrum_second_order` | Eigenvalues \(\lambda+n\kappa\), second order; \(E_0=\lambda\) exact |
| `test_solver_diagonal_is_consistent_with_potential` | The diagonal of \(H\) is \(2D/h^2+V\) |
| `test_solver_mass_stationary_and_boundary` | Mass, stationary mean, boundary loss in a box that is too small |
| `test_solver_stationary_density_second_order` | \(p_\infty\) of the solver, second order in \(h\) |
| `test_p_form_and_psi_form_agree` | \(p=e^\Phi\psi\); \(\lVert\psi\rVert\) against `psi_distance_ld` |
| `test_distances_match_exact` | TV and \(W_1\) (in \(\alpha\) and \(\ln\alpha\)) against the exact formulas |
| `test_solver_guards` | Error messages: grid too coarse, source with \(\gamma(x)\), \(\max\lvert\Phi\rvert>300\), atom at 0 |

## `tests/test_quantum.py` – Quantum model

| Test | Checks |
|---|---|
| `test_solver_matches_matrix_exponential` | `LindbladSolver` against \(e^{Lt}\) with an independently built \(L\) |
| `test_q2_state_stays_physical` | Trace, positivity, Hermiticity up to \(t=60/\lambda\) |
| `test_q5_classical_limit` | Coherent reset against the Dirac comb, HS distance against MMD |
| `test_coherent_reset_covariance_has_vacuum_noise` | Covariance = classical + \(1/4\) |
| `test_moments_for_every_reset_state` | \(\langle a\rangle,\langle n\rangle,\langle\Pi\rangle\) against exact formulas |
| `test_q4_quantum_regression` | Correlation against `correlation_q` |
| `test_q6_spectrum` | Eigenvalues of \(L\) |
| `test_q7_trace_distance_and_husimi_w1` | Trace distance and Husimi \(W_1\) for \(\Delta=6\) |
| `test_q8_fock_threshold_and_cat` | Threshold \(\lambda=2k\), interference factor, parity of the cats |
| `test_wigner_and_husimi` | Gaussian shape for coherent states, \(W(0)=-2/\pi\) for the odd cat |
| `test_coherent_trajectory_is_classical_path` | Quantum trajectory = path of `PlanarPDMPSimulator` |
| `test_jump_segments_number_integral_and_prefix` | \(\int\langle n\rangle ds = -\ln S/2k\), parity ±1, prefix stability |
| `test_q1_q3_trajectories_match_master_equation` | Ensemble and time averages against exact, parallelism |
| `test_invalid_input` | Error messages |

## `tests/test_spectra.py` – Ensemble comparison with spectra

| Test | Checks |
|---|---|
| `test_hill_recovers_index` | The Hill estimator recovers \(r\), standard error \(r/\sqrt n\) |
| `test_hill_ignores_values_below_threshold` | Threshold, `hill_plot` |
| `test_moments_match_model_references` | \(r/(r+q)\) = `stationary_moment` (sign = −1, \(\alpha_0=1\)) |
| `test_gof_accepts_pareto_and_rejects_lognormal` | Bootstrap p-values of `pareto_gof` |
| `test_pdmp_plus_ensemble_is_pareto` | PDMP ensemble with sign = +1: \(p_0/p\) follows `stationary_cdf` |
| `test_binned_pareto_fit_exact` | `fit_binned` on exact bin averages: \(r\), \(A\), \(\chi^2=0\), errors |
| `test_multistart_keeps_lowest_chi2` | Multistart finds the global minimum at \(\rho=0.9\) |
| `test_power_law_onset` | Onset point: persistent agreement, ordering, NaN cases |
| `test_truncated_pareto_reduces_to_pareto` | Truncation has no effect for large \(p_{\max}\) |
| `test_binned_tsallis_fit_and_pareto_rejection` | The Tsallis fit recovers \((n, C)\), Pareto is rejected |
| `test_covariance_limits` | \(\rho=0\) and \(\rho=1\) |
| `test_load_hepdata_table` | YAML reader: bin edges, qualifiers, % errors, asymmetric errors, "-", choice of error labels |

## `tests/test_tsallis.py` – Affine drift and Markov-modulated rates

| Test | Checks |
|---|---|
| `test_flow_semiflow_and_conjugation` | Flow \((x+c)e^{kt}-c\), semiflow, conjugation to the Pareto model |
| `test_c_zero_is_pareto` | \(c=0\) reproduces `DriftResetGenerator` with `sign = +1` |
| `test_comb_is_shifted_pareto_comb` | The comb of \(\mu_\infty\) is the Pareto comb shifted by \(-c\) |
| `test_density_normalized_and_tsallis_form` | The density integrates to 1 and has the q-exponential form |
| `test_moments_comb_and_duhamel` | Moments of the Gauss–Laguerre comb and of the Duhamel solution against exact |
| `test_pdmp_ensemble_affine` | PDMP ensemble against the exact distribution (KS) |
| `test_affine_time_integral` | Exact time integrals with affine drift |
| `test_single_state_reduces_to_affine` | A one-state environment reduces to the affine model |
| `test_modulated_density_consistent` | Regime densities integrate to \(\pi_j\) |
| `test_modulated_generator_annihilates_stationary_measure` | \(\langle\mu_\infty, Af\rangle = 0\) |
| `test_modulated_moments_comb` | Moments of the modulated comb against exact |
| `test_switching_limits` | Slow switching → superstatistics, fast switching → averaged index |
| `test_modulated_simulator_coupling_and_prefix` | `ModulatedPDMPSimulator`: coupling, prefix stability |
| `test_modulated_ensemble_matches_exact` | Ensemble against \(P(\alpha>a)=\pi e^{uB}\mathbf 1\) |
| `test_local_index` | `local_index` of a pure power law and of a Tsallis form |
| `test_environment_fraction` | The time fraction in each regime matches \(\pi\) |
