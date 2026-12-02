# Calibration source and numerical checks

The case files specify the constitutive parameters, bounds, texture, loading histories and observation model for the FCC, BCC and HCP calculations. Each of the 11 nominal histories in `generating_inputs` has a native input deck. The SHA-256 values for its four files are in `generating_inputs/input_hashes.json`. Use the parent directory’s `replay_cases.py` for the native comparison with archived responses.

## Checks that run directly

Run these commands from this directory in Python 3.11 or later with NumPy, SciPy and pytest. The results below were checked with Python 3.12 on macOS.

```sh
p=output/CMS_Production_20261116
export PYTHONPATH="$PWD/VPSC-GUI-main/src:$PWD/$p/reproducibility:$PWD/$p/production/hcp"
python -m pytest -q -p no:cacheprovider tests "$p/reproducibility/tests" "$p/production"
python "$p/manuscript/reproducibility/verify_analytic.py" --output "$(mktemp -d)"
python tests/test_asymmetric_four_state.py
```

The analytical script checks linear Gaussian conditioning, projected information, a two-mode posterior, centred risk and a four-state delayed-acceptance kernel with a symmetric proposal. Its `--output` directory receives the numerical results and table fragments. The test suite includes the archived three-state asymmetric proposal test. The separate four-state asymmetric test was added for this release. It uses the archived four-state target and surrogate with the explicit asymmetric proposal matrix in the test. The maximum detailed-balance residual was 1.04 × 10⁻¹⁷. The stationarity residual was zero at the tested precision.

## Experimental programs

Paths below are relative to `output/CMS_Production_20261116`, except where noted. The native programs and drivers write caches, observations or chain outputs into the working study. Use a separate working copy for production runs.

| Calculation | Entry points and required inputs |
| --- | --- |
| Native response and calibration | `VPSC-GUI-main/src/vpsc_opt` under this directory contains the VPSC adapter, material definitions and templates, GP blocks, likelihood, observation covariance, design criteria, diagnostics and sampling kernels. `reproducibility/production_common.py` implements shared native targets, importance sampling, history selection and corrected chains. |
| FCC | `production/fcc/run_fcc.py` defines the three-parameter target, observation seeds, continuous reference and paired designs. `build_gp_q.py` and `run_final_protocol.py` construct the retained proposal and run the reported corrected chains from observations, the fitted design and proposal. |
| BCC | `production/bcc/bcc_case.py` prepares native inputs and sensitivity/pilot runs. `run_bcc.py` implements the reference and paired designs. `final_sampling_bcc.py` implements the retained GP-based proposal and original-likelihood chain comparison. |
| HCP | `production/hcp/prepare_hcp.py` generates observations, covariance blocks and pilots. `production_hcp.py` and `run_hcp_controls.py` implement the reference and design calculations. `run_hcp_direction_sampling.py` runs the fixed-proposal comparison from the sealed proposal, observation, GP and direction files. |
| Texture mismatch | `output/CMS_HCP_Supplement_20261120/kappa20_is` under this directory contains native likelihood evaluation, proposal training, importance reweighting and posterior verification. Loading or training the normalizing-flow proposal imports JAX. Evaluation also needs the archived proposal parameters and historical reference inputs. |

The nine production `case.json` files cover both noise realisations, the stress-only and full HCP comparisons and the κ = 20 mismatch. The FCC fixed-slope benchmark has a separate `manuscript/benchmarks/fcc/analysis_case.json`. The two observation seeds are 20261116 and 20261117.

The FCC and BCC drivers resolve the full-capacity executable relative to the study tree. HCP uses the local capacity-512 executable with 0.50 and 0.75 stress-mixing variants for qualifying numerical failures. A historical HCP `native_protocol.json`, if present, overrides the executable location. HCP failure indices and native receipts can also store workstation-specific paths. Start with fresh local caches for native generation. A new compiler or an edit to any of the six fingerprinted adapter files or three templates can change the native cache keys. The archived snapshot named in `production/hcp/gp_snapshot.json` and the fingerprinted inference modules retain their recorded bytes.

## Checks using the numerical evidence archive

The three production drivers expose their stages with `--help`. Their final stages expect prior stage outputs. The numerical evidence archive supplies observations, GP fits, reference populations, proposal parameters, retained chains and cost records. Some cost replays additionally need timing receipts. The compact evidence archive contains retained chains and frozen sampling parameters, but omits some production-stage inputs. For example, the FCC final driver also reads its training and GP proposal summary files. The HCP direction driver verifies the original protocol seal and reads its direction array before it opens a retained chain. Those intermediate files require regeneration or recovery from the production workspace for a direct restart. Historical CPU values depend on the original machine.

For the two-parameter FCC comparison, pass the archived benchmark directory containing `analysis_case.json`, `native_library.npz` and `reference_posteriors.npz` to the following command.

```sh
python verify_fcc_grid.py /path/to/evidence/study/output/CMS_Production_20261116/manuscript/benchmarks/fcc
```

This new check reads the native responses for all 625 points, reconstructs the seeded observations and Gaussian likelihood, applies the recorded quadrature weights, and compares every posterior mass with the archived values. It gives a correlation of −0.7755380676. The largest absolute difference in posterior mass was 1.75 × 10⁻¹⁵. The original grid-generation driver has not been identified in the evidence archive. The three-parameter comparison with the same observations is implemented in `reproducibility/audit_fcc_dimension_comparison.py`.

The separate two-parameter HCP grid control in the manuscript reports total variation distances of 0.782 and 0.040. Its original grid evaluation, chain or frequency records, transition matrix and run script have not been located in the local evidence archive. The 12-parameter HCP runs and the four-state tests above use different targets.

The release introduces the fixed-slope FCC check and the four-state asymmetric test. In the archived analytical script it also adds an output-directory argument and shortens the description. One scheduling comment in the FCC driver was shortened. The numerical checks cover the same calibration formulas, proposal densities and retained results.
