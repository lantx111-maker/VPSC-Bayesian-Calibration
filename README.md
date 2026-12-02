# Source code for COMMAT-D-26-05348

*Mechanism compensation and loading-history selection in Bayesian calibration of viscoplastic self-consistent polycrystal models*  
Zhiyang Ni and Tianxiang Lan

This archive contains the solver, Bayesian calibration and loading-history selection code, together with the inputs needed to repeat the eleven nominal VPSC histories, the BCC pair selection, and the nine figures and three tables. The posterior samples, acquisition logs and chain checkpoints used by the longer statistical audits are part of the numerical data archive. The paths below are relative to this folder.

| Directory | Contents |
| --- | --- |
| `code/` | Fortran build and nominal replay commands. `native_source_comparison.patch` records the differences among the four VPSC builds. |
| `code/study/` | Frozen VPSC-Opt Python backend, material-specific production drivers, generating decks, analytic controls, test cases and solver source. See the [study guide](code/study/README.md) for entry points, data requirements and control calculations. |
| `verification/` | Numerical checks for the acquisition rules, posteriors, diagnostics and constitutive results. Three BCC arrays are included for repeating the selection in Fig. 3. |
| `figures/` | Editable QtiPlot projects for Figs. 1–7, plotting code for Figs. 8–9, numerical inputs and the printed TeX tables. The [artwork guide](figures/README.md) includes rendering and comparison commands. |
| `SHA256SUMS` | SHA-256 hashes for the files as distributed. |

## Checks using the enclosed files

Run the commands from the extracted archive directory. The numerical checks were exercised with Python 3.12, NumPy 2.5.3 and SciPy 1.18.0. Compilation requires GNU Fortran. Building the editable artwork uses separate, figure-specific environments documented in the artwork guide.

```sh
python -B verification/replay_acquisition_implementation.py code/study
python -B verification/prepare_bcc_matched_states.py verification/example_inputs/bcc results/bcc
python -B figures/verify_tables.py
python -B code/replay_cases.py --compiler gfortran
```

The acquisition check evaluates the implemented scores and the Gaussian-process observation variance. The BCC command enumerates all unordered pairs within the retained 95% posterior mass. In the first noise realisation, 3,928 pairs pass the stress tolerance of 1 MPa on both paths. Maximising the absolute terminal tensile forest-density difference selects source rows 735 and 2369 (zero based). The ratio of the selected densities, B/A, is 1.8943.

The solver replay verifies the original input-deck fingerprints, builds the 512-grain-capacity solver in a temporary directory, runs all eleven histories and compares each stored response array. Pass `--output` with a new directory to keep the build, runs and a JSON report. On the macOS arm64 test host the following compiler flags were needed:

```sh
python -B code/replay_cases.py --compiler gfortran \
  --compiler-flag=--sysroot=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  --compiler-flag=-mmacosx-version-min=13.0
```

To build the default FCC/BCC solver and the three HCP variants together, run `python -B code/build_solvers.py --compiler gfortran` in a fresh copy. The same compiler flags can be passed to this command. `--output` selects another build root.

## Checks using the numerical data archive

Set `STUDY_OUTPUT` to the numerical archive's `study/output` directory. Choose a writable directory for reports.

```sh
mkdir -p results
PRODUCTION="$STUDY_OUTPUT/CMS_Production_20261116"
python -B verification/audit_case_and_chain_tables.py "$STUDY_OUTPUT" results/cases_and_chains.json
python -B verification/audit_posteriors.py "$STUDY_OUTPUT" results/posteriors.json
python -B verification/audit_hcp_contrasts.py --study-output "$STUDY_OUTPUT" --section kl --output results/hcp_kl.json
python -B verification/audit_hcp_contrasts.py --study-output "$STUDY_OUTPUT" --section other --output results/hcp_checks.json
python -B verification/audit_observation_coordinates.py "$STUDY_OUTPUT" > results/observations.json
python -B verification/audit_bcc_fcc_references.py "$PRODUCTION" results/bcc_fcc.json
python -B verification/audit_hcp_observation_effect.py "$PRODUCTION/production/hcp" > results/hcp_observation_effect.json
python -B verification/replay_acquisition_log_branches.py "$PRODUCTION" > results/acquisition_logs.json
python -B verification/replay_hcp_response_coverage.py "$PRODUCTION" > results/hcp_coverage.json
python -B verification/replay_hcp_exploration_rank.py "$PRODUCTION" > results/hcp_rank.json
```

The chain-table audit recomputes diagnostics from checkpoints and the reported cost ratios from the archived CPU totals. Reconstructing the entire startup total from individual requests additionally requires historical logs, including `warmup_conditional_17_da_requests.json.gz`, which are absent from the retained archive. The optional `--section cost` audit requires those logs. Running on a new machine measures new CPU times.

The two-dimensional HCP grid control in Section 3.1 is an outstanding provenance gap. Its grid, chain visits and transition matrix could not be located in the local study records. The reported total variation distances (0.782 and 0.040) and stationarity residual for that grid therefore remain unverified. The separate four-state asymmetric proposal check exercises the acceptance kernel on a different target. The [study guide](code/study/README.md) also identifies the available FCC grid records and the independent posterior reconstruction.

## Source and numerical provenance

The baseline VPSC8 source matches the [Los Alamos National Laboratory upstream revision](https://github.com/lanl/VPSC_code/tree/99ad39b8a869b600bd100238dbb88ae9ec8261cf). Each solver copy retains its license and notices. The Python backend and its VPSC input templates retain their respective notices. The original cached calculations identify several source modules by their complete file contents. Those modules retain the bytes used in the study. The filenames containing dates or numerical variants identify the exact data realisations, proposal distributions and solver settings referenced by the drivers.

The source builds and the eleven generating runs were repeated when preparing this package. All 91 archived arrays matched exactly on the test host. The three tables were checked against their submitted entries. All nine figures were independently rendered and compared against the submitted PDFs at 144 dpi. A complete new run of all campaigns and posterior chains was outside these checks.
