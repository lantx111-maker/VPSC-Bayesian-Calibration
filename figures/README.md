# Manuscript figures and tables

This folder contains the editable artwork and numerical inputs for the nine numbered figures and the three tables of COMMAT-D-26-05348. Run the examples from this directory. The plots and tables can be rebuilt from the included inputs without a VPSC installation.

| Item | Computation or source |
| --- | --- |
| Fig. 1 | FCC and BCC calibration stresses and held-out plane-strain predictive bands in `datagraph_curves.json`. |
| Fig. 2 | FCC joint posterior masses in `fcc_joint_marginal.csv`, divided by physical bin area before plotting. |
| Fig. 3 | The two BCC reference states in `bcc_matched_stress_density.csv`. The adjacent JSON records the selection rule, indices, number of eligible pairs and input hashes. The source and populations for repeating the selection are in the parent package's `verification/` folder. |
| Fig. 4 | HCP calibration and held-out stresses, basal-axis moment and twin reorientation in `datagraph_curves.json`. |
| Fig. 5 | Twelve HCP parameter means and marginal intervals for stress-only and full observations in `marginal_intervals.csv`. |
| Fig. 6 | Centred log-error risk for all four acquisition strategies across the three materials in `learning_risk_checkpoints.csv`. |
| Fig. 7 | Mechanism discrepancy and channel-level diagnostics from `mechanism_error.csv` and `hcp_channel_coverage.csv`. |
| Fig. 8 | HCP numerical-resolution heatmaps. `hcp_resolution.csv` gives paired posterior means for each path, channel, strain and resolution. Stress shifts use a 3.2 MPa scale. Texture and PTR shifts use 0.05. |
| Fig. 9 | Held-out axial compression at the first noise realisation. `hcp_matched_predictions.csv` and its NPZ provide matched posterior predictions and scale factors. `hcp_generating_responses.npz` supplies the matched generating response. `hcp_mismatched_predictions.csv` includes predictions and the separate generating response at the weaker texture. |
| Table 1 | The case specifications, observation vectors, pilot sizes and added-history budgets are summarized in `case_design.csv`. |
| Table 2 | `final_divergences.csv` contains the 120 final-budget fits. Comparisons match observation and design seed. FCC values are rescaled by 1,000 for printing. The ten-pair HCP comparison uses forward KL. |
| Table 3 | `chain_diagnostics.csv` contains the published fixed-proposal checkpoints and shared startup CPU for the first realisation. Unrounded maximum R-hat and minimum ESS determine which cost ratios are reported. |

## Tables and HCP figures

For Table 1 the check reconstructs the observation counts and history budgets. For Table 2 it calculates the forward and eligible reverse medians, quartiles of paired forward differences, and conditional wins. For Table 3 it checks eligibility and recomputes sampling-only and startup-inclusive CPU per minimum ESS. All are compared directly with the entries in the manuscript's TeX tables. The counts include the two realisation-2 chains below the diagnostic threshold.

```sh
python verify_tables.py
python render_hcp.py build/figures
```

The tables require NumPy. The HCP artwork uses NumPy, Matplotlib and Times New Roman. The submitted artwork was reproduced with Matplotlib 3.11.1 and NumPy 2.5.3. Its typography follows the comp-mech-paper plotting style. The held-out check uses each fit's own generating stress curve and verifies RMSE of 5.53 and 6.45 MPa and coverage of 15/21 and 9/21 for matched and mismatched texture, respectively.

## Editable QtiPlot projects

`qtiplot/projects/Fig01.qti` through `Fig07.qti` contain the editable numerical tables, matrices and graph layers. Open a project in QtiPlot 0.9.8.9 to inspect these directly. For final artwork, the QtiPlot application draws the panel curves and density matrices. Matplotlib supplies print-size axes and legends, and PyMuPDF combines the vector PDFs.

The automated exporter was built on macOS against QtiPlot Open Source 0.9.8.9 and Qt4. The build helper expects a distribution root containing `QtiPlot-OpenSource.app`, `opensource/source/qtiplot-0.9.8.9` and `opensource-intel/packages` with the Qt4 headers and libraries. It also uses the Xcode command-line tools. The example assumes an installed copy of Times New Roman. Use a Python environment with Matplotlib 3.8.4 and NumPy for the artwork command and one with PyMuPDF for the composition command. The reference rebuild used NumPy 2.0.2 for the QtiPlot layout and PyMuPDF 1.26.5 for composition.

```sh
python qtiplot/build_exporter.py "/path/to/QtiPlot-distribution" build/app
python -B qtiplot/artwork.py build/layers build/app/QtiPlot.app/Contents/MacOS/qtiplot-launcher --use-saved-projects
python qtiplot/compose.py build/layers build/figures
```

The exporter checks every curve, band and density matrix against the numerical inputs. The saved-project flag reads the distributed editable projects. Omitting it regenerates and writes those projects under `qtiplot/projects/`.

## Numerical input provenance and visual comparison

The CSV and NPZ inputs used above are included under `inputs/`. To extract them again from the original archived data capsule, supply its root (the directory containing `case_index.json` and `study/`) and an output folder. `extract_inputs.py` names the upstream files, production checkpoints, columns, unit conversions and budget selections used for each item.

```sh
python extract_inputs.py "/path/to/VPSC-Opt_CMS_Data_and_Code" build/extracted
```

The submitted LaTeX source includes the PDF references for the optional rendering comparison. The command below checks page sizes and rasterized RGB values at 144 dpi. Different library versions or fonts can change glyph placement. PDF metadata, including creation dates, is excluded from this comparison.

```sh
python compare_plots.py build/figures "/path/to/manuscript/figures"
```
