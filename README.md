# Digital Twin Assisted Beam Selection with Adaptive Scanning

-Harper Hill
-University of Texas at San Antonio
-Department of Electrical Engineering

This project uses a simulated warehouse and a machine learning model to predict which beams will provide a good signal as receivers and obstacles move. The controller tests the recommended beams, adjusts how many it checks, and falls back to reactive search when recommendations are outdated. Future work could test the controller in a real warehouse and connect it to a working radio network.

The testing uses Sionna RT at 1, 3.5, 12, 28, and 39 GHz, with fixed, pedestrian (3 mph), and automotive (60 mph stress-test) receivers. Each receiver is tested with stationary and moving obstacles.

## Review of included results

Results that have already been generated can be found in  /results_sionna/evaluation_all_bands

| File | Description |
| --- | --- |
| `<band>GHz_resource_tradeoff.png` | Outage versus mean beam measurements at 80 ms observation age. Lower and farther left is better. |
| `<band>GHz_outage_vs_delay.png` | Outage versus environmental observation age. Fixed-budget methods use K=3. |
| `example_test_trajectory.png` | Selected-beam SNR over one held-out walking route with a moving obstacle at 39 GHz. |
| `summary.csv` | Mean results across four test routes for each condition, age, method, and budget. |
| `per_trajectory.csv` | Individual route results behind those averages. |
| `calibration_<band>GHz.json` | Validation-derived prediction margin and recommendation expiration age. |
| `evaluation_config.json` | Evaluation settings and the dataset configuration. |

On the tradeoff plots, fixed methods have points for K=1, 3, and 5 probes. Age-aware AI + fallback has one point because it chooses its own budget. Its position shows the average number of measurements actually used.

## Results

The project tests environmental observation ages of 0, 20, 40, 80, and 160 ms. These describe how old the position and velocity information is when a beam decision is made. Radio measurements taken during that decision are current.

For a walking receiver with a moving obstacle at 80 ms observation age:

| Frequency | Reactive K=3 outage | Adaptive outage | Reduction in total probes |
| --- | ---: | ---: | ---: |
| 1 GHz | 0.00% | 0.00% | 64.3% |
| 3.5 GHz | 0.23% | 0.06% | 60.4% |
| 12 GHz | 1.53% | 0.17% | 45.8% |
| 28 GHz | 16.48% | 14.26% | 19.3% |
| 39 GHz | 20.11% | 18.07% | 2.6% |

At 12 GHz, total measurements fall from 681 to 369 probes per route, including acquisition. At 1 GHz, a simple one-probe baseline also has zero observed outage. At 28 and 39 GHz, much of the remaining outage occurs even when the strongest available beam is selected. Results for the other receiver and obstacle conditions are in the plots and CSVs.

## Metrics and uncertainty

**Outage** is the percentage of scored time when the selected beam has an SNR below 10 dB. Lower values are better.

**Beam loss** is how far the selected beam falls below the strongest available beam, measured in dB. Lower values are better.

**Total probes** counts all beam measurements, including the initial 24-beam sweep. 

**Steady probes per decision** counts the average after the initial sweep. Reading the same measurement again within one decision does not count as another probe.

The **oracle** always selects the strongest beam at each channel sample. If it has an outage, none of the available beams meets the threshold at that moment.

Each reported condition averages four held-out test routes. Methods use the same routes so they can be compared directly. Confidence intervals show how much the route results vary, but four routes provide limited evidence, especially for the short high-speed tests. The 9,000 comparison rows reuse those routes.

## File structure

| File or folder | Purpose |
| --- | --- |
| `requirements.txt` | Dependencies for channel generation and evaluation |
| `requirements-evaluation.txt` | Smaller dependency set for evaluation on saved channels |
| `warehouse_sionna_pilot.py` | Base scene, antenna definitions, and initial propagation checks |
| `check_warehouse_physics.py` | Beam-power calculations and propagation diagnostics |
| `generate_beam_dataset.py` | Final asymmetric warehouse, routes, and saved channels |
| `run_channels.py` | CPU launcher for the dataset generator |
| `evaluate_beam_controllers.py` | Model training, calibration, controller comparisons, CSVs, and plots |
| `check_beam_evaluation.py` | Six automated evaluation software checks |
| Dataset folder | `config.json`, `manifest.json`, and channel `.npz` files in training, validation, and test folders |
| Evaluation results folder | Plots, result CSVs, calibration files, configuration, and trained models |

## First-time setup

Run commands from the repository root. The channel generator was tested on Ubuntu 24.04 with Python 3.12 and uses the LLVM CPU backend.

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
python check_beam_evaluation.py
```

All six software checks should pass. They use artificial test channels to verify the evaluator and are separate from the research results.

If only rerunning evaluation on a complete saved dataset, install `requirements-evaluation.txt` instead of `requirements.txt`. Viewing the included plots and CSVs needs neither installation.

## Generate channels

```bash
python run_channels.py \
  --frequencies 1 3.5 12 28 39 \
  --layout asymmetric \
  --out results_sionna/dataset_all_bands
```

This generates 360 trajectory files with separate training, validation, and test routes. `run_channels.py` selects the CPU backend and one Dr.Jit worker. Generation can take several hours, depending on the CPU. It checkpoints and resumes an interrupted run when the settings and source files are unchanged. Wait for `COMPLETE` before evaluating.

For a single-band run, use `--frequencies 12` and a separate output directory.

### 2. Train and evaluate

```bash
python evaluate_beam_controllers.py \
  --data results_sionna/dataset_all_bands \
  --out results_sionna/evaluation_all_bands
```

This trains one predictor per band, calibrates the adaptive rules on validation routes, and evaluates held-out test routes. It produces the CSVs, plots, calibration files, and trained models. The five-band run reuses test routes and produces 9,000 trajectory/controller comparisons.

A complete supplied dataset can be evaluated directly by setting `--data` to its folder, skipping channel generation. That folder must contain `config.json`, `manifest.json`, and the trajectory `.npz` files. Summary CSVs alone cannot rerun the controllers. Use a new output directory when changing settings or source code so already generated results remain available.
