# VM-MUD (revised): leakage-controlled evaluation, privacy accounting and explanation-gated containment

Code for the revised manuscript "Privacy-Accounted Malware Detection for Cloud Virtual Machines with Calibrated, Explanation-Gated Containment: A Leakage-Controlled Evaluation".

All files sit in one folder. Set `CS_WORKDIR` to a work folder (default: the current folder); downloads go to `$CS_WORKDIR/.cache/data` and `.cache/iot23`, windowed features to `.cache/feat`, and every result to `.cache/res`.

## Data (public)
- IoT-23 flow captures (Parquet mirror `Lystea/IOT23-PARQUET` on Hugging Face; original release doi:10.5281/zenodo.4743746)
- CIC-MalMem-2022 (`bvk/CIC-MalMem-2022` mirror; Canadian Institute for Cybersecurity)
- BETH labelled kernel-event logs (`peytonjoyce/beth-dataset` mirror)

## Run
```
pip install -r requirements.txt
bash run_all.sh
```
Measured on two vCPUs without a GPU, the full pipeline takes about two hours. Run the steps one after another.

## Files
| File | Purpose |
|---|---|
| `prepare_data.py` | downloads and builds 60-s IoT-23 windows and 1-s BETH windows |
| `vmmud_lib.py` | features, loaders, VM-MUD encoder, baselines, metrics, conformal p-values, Kernel SHAP, LIME, deletion AUC |
| `exp_main.py` | nine detectors on device-disjoint, time-forward, random and family-disjoint partitions (10 runs each) |
| `select_encoder.py` | encoder variant chosen on validation MCC only |
| `exp_gate_replay.py` | explanation audit of every test alert and trace-driven containment replay (7 policies, 3 analyst delays) |
| `exp_privacy.py` | DP-SGD (Opacus, RDP) at five budgets, membership-inference attack, original per-feature Laplace noise |
| `exp_he.py` | CKKS (TenSEAL) per-window and slot-packed scoring cost |
| `exp_fl.py` | FedAvg with devices as clients: accuracy against traffic |
| `exp_beth.py` | benign-only training and conformal false-alarm control on unseen BETH hosts |
| `exp_efficiency.py` | latency of every pipeline stage |
| `analyze_main.py`, `analyze_gate.py` | summaries, corrected resampled t-tests with Holm adjustment, Wilcoxon tests, replay tables |
| `collect_values.py` | every number quoted in the manuscript, written to `values.json` |
| `make_figs.py` | result figures (grayscale) |
| `result_*.json`, `result_*.jsonl`, `result_runs_*.csv` | the outputs reported in the paper |

## Notes
- IoT-23 results are scored on windows of captures that contain both classes; pooled scores are reported beside them.
- The persistence policy in the replay was added after inspecting results and is exploratory.
