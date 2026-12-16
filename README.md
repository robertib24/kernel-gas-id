# kernel-gas-id

Kernel methods for **gas identification from a metal-oxide (MOX) sensor array**, with a focus on how the models behave as the sensors **drift** over 36 months.

Course project: *Kernel Methods and Nonlinear Classification*. It's an integrated project covering both the mathematics and the implementation.

## The problem

Industrial gas detectors use arrays of cheap MOX sensors. Each sensor responds to several gases, the responses are nonlinear, and they drift with age. We classify **which gas** is present (6 classes) from 128 features (16 sensors × 8 features), using the UCI [*Gas Sensor Array Drift* dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) (10 batches recorded over 36 months, 13,910 samples).

## What is implemented from scratch

| Component | File | Verified by |
|---|---|---|
| RBF / polynomial / linear kernels, vectorized Gram | `src/kgid/kernels.py` | brute-force check; symmetry and PSD eigenvalue test |
| Soft-margin SVM dual solver: **SMO** with second-order working-set selection (Fan et al. 2005) | `src/kgid/smo_svm.py` | decision values, intercept and support set vs `sklearn.svm.SVC`; KKT residual; linear-kernel primal `w` vs sklearn `coef_` |
| One-vs-rest multiclass wrapper (Gram computed once) | `src/kgid/smo_svm.py` | prediction agreement with sklearn |
| **Random Fourier Features** (Bochner) | `src/kgid/rff.py` | Gram error decreases monotonically, ≈ 1/√D |

The comparison methods are a **linear SVM** (sklearn `LinearSVC`) as the linear baseline and **RFF + linear SVM** as an approximate kernel machine.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python data/download.py          # fetches batch1.dat ... batch10.dat into data/raw/
pytest                           # verification suite
```

## Reproducing the experiments

Each experiment changes **one factor**, runs over seeds `0 1 2` and reports mean ± std. Validation data (from the training batches) is used for model selection; the held-out test data is never used for selection.

```bash
python experiments/exp1_bandwidth.py                 # factor: RBF gamma (C fixed)
python experiments/exp2_rff_dimension.py --gamma G   # factor: RFF dimension D (use best gamma from exp1)
python experiments/exp3_drift.py                     # factor: test batch / time since calibration
```

Add `--synthetic` to any script to run it on a synthetic drifting e-nose (for pipeline testing only, not for the report). Outputs (CSV + PNG + JSON metadata) go to `results/<experiment>/`.

| Exp | Question | Main outputs |
|---|---|---|
| 1 | How does the bandwidth control bias/variance and model complexity? | accuracy vs γ, support-vector fraction vs γ, decision regions in 2D PCA |
| 2 | How many random features are needed to match the exact kernel? | Gram error vs D (log-log slope, theory −0.5), accuracy vs D, training time |
| 3 | How fast does each model degrade as sensors drift? | accuracy per later batch for linear / RBF / RFF; per-gas recall vs batch; confusion matrices (early vs late batches) |

Default split for exp 1–2: batches 1–2, stratified 60/20/20 train/val/test. Exp 3: select on an 80/20 split of batches 1–2, refit on all of batches 1–2, test on batches 3–10.

## Live 3D demo

An interactive demo for presenting the project, with one scene per experiment. A small local Python server runs the project's own code: the SMO solver, Random Fourier Features and the three drift models. A WebGL page in the browser draws the results. It needs nothing beyond `requirements.txt`, and no internet connection once the data is downloaded.

```bash
python3 demo/server.py           # Windows: python demo\server.py; opens http://127.0.0.1:8765
```

It runs in any WebGL2 browser (Safari 15+, Chrome, Edge, Firefox). The server uses port 8765 because macOS reserves 5000 for AirPlay; if 8765 is taken it moves to the next free port and prints the address. `--port` picks another start port. Without the UCI files it falls back to the synthetic e-nose, and `--synthetic` forces that.

| Scene | What you see |
|---|---|
| 1 · Kernel landscape (exp 1) | One-vs-rest RBF SVM on the 2D PCA view, drawn as terrain: land is f(x) > 0, the coastline is the decision boundary, thin contours are the ±1 margin, and pins are support vectors (white: 0 < α < C, violet: α = C). Moving γ or C re-solves the dual on the server; *Replay training* animates the real SMO iterates and the KKT gap. |
| 2 · Random features (exp 2) | A 60 × 60 exact RBF Gram matrix (dots) with its random-feature estimate from the first D features (surface, brighter = larger error). *Grow D* takes D from 1 to 4096; the error chart follows the 1/√D line. |
| 3 · Sensor drift (exp 3) | All 13,910 measurements in the 3 most gas-separating directions of batches 1–2 (LDA, display only). Linear, RBF (ours) and RFF models trained on batches 1–2 are replayed over 36 months. Red rings mark wrong predictions; trails follow each gas's median. |

Keys: `1` `2` `3` switch scenes · `space` replay / grow D (again to stop) / play · `←` `→` step through batches · `R` or the *Auto-rotate* switch toggles auto-rotate (off by default when the system asks for reduced motion) · `H` hides the panels · `F` toggles fullscreen. Drag to orbit, right-drag to pan, scroll or pinch to zoom, and double-click to reset the view.

### Running the demo on a Mac

The project needs Python 3.10 or newer. Run `python3 --version` in Terminal to check. If it shows an older version (the `python3` that comes with Apple's developer tools is often 3.9), install a current Python from [python.org](https://www.python.org/downloads/macos/) or with Homebrew (`brew install python`).

1. Set it up once, in Terminal:

   ```bash
   git clone https://github.com/robertib24/kernel-gas-id.git
   cd kernel-gas-id
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python data/download.py      # the UCI data; without it the demo uses the synthetic e-nose
   ```

2. Double-click `demo/run_demo.command` in Finder. A Terminal window opens, starts the server with the `.venv` Python, and opens the demo in your default browser. From Terminal, `./demo/run_demo.command` does the same and passes options on, for example `./demo/run_demo.command --synthetic`.
3. To stop the demo, press Ctrl+C in that Terminal window or close the window.

If something goes wrong:

- **macOS won't open `run_demo.command`** (it "cannot be opened", or "Apple could not verify" it): this happens when the project was downloaded as a ZIP instead of cloned. Run `xattr -d com.apple.quarantine demo/run_demo.command` once in the project folder, or start the demo from Terminal with `.venv/bin/python demo/server.py`. If Terminal says *permission denied*, run `chmod +x demo/run_demo.command`.
- **The download stops with `CERTIFICATE_VERIFY_FAILED`:** Python from python.org has to install its certificates once. Double-click *Install Certificates.command* in the `/Applications/Python 3.x` folder, then run the download again. You can also download the zip from the [UCI page](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) and put `batch1.dat` to `batch10.dat` in `data/raw/`.
- **The top bar says *Synthetic e-nose (UCI data not found)*:** the server found no batch files in `data/raw/`. Run the download from step 1, then restart the demo.

## First results (UCI data, seeds 0 1 2)

- **Exp 1:** validation accuracy peaks at γ = 0.03 (val 0.988, held-out test 0.985 ± 0.006). Smaller γ underfits (0.93 at 1e-4); larger γ overfits (train 1.0, test 0.92 at γ = 1).
- **Exp 2** (γ = 0.03): the log-log slope of the Gram error is **−0.500**, which matches the O(1/√D) rate. RFF reaches the exact SVM's test accuracy (≈0.985) from D ≈ 2048. Because n is small (~1000), the exact SMO fit (~0.1 s) is faster than RFF for D ≥ 1024.
- **Exp 3:** every model scores ~0.99 on validation, so the validation split cannot tell the models apart on drift robustness. Mean accuracy over batches 3–10: linear 0.67, RBF 0.66, RFF 0.70, with large swings across seeds. By batch 10 all three are at 0.35–0.45.
- **Which gases drift worst:** RBF/RFF never predict **toluene** on later batches (recall 0; it is mostly labelled ethanol). 74 of its 79 training samples come from batch 1. Acetaldehyde collapses by batch 10 for every model, and ammonia and acetaldehyde drift toward ethanol in batches 7–10.

## Repository layout

```
src/kgid/        kernels, SMO SVM, RFF, data loading, experiment helpers
experiments/     one script per controlled investigation
demo/            live 3D demo: server.py (JSON API on kgid) + static/ (WebGL front end)
tests/           verification against sklearn / numerical checks
data/            download script (raw data is gitignored)
results/         experiment outputs
report/          derivations, report, slides
```

## Mathematics (report)

1. Soft-margin SVM: primal → Lagrangian → dual, KKT conditions, support-vector characterization, and why only inner products appear (the kernel trick).
2. Random Fourier Features: Bochner's theorem → unbiased estimator of the RBF kernel; concentration gives an O(1/√D) error, which experiment 2 tests directly.

## References

- Vergara et al., *Chemical gas sensor drift compensation using classifier ensembles*, Sensors and Actuators B, 2012 (dataset).
- Gas Sensor Array Drift dataset, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset
- Platt, *Sequential Minimal Optimization*, 1998. Fan, Chen & Lin, *Working set selection using second order information*, JMLR 2005.
- Rahimi & Recht, *Random Features for Large-Scale Kernel Machines*, NeurIPS 2007.

## Status / TODO

- [x] Kernels, SMO SVM, one-vs-rest multiclass, Random Fourier Features
- [x] Verification tests (sklearn agreement, KKT, PSD, RFF 1/√D rate)
- [x] Experiment scripts 1–3, smoke-tested with `--synthetic`
- [x] Download the UCI data and run all three experiments
- [x] Check the batch-file parser on the real files (the UCI archive has a bare label and no `;concentration`; both formats are now parsed and tested)
- [ ] Exp 2: optionally add training time vs number of samples n
- [x] Exp 3: per-gas confusion matrices (which gases drift worst)
- [x] Live 3D demo for the presentation (`demo/`)
- [ ] Report: the two derivations (SVM dual + KKT; RFF via Bochner)
- [ ] Slides

Time budget (~36 h): 7 theory, 10 implementation/verification, 11 experiments, 8 analysis/report/slides.
