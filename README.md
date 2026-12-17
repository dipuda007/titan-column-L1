<div align="center">

# 🔬 Titan column L1: recovering a microscope's hidden optics from camera images

**ML in Microscopy Hackathon 3 · Challenge 2.4 · Level L1 only**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![CPU only](https://img.shields.io/badge/hardware-2%20CPU%20cores-00b894)
![Mean score](https://img.shields.io/badge/mean%20score-0.935-257de0)
![Holdout](https://img.shields.io/badge/holdout%20score-0.901-6a4ce2)
![Images](https://img.shields.io/badge/images%20used-109%20of%203000-f2a600)
![Runtime](https://img.shields.io/badge/runtime-41--83%20min%20of%2090-f47230)
![License](https://img.shields.io/badge/license-Apache--2.0-666666)

**🎬 [Watch the 2-minute video](VIDEO_LINK)** · 📄 [Report (PDF)](REPORT.pdf) · 📝 [Report (web)](SUMMARY.md) · ▶️ [Run it](#%EF%B8%8F-run)

</div>

---

## 🧩 The problem in one picture

A digital twin of a Titan 300 transmission electron microscope hides **18 numbers** in its projection system:

| Element | Hidden parameters |
|---|---|
| 🔵 4 lenses (diffraction, intermediate, projector 1, projector 2) | position **z**, Glaser **half-width**, **gain** |
| 🟠 2 image deflectors (upper, lower) | position **z**, **gain**, coil **rotation** |

We may only turn the knobs (lens excitations, deflector currents) and look at the camera. Every knob moves,
scales or rotates the image of a calibration grating:

![camera images](figures/camera_images.png)

For every parameter the program reports a value, a 1σ uncertainty and an identifiability verdict. **It uses no
machine-learned surrogate:** the program rebuilds the column from the public design and fits it to the images.

---

## 🏆 Results at a glance

> [!TIP]
> **Mean score 0.935** on practice seeds 67–75 under the final rules: 2 CPU cores, 90 min, budget 3000. The public
> design alone scores 0.41. On holdout seeds that we never used for tuning, the score is **0.901**.

![scores per test](figures/scores.png)

| Test (2-core machines, `--time-limit 5400`, budget 3000) | Seeds | Score per seed | Mean |
|---|---|---|---|
| 🟦 **Final code**, GitHub Actions 2-core runners | 67–75 | 0.941 0.936 0.922 0.963 0.945 0.966 0.937 0.894 0.914 | **0.935** |
| 🟪 **Holdout**, never used for tuning (same method) | 101–105 | 0.779 0.948 0.907 0.940 0.929 | **0.901** |
| 🌐 Organisers' HTTP command, latest MLM3 + EDMORE server (release candidate) | 67–69 | 0.937 0.936 0.916 | 0.930 |
| ☁️ Azure, pinned to 2 cores (D4as_v4) | 22 25 51 57 62 64 76 77 78 79 | 0.944 0.899 0.878 0.906 0.958 0.961 0.964 0.914 0.927 0.957 | 0.931 |
| 🐢 Azure, slower 2 vCPU (D2s_v3) | 2 4 6 7 8 12 13 14 15 | 0.795 0.882 0.881 0.782 0.824 0.907 0.930 0.954 0.958 | 0.879 |
| ⛰️ Hard high-magnification seeds, final code | 2 5 10 | 0.854 0.857 0.867 | 0.859 |
| 🧪 Stress: 1 core only / `--time-limit 3600` | 68 71 / 69 73 | 0.936 0.937 / 0.921 0.895 | |

**How we scored these:** we used the organisers' metric (0.6 × accuracy + 0.4 × interval score) and read the truth
only on practice seeds (< 1000), in a separate script. Every run used 109 of the 3000 acquisitions and finished in
time. A slow machine that leaves time for only one refinement round costs a seed 0.06–0.15. That is why the slower
Azure VMs score lower.

### 🎯 Accuracy per parameter class

![accuracy per class](figures/accuracy.png)

| Parameter class | Median error / prior σ | Median reported σ / prior σ | Verdicts (well / coarse / not) | Misses > 2σ |
|---|---|---|---|---|
| lens z | 0.061 | 0.157 | 0 / 47 / 1 | 1 of 48 |
| lens half-width | 0.008 | 0.033 | 🟢 48 / 0 / 0 | 0 of 48 |
| lens gain | 0.022 | 0.070 | 🟢 36 / 12 / 0 | 1 of 48 |
| deflector z | 0.117 | 0.393 | 0 / 16 / 8 | 0 of 24 |
| deflector gain | 0.032 | 0.097 | 🟢 13 / 11 / 0 | 0 of 24 |
| deflector rotation | 0.002 | 0.009 | 🟢 24 / 0 / 0 | 0 of 24 |

The table covers 12 runs of the final code (seeds 67–75 plus the hard seeds 2, 5 and 10).

### ✅ Honest error bars

![calibration](figures/calibration.png)

Only **2 of 216** estimates miss the truth by more than 2σ. 85 % lie within 1σ. So our intervals are honest and
slightly cautious, which the interval score rewards.

### 🗺️ Every parameter, every seed

![per-parameter heatmap](figures/per_parameter.png)

The half-widths, gains and rotations are almost perfect. The positions (z) are the hard part, especially the
deflector positions on the high-magnification seeds 2, 5 and 10.

**Identifiability:**
- In theory, every parameter is well identifiable with our design: the Cramér-Rao bound is below 0.1 prior σ.
- Our solver reaches **well** for the half-widths, gains and rotations.
- It reaches only **coarse** for the six positions. Their actual errors are small, but we keep a systematic floor on
  their σ so that the intervals stay honest.

### ⏱️ Always inside the time limit

![runtime](figures/runtime.png)

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["📷 Experiment<br/>109 settings<br/>1 image each"]:::exp --> B["🔍 Coarse features<br/>FFT lattice, spots,<br/>moments"]:::feat
    B --> C["🌍 Global search<br/>differential evolution<br/>on fast lens models"]:::fit
    C --> D["🎯 Distortion-aware<br/>image fit<br/>14 features per image"]:::feat
    D --> E["📐 Robust global fit<br/>18 parameters<br/>IRLS + Levenberg-Marquardt"]:::fit
    E -->|"re-anchor<br/>until stable"| D
    E --> F["📄 JSON<br/>value ± σ<br/>+ verdict"]:::out
    classDef exp fill:#257de0,stroke:#0e3d7e,color:#fff
    classDef feat fill:#00b894,stroke:#00715a,color:#fff
    classDef fit fill:#6a4ce2,stroke:#3a2a8a,color:#fff
    classDef out fill:#f47230,stroke:#a0441a,color:#fff
```

1. **📐 Forward model from public information only.** The column is rebuilt from `titan_3217_tem.yaml` with the
   emtwin ray tracer. For the same parameters it reproduces the oracle's rays to machine precision.
2. **🌀 Distortion is modelled, not ignored.** The image has a strong third-order pincushion distortion (3.6 % across
   the illuminated disc), so a plain affine analysis would be biased by about 1.5 %. Our image fit renders the
   predicted distortion and fits only small linear corrections.

   ![distortion](figures/distortion.png)
3. **🧪 A designed experiment.** The 109 settings cover:
   - each lens stepped by −30 % … +20 %;
   - lens pairs changed in opposite directions;
   - the deflectors combined with every lens step;
   - illumination tilts.

   The run uses 109 of the 3000 allowed acquisitions, because computing time, not dose, is the limit.
4. **🔁 Secant-consistent refinement.** Re-fitting around the latest estimate with a first-order model makes the lens
   positions creep slowly. We correct each feature to its disc-averaged (secant) form and accelerate convergence with
   Anderson extrapolation.
5. **📏 Honest uncertainties.** σ² = (1.2 σ_fit)² + floor² + σ_fixed-point². The floor is a per-class systematic
   floor, larger if only one round finished. The verdict follows the challenge rule: well if σ < 0.10 prior σ,
   coarse below 0.50, not otherwise.
6. **🛟 Never miss the deadline.**
   - A valid JSON is written at start, then rewritten after every round.
   - A round starts only if it fits in the remaining time, and slow machines get a partial round.
   - A watchdog stops the program at 88 min.

---

## 📦 Install

- **Level:** L1 only. `solve.py` is in the repository root.
- **Environment:** CPU only; tested with Python 3.12 (also 3.14) on Linux (Ubuntu) and Windows.
- **Dependencies:** `requirements.txt` pins the tested scipy and numba. numpy and EDMORE's other dependencies are left
  unpinned on purpose.
- **Offline:** nothing is downloaded during a run, and there are no model weights or data files.

```sh
pip install -r requirements.txt
git clone https://github.com/christophys/MLM3_Challenges     # column-oracle server and client (mlm3)
git clone https://github.com/ben-mengz/EDMORE                # emtwin ray tracer and the public column design
export EDMORE=$PWD/EDMORE                                    # optional, see below
export PYTHONPATH=$PWD/MLM3_Challenges                       # or have mlm3 installed
```

The program finds EDMORE in any of these ways:
- the `EDMORE` environment variable;
- the organisers' locator `mlm3.edmore`;
- an `EDMORE` folder next to the code or in a parent folder;
- EDMORE's packages (`tem_twin3`, `edmore_emtwin`) on the Python path.

It needs EDMORE's `vendor/emtwin` and the public design file `vendor/talos-twin/nexus/titan_3217_tem.yaml`.

## ▶️ Run

Final evaluation, with the organisers' command line unchanged, from the repository root:

```sh
python -m mlm3.column_oracle.server --level L1 --seed <s> --budget 3000 --time-limit 5400 &
python solve.py --level L1 --seed <s> --url http://127.0.0.1:8790 --out L1_<s>.json --team "<team name>"
```

Practice, with the oracle in the same process (seeds below 1000):

```sh
python solve.py --level L1 --seed 67 --local --out L1_67.json --team "<team name>"
```

> [!NOTE]
> - **No environment variables or extra options are needed.** Every setting is built in and printed at start-up.
> - **Cores:** the program uses all cores it is allowed: 2 worker processes on a 2-core machine.
> - **Budget and time:** it takes 109 unbinned images and finishes in 40–85 min on a 2-core machine.

## 🗂️ Files

| File | Role |
|---|---|
| `solve.py` | Entry point with the organisers' command line. It runs the experiment, the rounds and the time management, sets the uncertainties and verdicts, and writes the JSON. |
| `fm.py` | Forward model: the column rebuilt from the public YAML with emtwin. |
| `features.py` | Ray-traced feature predictions (first order and secant) and the distortion-aware image fit. |
| `design.py` | The 109 settings (lens steps, lens pairs, deflectors × lens steps, tilts). |
| `coarse.py` | Robust coarse image features for the first estimate. |
| `init_global.py`, `fastpar.py` | Global first estimate: differential evolution on fast numba lens models. |
| `finepar2.py` | Image fits in parallel worker processes, with deadlines. |
| `robustfit.py`, `globalfit.py` | Robust global least-squares fit of the 18 parameters and its covariance. |
| `solve_draft.py` | Shared helpers. |
| `figures/` | The charts on this page. |

## 📜 Rules compliance

- `solve.py` talks to the column only through the free-lens-control calls `hidden_parameters`, `nominal`, `reset`,
  `set_lens`, `set_deflector` and `acquire`. It never calls `truth()` and never reads the oracle's internal state.
- The forward model is our own, built from emtwin and the public design file. Nothing is imported from the oracle
  module. `--local` only opens the practice column in-process, as the organisers' template does.
- The truth was used only by our separate scoring scripts on practice seeds, and those scripts are not part of this
  submission. Seeds 101–105 were kept as a holdout.

## 📄 License

Apache-2.0, like EDMORE and emtwin, on which this code builds.
