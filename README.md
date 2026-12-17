# Titan column L1: recovering the projection system from camera images

Our entry for **Challenge 2.4, level L1** of the ML in Microscopy Hackathon 3. The program estimates the 18 hidden
parameters of the Titan 300 projection system:
- for each of the diffraction, intermediate, projector 1 and projector 2 lenses: position, Glaser half-width and gain;
- for each of the upper and lower image deflectors: position, gain and coil rotation.

Each estimate comes with a 1σ uncertainty and an identifiability verdict. The method is a physics model fitted to
image data; no machine-learned surrogate is involved. A summary of the method and results is in
[SUMMARY.md](SUMMARY.md).

## Install

CPU only. Tested with Python 3.12 and 3.14, numpy 2.5.2, scipy 1.18.1 and numba 0.68.1, on Linux (Ubuntu)
and Windows.

```sh
pip install -r requirements.txt
git clone https://github.com/christophys/MLM3_Challenges     # column-oracle server and client (mlm3)
git clone https://github.com/ben-mengz/EDMORE                # emtwin ray tracer and the public column design
export EDMORE=$PWD/EDMORE                                    # or keep EDMORE in a parent folder of this one
export PYTHONPATH=$PWD/MLM3_Challenges                       # or keep MLM3_Challenges in a parent folder
```

`solve.py` imports the other `.py` files in this folder, so run it from here. It needs EDMORE's `vendor/emtwin`
and the public design file `vendor/talos-twin/nexus/titan_3217_tem.yaml`.

## Run

Final evaluation, with the organisers' command line unchanged:

```sh
python -m mlm3.column_oracle.server --level L1 --seed <s> --budget 3000 --time-limit 5400 &
python solve.py --level L1 --seed <s> --url http://127.0.0.1:8790 --out L1_<s>.json --team "<team name>"
```

Practice, with the oracle in the same process, scored against the truth (seeds below 1000):

```sh
python solve.py --level L1 --seed 67 --local --out L1_67.json --team "<team name>"
python -m mlm3.column_oracle.score L1_67.json
```

What to expect:
- **Resources:** the program uses all CPU cores it is allowed (2 worker processes on a 2-core machine). It takes
  109 unbinned images, so 109 of the 3000 full acquisitions. It finishes in 40–80 min on a 2-core cloud runner.
- **Built-in settings:** every setting is built in. No environment variable or extra option is needed; the
  settings are printed at start-up.
- **Safety:**
  - A valid submission (the public design with prior uncertainties) is written first.
  - The file is rewritten after the first estimate and after every refinement round, atomically.
  - Each refinement round starts only if it fits in the remaining time. On a slow machine the second round runs on
    as many settings as time allows.
  - A watchdog stops the program 2 minutes before the 1.5 h limit and keeps the last estimate written. All worker
    processes are stopped on exit.

## Results

Practice seeds (truth used only to score), 2-core GitHub Actions runners, the final evaluation's time limit and
budget. Scores use the organisers' score (0.6 × accuracy + 0.4 × interval score); the public design scores about
0.41.

| Test (2-core machines, `--time-limit 5400`, budget 3000) | Seeds | Score per seed | Mean |
|---|---|---|---|
| Final algorithm, GitHub Actions 2-core runners | 67–75 | 0.942 0.936 0.915 0.963 0.948 0.967 0.941 0.880 0.914 | **0.934** |
| Holdout, never used for tuning | 101–105 | 0.779 0.948 0.907 0.940 0.929 | **0.901** |
| Azure 2-core VMs (D4as_v4, pinned to 2 cores) | 22 25 51 57 62 64 76 77 78 79 | 0.944 0.899 0.878 0.906 0.958 0.961 0.964 0.914 0.927 0.957 | 0.931 |
| Azure 2-vCPU VMs (D2s_v3, slower) | 2 4 6 7 8 12 13 14 15 | 0.795 0.882 0.881 0.782 0.824 0.907 0.930 0.954 0.958 | 0.879 |
| 1 core only (`taskset -c 0`) | 68 71 | 0.936 0.937 | |
| Shorter limit, `--time-limit 3600` | 69 73 | 0.921 0.895 | |

Every run used 109 of the 3000 full acquisitions and finished within its time limit, taking 38–84 min at 5400 s.
The score depends on machine speed. When a slow machine leaves time for only one refinement round (holdout seed
101, the slower Azure VMs), a seed loses 0.06–0.15. On an equally fast machine, repeated runs of a seed differ by up
to ±0.03, because the first fit is sensitive to floating-point rounding, which varies between CPU types.

The details are in [SUMMARY.md](SUMMARY.md).

## Files

| File | Role |
|---|---|
| `solve.py` | Entry point with the organisers' command line. It runs the experiment, the refinement rounds and the time management, sets the uncertainties and verdicts, and writes the JSON. |
| `fm.py` | Forward model: the column rebuilt from the public YAML with emtwin. Hidden parameters and commands are applied the way the API documents them. |
| `features.py` | Per-setting features predicted by ray tracing (first order, and secant = disc-averaged), plus the distortion-aware image fit that measures them from camera images. |
| `design.py` | The 109 settings: lens steps, lens pairs, deflectors × lens steps, and illumination tilts. Also handles illumination bookkeeping and binning. |
| `coarse.py` | Robust coarse features of an image (moments, FFT lattice, spots), used for the first estimate. |
| `init_global.py`, `fastpar.py` | Global first estimate: differential evolution on fast numba lens models, then a polish and a deflector fit. |
| `finepar2.py` | Image fits in parallel worker processes, with deadlines. |
| `robustfit.py`, `globalfit.py` | Robust global least-squares fit of the 18 parameters (IRLS plus inlier Levenberg-Marquardt, prediction pool) and its covariance. |
| `solve_draft.py` | Shared helpers: settings, disc sampling, image crops. |

## Rules compliance

- `solve.py` talks to the column only through the free-lens-control calls. In practice it uses `hidden_parameters`,
  `nominal`, `reset`, `set_lens`, `set_deflector` and `acquire`. It never calls `truth()` and never reads the
  oracle's internal state.
- The forward model is our own, built from emtwin and the public design file `titan_3217_tem.yaml` plus the
  public `nominal()` answer. Nothing is imported from the oracle module. `--local` imports the `ColumnOracle`
  class only to open the practice column in-process, exactly as the organisers' template does.
- Truth was used only by our separate scoring and test scripts on practice seeds (< 1000). That code is not part
  of this submission. Seeds 101–105 were kept as a holdout and never used for tuning.

## License

Apache-2.0, like EDMORE and emtwin, on which this code builds.
