# Recovering the Titan 300 projection system from camera images

ML in Microscopy Hackathon 3 · Challenge 2.4, level L1 · code: <https://github.com/dipuda007/titan-column-L1>

## Problem

A digital twin of a Titan 300 TEM hides 18 parameters of its projection system:
- for each of the diffraction, intermediate, projector 1 and projector 2 lenses: position z, Glaser half-width and
  gain;
- for each of the upper and lower image deflectors: position z, gain and coil rotation.

We may only set lens excitations and deflector currents and record camera images of a calibration specimen.

![What the camera sees](figures/camera_images.png)
 The
specimen is a 463 nm cross grating on an Au [001] film. Each seed allows 3000 full acquisitions and 1.5 h on the
organisers' 2-core machine. The score is 60 % accuracy and 40 % interval score of the ±2σ intervals.

## Method

**Forward model from public information only.** We rebuild the column from the public design
(`titan_3217_tem.yaml`) with emtwin. Candidate parameters and commands are applied as the API documents them. Our
tracer reproduces the oracle's ray paths to machine precision for the same parameters. One image is summarised by
14 first-order features:
- A: the 2×2 specimen→camera matrix;
- c0: the beam centre on the camera;
- d1..d4: the offsets of the four Au {200} copies.

The model predicts these features in milliseconds.

![Distortion](figures/distortion.png)

**Distortion-aware image fit.** The specimen→camera map has a strong third-order pincushion distortion: the local
magnification grows by 3.6 % across the 0.6 µm illuminated disc. An affine image analysis is therefore biased by
about 1.5 % in magnification. Our image model:
- renders each image through the cubic maps predicted by the forward model;
- fits only linear corrections (ΔA, Δc0, Δd) plus nuisance parameters (amplitude, edge blur, disc stretch);
- uses analytic grating edges, an analytic Jacobian and a Poisson noise model checked on repeated images.

The fit's information matrix gives each feature's weight.

**Experiment design: 109 settings, one unbinned image each (109 of 3000 acquisitions).**
- each hidden lens stepped by −30 % … +20 %;
- lens pairs changed in opposite directions;
- each deflector excited alone and together with every lens step;
- both deflectors together;
- illumination tilts on the nominal setting and on every lens at ±20 %.

We checked with the Fisher information that this design makes all 18 parameters identifiable, with σ_CRB below
0.08 prior σ. More images would not help: the run is limited by computing time, not by dose.

**Estimation.**
1. **Coarse features** (image moments, FFT lattice, spots) feed a global search: differential evolution on fast
   numba lens models, then a polish and a deflector fit. Local fits from the nominal design fail, because the
   as-built magnification can be off by up to 15×.
2. **Fine rounds.** Every image is fitted with the maps of the current estimate (the anchor). Then a robust global
   least-squares fit (IRLS, then Levenberg-Marquardt on the inliers, with the challenge prior) updates the
   18 parameters.
   - Round 1 uses the inner disc only.
   - Later rounds use the full disc and drop strongly distorted settings.
3. **Secant-consistent residual.** With a first-order model, re-anchoring creeps along the common lens z
   direction, because the anchor gain is close to 1. We therefore correct each measured feature by the difference
   between the disc-averaged (secant) and first-order predictions at its anchor, and fit secant predictions.
   Creep detection with Anderson extrapolation accelerates the fixed-point iteration. Rounds stop when no parameter
   moves by more than 0.03 prior σ.
4. **Uncertainty.** σ² = (1.2 σ_fit)² + floor² + σ_fp².
   - σ_fit is the posterior covariance of the global fit.
   - floor is a per-class systematic floor: larger after a single round.
   - σ_fp is the remaining fixed-point movement.

   The verdict follows the challenge rule: well if σ/prior σ < 0.10, coarse up to 0.50, otherwise not.
5. **Time management.**
   - A fallback JSON is written at start, then again after the first estimate and after every round.
   - A round starts only if it fits in the remaining time. On a slow machine a partial second round is fitted on
     the settings that finish in time.
   - A watchdog stops the program 2 minutes before the limit.

## Results (practice seeds; truth used only to score)

| Test (2-core machines, `--time-limit 5400`, budget 3000) | Seeds | Score per seed | Mean |
|---|---|---|---|
| Final code, GitHub Actions 2-core runners | 67–75 | 0.941 0.936 0.922 0.963 0.945 0.966 0.937 0.894 0.914 | **0.935** |
| Holdout, never used for tuning (same method) | 101–105 | 0.779 0.948 0.907 0.940 0.929 | **0.901** |
| Azure 2-core VMs (D4as_v4, pinned to 2 cores) | 22 25 51 57 62 64 76 77 78 79 | 0.944 0.899 0.878 0.906 0.958 0.961 0.964 0.914 0.927 0.957 | 0.931 |
| Azure 2-vCPU VMs (D2s_v3, slower) | 2 4 6 7 8 12 13 14 15 | 0.795 0.882 0.881 0.782 0.824 0.907 0.930 0.954 0.958 | 0.879 |
| Organisers' HTTP command, latest MLM3 + EDMORE server (release candidate) | 67–69 | 0.937 0.936 0.916 | 0.930 |
| Hard high-magnification seeds, final code | 2 5 10 | 0.854 0.857 0.867 | 0.859 |
| 1 core only (`taskset -c 0`) | 68 71 | 0.936 0.937 | |
| Shorter limit, `--time-limit 3600` | 69 73 | 0.921 0.895 | |

Every run used 109 of the 3000 full acquisitions and finished within its time limit, taking 38–84 min at 5400 s.
The score depends on machine speed. When a slow machine leaves time for only one refinement round (holdout seed
101, the slower Azure VMs), a seed loses 0.06–0.15. On an equally fast machine, repeated runs of a seed differ by up
to ±0.03, because the first fit is sensitive to floating-point rounding, which varies between CPU types.

![Scores per test](figures/scores.png)

| Parameter class | median abs error / prior σ | median reported σ / prior σ | verdicts (well / coarse / not) | errors > 2σ |
|---|---|---|---|---|
| lens z | 0.061 | 0.157 | 0 / 47 / 1 | 1 of 48 |
| lens half-width | 0.008 | 0.033 | 48 / 0 / 0 | 0 of 48 |
| lens gain | 0.022 | 0.070 | 36 / 12 / 0 | 1 of 48 |
| deflector z | 0.117 | 0.393 | 0 / 16 / 8 | 0 of 24 |
| deflector gain | 0.032 | 0.097 | 13 / 11 / 0 | 0 of 24 |
| deflector rotation | 0.002 | 0.009 | 24 / 0 / 0 | 0 of 24 |

The table covers 12 runs of the final code on 2-core machines: seeds 67–75 and the hard seeds 2, 5 and 10. Only 2 of
the 216 parameter estimates miss by more than 2σ, and 85 % lie within 1σ, so the intervals are honest and on the safe side.

![Accuracy per class](figures/accuracy.png)

![Calibration](figures/calibration.png)

![Every parameter, every seed](figures/per_parameter.png)

**Identifiability.** In theory every parameter is well identifiable with our design (Cramér-Rao bound below
0.1 prior σ), in agreement with the organisers' reference. The half-widths, gains and coil rotations reach that in
practice. The four lens positions and two deflector positions are where theory and our solver differ. Their actual
errors are small (median 0.06 prior σ for the lenses, 0.12 for the deflectors). But the systematic floor we must keep for honest intervals puts them
in the coarse class, and on the hardest seeds some deflector positions in the not class. These floors cover model mismatch (oracle illumination approximation, residual fixed-point
bias) that we could not remove within the time limit.

## Findings

- **Distortion** biases simple image analysis by about 1.5 % in magnification; modelling it removes the bias.
- **The tangent fixed point creeps.** Re-linearising a first-order model around its own estimate drifts slowly
  along the common lens z direction. The secant-consistent residual fixes this. Together with tighter distortion handling, it raised the mean
  score on seeds 67–75 from 0.88 to 0.93, and on the holdout from 0.890 to 0.901.
- **Rounds, not images, limit the result.** When a slow machine left time for only one fine round, a seed
  scored 0.06–0.15 lower than with two or more rounds (seed 73: 0.79 vs 0.90–0.94; seed 4: 0.88 vs 0.95; seed 12:
  0.91 vs 0.96). Fewer rounds on slower hardware are the main risk on an unknown machine; the partial second round
  reduces it.
- **Numerical chaos across CPU types.** Different runner CPUs round floating point slightly differently. That can
  send the first, poorly conditioned robust fit to a different path. The same seed varied by up to ±0.03 between
  runs; we report averages over many seeds rather than single runs.
- **The oracle's illumination is an approximation.** Its illuminated disc is 0.11–0.16 % larger than the exact ray
  trace. We absorb this with a disc-stretch nuisance parameter and take the scale from the grating instead.

## Validation protocol

- Development and tuning used practice seeds below 100.
- Seeds 101–105 were a holdout: never used for tuning, run once per frozen candidate.
- All timing tests ran on 2-core machines (GitHub Actions runners and pinned Azure VMs). There were extra tests
  with a 3600 s limit and on 1 core.
- The final evaluation command was tested end-to-end through the HTTP column server of the latest EDMORE.
