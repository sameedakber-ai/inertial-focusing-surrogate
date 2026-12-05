# Inertial focusing surrogate

A geometry-free model of the inertial lift on a particle in a straight
microchannel, extended with uncertainty, tested under leave-one-geometry-out,
and used to predict and design focusing positions for arbitrary
cross-sections. A small proof of concept; all designs are surrogate
predictions, not verified by simulation or experiment.

This project builds on the open code of Ward-Bond, Mashadian, Chan and Young
(2026), "Geometry-free prediction of inertial lift forces in microfluidic
devices using deep learning", [arXiv:2605.08109](https://arxiv.org/abs/2605.08109),
code at [github.com/jwardbond/MF-lift](https://github.com/jwardbond/MF-lift),
and on the direct numerical simulation (DNS) lift data of Su, Chen, Zhu and Hu
(2021) that they trained on. Their model, metrics and protocol are reimplemented
here (their code is GPL-3.0 and is not copied); everything else is an addition.

## Motivation

A lift model that needs only the local undisturbed flow can be applied to any
channel cross-section, which makes device design fast. Design depends on
focusing positions, where the lift is close to zero, and that is exactly where
relative errors of a lift model are largest. A designer also needs to know
when the model is extrapolating to a flow it has not seen. This project asks
how far the published model can be trusted for that use, and what an
uncertainty-aware version changes.

**Notation.** a: particle diameter; w: undisturbed axial velocity at the
particle centre; lift coefficient `C_L = F / (rho w^2 a^2)` for a lift force F;
Re = rho U_m L / mu: channel Reynolds number on the maximum velocity U_m and
the channel height L; a / L: blockage ratio; Re_p = rho w a / mu: particle
Reynolds number on the local velocity; `D_h = 4 A / P`: hydraulic diameter of a
section of area A and perimeter P; beta_h = a / D_h; Re_h = rho U_mean D_h /
mu on the mean velocity. "r0" is the rectangular-channel split of Ward-Bond
et al.; R, T and S are the rectangular, triangular and semicircular datasets.

## Headline figure

![Inverse design, naive against uncertainty-aware](results/figures/fig6_e4_design.png)

Optimal cross-sections for separating two particle sizes, found by Bayesian
optimisation on the surrogate. Top row: optimising the separation of the
ensemble-mean focusing points. Bottom row: penalising disagreement between
members and rejecting designs outside the domain of applicability. Crosses:
mean-field stable points; dots and ellipses: member points and their 90 %
regions. Surrogate predictions, not DNS-verified.

### Gates

Targets were frozen before the experiments were run (`docs/DECISIONS.md`).

| id | check | target | result | passed |
|---|---|---|---|---|
| E0a | duct solver, max velocity error | <= 0.5 % | 0.001 % | yes |
| E0b | duct solver, max derivative error | <= 2 % | 0.013 % | yes |
| E0c | r0 median angle error | 2.4 to 3.4 deg | 2.01 deg | no |
| E0d | r0 median magnitude error | 5.4 to 7.4 % | 4.54 % | no |
| E0e | generalisation trends of Table S5 | 4 of 4 qualitative trends | 3 of 4 | no |
| E1 | out-of-distribution uncertainty ratio | > 1.5 for 3 of 3 held-out geometries | R 0.93, T 1.97, S 0.93 | no |
| E3-square | focusing, square | 4 stable, location in literature range or 90 % region | 4 stable; 0.59, 0.59, 0.59, 0.59 | yes |
| E3-rect_AR2 | focusing, rect AR2 | 4 stable, location in literature range or 90 % region | 4 stable; 0.53, 0.77, 0.77, 0.53 | yes |
| E3-triangle | focusing, triangle | 3 stable, location in literature range or 90 % region | 3 stable; 0.53, 0.53, 0.53 | yes |
| E3-circle | focusing, circle | 1 stable, location in literature range or 90 % region | 1 stable; 0.58 | yes |

## Findings

**Reproduction (E0).** The duct-flow solver matches the analytic rectangle,
circle and equilateral-triangle solutions to a maximum relative error of
8.4e-06 for the velocity and
1.3e-04 for its derivatives. On the r0
split (5660 training and 2328 test points) our models
reach a median angle error of 2.01 deg and
a median magnitude error of 4.54 % (mean of
5 seeds), against 2.9 deg and
6.4 % in the paper. The gate is two-sided, so it fails: our
models are more accurate than the paper's on these metrics. The authors'
released checkpoint gives 3.06 deg and
5.75 % on our recomputed features, so the
features are faithful; its metadata shows it was trained on
16769 or more rows per epoch, not
the 5660 stated. Post hoc, retraining on other random splits gives
1.86 to 3.31 deg
and 4.42 to 7.35 %:
the split alone moves the result by more than the gate tolerance.
Each qualitative generalisation trend of their Table S5 holds in our table
exactly when it holds in the paper's; the failed trend (the semicircle hardest
in every row) is false on the paper's table too.

**Uncertainty (E1).** A deep ensemble of 10 members is
overconfident in distribution: its central 90 % intervals cover
72 % and
69 % of the test values of the two
lift components. A heteroscedastic ensemble covers
98 % and
97 % (underconfident). Relative
uncertainty tracks relative error in every |C_L| bin, and (post hoc)
keeping the 10 % of points with
the smallest relative uncertainty lowers the median angle error from
4.7 to
1.6 deg. The
out-of-distribution test is the main negative result: when a geometry is held
out, its errors grow but the ensemble's uncertainty barely does. The median
uncertainty ratio exceeded 1.5 for
1 of 3 held-out geometries (gate: 3).
Post hoc, the reason is visible in feature space: of the test points of a
held-out rectangle or semicircle, only
0.9 % and
0.2 % lie outside the
applicability region of the other two geometries, so their local flows look
familiar to the model; for the triangle it is
37 %, and the triangle is the
one case where uncertainty rose. Geometry-free inputs make an unseen geometry
hard to detect from the inputs alone.

**Fixes and data drift (E2).** Each fix was trained on every set of two or
three training geometries (the baseline and the chosen combination also on
single geometries) with 3 seeds and tested on
all three. The combination chosen on validation data is EQ_HYD
(exact rotation and reflection equivariance plus the hydraulic features
beta_h = a / D_h and Re_h). Trained on all three geometries, it lowers the
median angle error from 6.5, 4.4 and
11.4 deg (baseline, on R, T and S) to
2.3, 1.8 and
7.2 deg. The baseline runs hit their epoch cap, so,
post hoc, the baseline was retrained for
150 epochs: it reaches
4.4, 2.7 and
9.3 deg in
15 minutes per model, against
2 minutes for EQ_HYD. The longer budget closes
50 to
66 % of the gap; the rest is the
architecture. Equivariance
also needs far less data: on
5 % of the training points the equivariant
model's mean median angle error is
5.5 deg,
against 7.7 deg
for the baseline on all of them. The hydraulic features add a little
(equivariance alone: 2.4, 2.1 and
8.7 deg). The log-magnitude loss for near-zero lift
lowered the baseline's magnitude error in the smallest |C_L| bin
(1513 to 443 %)
but raised the errors everywhere else, and with the equivariant model
training collapsed; it is reported but not recommended. Equivariance alone
does more at small |C_L| (177 % in that bin).

Does adding a geometry still hurt after the fixes? Yes, and more
consistently. Adding a training geometry raised the median angle error on an
existing geometry in 12 of 12 cases for
EQ_HYD (mean change 0.43 deg,
1.1 points in magnitude error), against
5 of 12 for the baseline (mean
0.16 deg). A more accurate model exposes the
disagreement between geometries that the local features cannot resolve; the
baseline's own error, and its training budget, may hide it. Adding the
normalised wall distance, which gives up geometry-freeness, reduces the drift
on the same pairs from 0.38 to
0.28 deg, consistent with
missing wall information as one cause.

**Focusing positions (E3).** For a square, a rectangle of aspect ratio two, an equilateral
triangle (a shape not in the training data) and a circle, at Re =
100 and a / L = 0.2, the ensemble
predicts the published number of stable positions in every case, at
locations inside the literature ranges:

- square: 4 stable, normalised
  positions
  0.59, 0.59, 0.59, 0.59 (literature range
  0.52 to 0.65).
- rect AR2: 4 stable, normalised
  positions
  0.53, 0.77, 0.77, 0.53 (literature range
  0.5 to 0.6; 0.77 to 0.87).
- triangle: 3 stable, normalised
  positions
  0.53, 0.53, 0.53 (literature range
  0.3 to 0.7).
- circle: 1 stable, normalised
  position
  0.58 (literature range
  0.55 to 0.65).

For the semicircle the model finds two positions on the symmetry line at
0.22 and 0.76 of the
height, near the values
0.2 and 0.7 reported by
Kim et al. (2016), but only
50 % of the members
agree on one of them. Across particle size and Reynolds number in the square
the predicted positions follow the trends of the DNS lift.

**Inverse design (E4).** Bayesian optimisation searched three design spaces
(rectangle aspect ratio, trapezoid side angles, a six-point spline at fixed
area) for the largest distance between the focusing positions of particles of
diameter a = 0.1 H0 and 0.2 H0
(H0 = 50 um, maximum velocity
2 m/s). The naive optimiser, which uses the
ensemble-mean lift field, chose a rectangle of aspect ratio
3.6 with a predicted separation of
0.56 H0. That separation is an artefact of averaging (it
appears only in a narrow window of aspect ratio): the
individual members predict 0.05 H0 on average, and
3 of the mean-field focusing points have no mirror image
although the channel is symmetric. The uncertainty-aware optimiser avoided
this design (0.03 H0,
0
asymmetric points), but only because it never evaluated the narrow window of
aspect ratio where the averaged-field separation jumps: its pre-registered
penalty is the spread of the members' separations, not the gap between the
mean field and the members, and it would have scored the naive optimum at
0.54 H0, far
above the 0.03 H0 of the design it
chose. Across all evaluated designs the median gap between the mean-field
and the members' separations is only
0.007 H0 for the
rectangles: the naive optimiser sought out the rare design where averaging
creates a separation. The applicability check flagged none of the
144
design evaluations, in line with E1. Post hoc, scoring every evaluated design
by the members' own mean separation minus their spread, the best designs
reach 0.03 H0 (rectangle),
0.05 H0 (trapezoid) and
0.07 H0 (spline): less than the diameter
of the smaller particle. Within these design spaces, at one flow rate and
without secondary flows, the surrogate finds no cross-section that separates
the two sizes robustly. These are surrogate predictions, not verified designs.

## What was done

Methods are in [docs/METHODS.md](docs/METHODS.md), every decision and
deviation in [docs/DECISIONS.md](docs/DECISIONS.md), a reading guide to the
code in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md), and all numbers in
[docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

## Reproduce

Prerequisites: Linux or macOS, Python as pinned in `.python-version`, and
[uv](https://docs.astral.sh/uv/). CPU only.

```bash
make all      # download data, build features, run E0 to E4, report
make report   # figures, results/summary.json, this README
make test     # unit and integration tests
```

The DNS data are downloaded by `scripts/download_data.py`. The publisher
blocks scripted downloads, so the script may ask you to save one zip file
from a browser; it then checks the SHA-256 and continues. Run times on the
machine used (minutes, shared CPU):
e0 75,
e0_reuse 5,
e1 35,
e3 2,
e2 60,
e2_posthoc 30,
e4 43.

## Limitations

- Training data come only from published DNS (Su et al. 2021); no new
  simulations were run.
- Cross-sectional lift only: no Dean flow, no out-of-plane forces, no
  particle-particle interaction, as in the original work.
- The duct flow is laminar and fully developed.
- The designs are not validated by simulation or experiment.
- The domain-of-applicability check is a heuristic, and E1 shows that
  feature-space checks do not detect unseen geometries reliably.
- The authors' trapezoidal dataset and their exact splits are not public, so
  the reproduction uses three of their four geometries and new random splits.
- Augmented training ran with larger batches and fewer epochs than the
  original, to fit a shared CPU.

## Next steps

- Active learning: run new DNS where the ensemble is least certain or where
  it disagrees with physical constraints.
- Curved channels with Dean flow.
- Experimental validation of designed channels.
- Coupling with particle tracing in device-scale simulations.

## References

- Ward-Bond, Mashadian, Chan, Young (2026). Geometry-free prediction of
  inertial lift forces in microfluidic devices using deep learning.
  arXiv:2605.08109. Code: github.com/jwardbond/MF-lift. Data statement:
  Zenodo doi:10.5281/zenodo.19377330 (not publicly accessible when checked;
  see docs/DECISIONS.md).
- Su, Chen, Zhu, Hu (2021). Machine learning assisted fast prediction of
  inertial lift in microchannels. Lab Chip 21(13), 2544-2556.
  doi:10.1039/D1LC00225B.
- Mashhadian, Shamloo (2019). Inertial microfluidics: a method for fast
  prediction of focusing pattern of particles in the cross section of the
  channel. Anal. Chim. Acta 1083, 137-149. doi:10.1016/j.aca.2019.06.057.
- Di Carlo D. (2009). Inertial microfluidics. Lab Chip 9(21), 3038-3046.
  doi:10.1039/b912547g.
- Segre G., Silberberg A. (1961). Radial particle displacements in Poiseuille
  flow of suspensions. Nature 189, 209-210. doi:10.1038/189209a0.
- Lakshminarayanan B., Pritzel A., Blundell C. (2017). Simple and scalable
  predictive uncertainty estimation using deep ensembles. Advances in Neural
  Information Processing Systems 30. arXiv:1612.01474.
- Lashgari, Niazi Ardekani, Banerjee, Russom, Brandt (2017). Inertial
  migration of spherical and oblate particles in straight ducts. J. Fluid
  Mech. 819, 540-561. doi:10.1017/jfm.2017.189.
- Di Carlo, Edd, Humphry, Stone, Toner (2009). Particle segregation and
  dynamics in confined flows. Phys. Rev. Lett. 102, 094503.
  doi:10.1103/PhysRevLett.102.094503.
- Matas, Morris, Guazzelli (2004). Inertial migration of rigid spherical
  particles in Poiseuille flow. J. Fluid Mech. 515, 171-195.
  doi:10.1017/S0022112004000254.
- Kim, Lee, Wu, Nam, Di Carlo, Lee (2016). Inertial focusing in
  non-rectangular cross-section microchannels and manipulation of accessible
  focusing positions. Lab Chip 16(6), 992-1001. doi:10.1039/C5LC01100K.
- Kim, Kommajosula, Choi, Lee, Jeon, Ganapathysubramanian, Lee (2020).
  Inertial focusing in triangular microchannels with various apex angles.
  Biomicrofluidics 14, 024105. doi:10.1063/1.5133640.
- Christensen, Chu, Anderson, Roper (2022). J. Comput. Phys. 471, 111622.
  doi:10.1016/j.jcp.2022.111622.
- Akber S., DeGroot C. T., Siddiqui K. (2023). Numerical investigation of
  thermo-fluid behaviour in a channel with PCM-filled columns. Int. J. Therm.
  Sci. 191, 108354. doi:10.1016/j.ijthermalsci.2023.108354.

## Citation and licence

Code: MIT (see LICENSE). Third-party notices: NOTICE. The DNS data are not
redistributed.

## Acknowledgements

This project would not exist without the open work of Ward-Bond,
Mashadian, Chan and Young, who released their code (MF-lift) and data
alongside their paper, and of Su et al., whose DNS database of inertial lift
underlies every lift value used here. Any errors in the reimplementation or
in the extensions are my own.

**Tooling.** Written in Python. Models are trained with PyTorch; the duct-flow
solver, interpolation and statistics use NumPy and SciPy; the Gaussian-process
optimiser uses scikit-learn; data handling uses pandas and PyYAML; figures use
Matplotlib; the generated documents use Jinja2; the command-line interface
uses Typer. Dependencies and the environment are managed with uv, code is
checked with Ruff and tested with pytest, and GitHub Actions runs the tests on
every push.
