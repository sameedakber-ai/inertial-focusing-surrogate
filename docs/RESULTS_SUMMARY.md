# Results summary

Every number below is read from `results/summary.json` by `make report`;
`make check-docs` fails if this file and the JSON disagree. "Post hoc" marks
analyses added after the corresponding result was seen. Lift data: DNS of Su
et al. (2021), as used by Ward-Bond et al. (2026).

Metrics (Ward-Bond et al.): angle error between predicted and DNS lift
vectors; relative magnitude error | |C_pred| - |C| | / |C|; medians
(angle50, mag50) and 90th percentiles (angle90, mag90). `C_L = F / (rho w^2 a^2)`, with w the undisturbed
velocity at the particle centre and a the particle diameter.

## Gates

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

## E0: duct solver

Maximum relative error at the finest grid
(400 cells across the section), over points at
least 5 % of the shortest side from the
wall. Observed order from the three coarsest grids.

| case | w | w_x | w_y | w_xx | w_yy | w_xy | order of w | order of w_xx |
|---|---|---|---|---|---|---|---|---|
| rectangle AR2 | 8.4e-06 | 5.1e-05 | 5.0e-05 | 8.7e-05 | 8.7e-05 | 1.3e-04 | 2.7 | 2.1 |
| circle | 6.2e-06 | 2.8e-06 | 2.8e-06 | 4.1e-05 | 4.1e-05 | 4.3e-05 | 4.3 | 1.1 |
| triangle | 9.0e-09 | 7.6e-09 | 1.0e-05 | 1.7e-08 | 1.7e-08 | 1.1e-08 | 3.9 | 4.1 |

The exact triangle solution is a cubic polynomial, for which the five-point
Laplacian is exact; the remaining error comes from the wall stencils and the
interpolation, which is why its observed order exceeds two. The circle is a
polygon, so its error levels off at the polygon approximation.

## E0: r0 reproduction

5660 training and 2328 test points. Mean (standard
deviation) over 5 training seeds on one split.

| model | MSE | angle50 (deg) | angle90 (deg) | mag50 (%) | mag90 (%) | `R^2` x | `R^2` y |
|---|---|---|---|---|---|---|---|
| paper | 8.64e-07 | 2.9 | | 6.4 | | 0.995 | 0.995 |
| ours, paper protocol | 9.79e-07 | 2.01 (0.24) | 9.7 | 4.54 (0.55) | 19.2 | 0.9904 | 0.9973 |
| ours, strict | 1.13e-06 | 2.87 (0.55) | 14.5 | 6.14 (0.80) | 26.6 | 0.9890 | 0.9967 |
| ours, Nesterov SGD | 2.26e-05 | 15.30 (1.79) | 75.8 | 37.11 (2.84) | 145.2 | 0.8343 | 0.8829 |
| authors' released checkpoint, our features | 8.70e-07 | 3.06 | 13.9 | 5.75 | 26.8 | 0.9916 | 0.9974 |
| post hoc: paper protocol, 5 splits | 1.26e-06 | 2.36 (0.58) | 11.6 | 5.35 (1.17) | 22.1 | 0.9904 | 0.9940 |

Paper protocol: early stopping on the test file, as in the released r0
configuration. Strict: early stopping on a part of the training points. The
released r0 checkpoint saw 16769 to 16800
rows per epoch (525
steps at batch 32).

## E0: generalisation (Table S5 without the trapezoid)

Augment, then split rows ("row" protocol, as in the paper). One seed. Paper
values in brackets.

| train | test | angle50 | angle90 | mag50 | mag90 |
|---|---|---|---|---|---|
| R | R | 3.4 (4.6) | 16.4 (20.7) | 6.8 (8.7) | 28.6 (38.3) |
| R | T | 11.4 (7.6) | 64.5 (51.0) | 24.1 (21.2) | 129.0 (106.0) |
| R | S | 13.8 (12.8) | 49.5 (47.1) | 21.2 (20.3) | 68.4 (65.6) |
| RT | R | 3.8 (4.7) | 18.3 (22.1) | 7.3 (9.5) | 33.4 (39.9) |
| RT | T | 2.7 (3.2) | 11.4 (13.5) | 5.4 (6.6) | 20.6 (24.8) |
| RT | S | 12.1 (12.3) | 47.5 (47.4) | 18.4 (19.0) | 62.1 (62.8) |
| RTS | R | 4.4 (5.4) | 20.9 (22.3) | 8.6 (10.4) | 46.7 (51.5) |
| RTS | T | 2.7 (3.3) | 12.1 (14.4) | 5.3 (7.0) | 23.9 (27.4) |
| RTS | S | 8.6 (9.7) | 35.0 (39.3) | 14.4 (16.2) | 49.8 (53.8) |

| trend | ours | on the paper's table |
|---|---|---|
| T1 adding T improves T | holds | holds |
| T2 adding T hurts R | holds | holds |
| T3 S hardest median before S added | fails | fails |
| T4 adding S improves S | holds | holds |

## E1: uncertainty

10 members, group split (all rotated copies of a DNS
point in one subset), bootstrap of training points, different seeds.

| ensemble | test | angle50 | mag50 | 90 % coverage x | 90 % coverage y | Spearman(sd, abs. error) | Spearman(sd / abs C, mag error) |
|---|---|---|---|---|---|---|---|
| mean-only | R | 4.1 | 10.8 | 76 % | 73 % | 0.63 | 0.60 |
| mean-only | T | 2.6 | 6.2 | 88 % | 87 % | 0.71 | 0.48 |
| mean-only | S | 9.9 | 15.8 | 52 % | 48 % | 0.35 | 0.58 |
| mean-only | all | 4.7 | 10.7 | 72 % | 69 % | 0.53 | 0.59 |
| heteroscedastic | R | 4.5 | 11.7 | 98 % | 98 % | 0.68 | 0.57 |
| heteroscedastic | T | 3.7 | 7.8 | 99 % | 99 % | 0.77 | 0.44 |
| heteroscedastic | S | 10.5 | 16.7 | 96 % | 94 % | 0.41 | 0.59 |
| heteroscedastic | all | 5.4 | 11.9 | 98 % | 97 % | 0.61 | 0.57 |

By |C_L| bin (mean-only ensemble, all test points):

| abs C_L from | to | n | angle50 | mag50 | median sd / abs C | median abs error / abs C | coverage x | coverage y |
|---|---|---|---|---|---|---|---|---|
| 1e-06 | 1e-04 | 468 | 59.5 | 661.1 | 9.262 | 7.944 | 91 % | 83 % |
| 1e-04 | 3e-04 | 1080 | 15.4 | 154.6 | 2.770 | 1.849 | 91 % | 87 % |
| 3e-04 | 1e-03 | 4572 | 10.7 | 57.5 | 0.747 | 0.706 | 85 % | 74 % |
| 1e-03 | 3e-03 | 17856 | 8.2 | 19.0 | 0.305 | 0.315 | 80 % | 75 % |
| 3e-03 | 1e-02 | 33444 | 5.4 | 10.9 | 0.131 | 0.184 | 67 % | 65 % |
| 1e-02 | 3e-02 | 12564 | 2.4 | 5.8 | 0.077 | 0.088 | 71 % | 70 % |
| 3e-02 | 1e-01 | 5760 | 1.7 | 4.3 | 0.040 | 0.065 | 61 % | 59 % |
| 1e-01 | 1e+00 | 288 | 0.7 | 3.3 | 0.043 | 0.043 | 81 % | 83 % |

Leave one geometry out (ensembles trained on the other two):

| held out | median sd, seen test | median sd, held-out test | ratio (gated) | ratio of sd / abs C | mag50 seen | mag50 held out | coverage x held out | post hoc: test points outside applicability |
|---|---|---|---|---|---|---|---|---|
| R | 8.03e-04 | 7.43e-04 | 0.93 | 1.26 | 10.8 | 18.2 | 58 % | 0.9 % |
| T | 6.61e-04 | 1.30e-03 | 1.97 | 1.05 | 6.2 | 14.8 | 70 % | 37.5 % |
| S | 7.91e-04 | 7.38e-04 | 0.93 | 1.03 | 15.8 | 17.8 | 49 % | 0.2 % |

Post hoc, selective prediction ranked by sd / |C_L,pred| (Spearman with the
angle error 0.48):

| fraction kept | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 
|---|---|---|---|---|---|---|---|---|---|---|
| angle50 (deg) | 1.6 | 1.8 | 2.1 | 2.5 | 2.8 | 3.1 | 3.4 | 3.8 | 4.2 | 4.7 | 
| mag50 (%) | 4.8 | 5.0 | 5.3 | 5.9 | 6.4 | 7.0 | 7.8 | 8.6 | 9.5 | 10.7 | 
## E2: fixes and data drift

Group split, 3 seeds; mean over seeds. Variants:
B baseline (augmented MLP); EQ exactly equivariant; HYD adds beta_h and Re_h;
LM log-magnitude loss; WALL adds the normalised wall distance (not
geometry-free). Validation score (selection rule, lower is better, B = one):
B 1.00, EQ 0.59, HYD 0.91, LM 1.29, EQ_HYD 0.52, EQ_HYD_LM 6.38.
Best combination: EQ_HYD.

Median angle error (deg) / median magnitude error (%), trained on {R,T,S}:

| variant | test R | test T | test S | seconds per model | epochs |
|---|---|---|---|---|---|
| B | 6.5 / 13.3 | 4.4 / 8.7 | 11.4 / 17.5 | 169 | 40 |
| EQ | 2.4 / 8.0 | 2.1 / 5.5 | 8.7 / 13.4 | 189 | 293 |
| HYD | 6.6 / 11.7 | 3.2 / 7.8 | 10.6 / 16.2 | 153 | 40 |
| LM | 7.7 / 17.2 | 7.1 / 15.4 | 13.2 / 21.4 | 152 | 40 |
| EQ_HYD | 2.3 / 7.6 | 1.8 / 5.0 | 7.2 / 11.6 | 143 | 222 |
| EQ_HYD_LM | 31.9 / 68.0 | 72.1 / 64.6 | 57.4 / 67.8 | 29 | 47 |
| EQ_HYD_WALL | 2.2 / 6.7 | 1.7 / 4.1 | 6.4 / 9.3 | 213 | 255 |
| post hoc: B, 150 epochs, batch 256 | 4.4 / 9.2 | 2.7 / 5.8 | 9.3 / 14.5 | 923 | 150 |

Drift matrices (median angle error, deg; rows: training geometries):

| train | B: R | B: T | B: S | EQ_HYD: R | EQ_HYD: T | EQ_HYD: S |
|---|---|---|---|---|---|---|
| R | 6.4 | 8.3 | 13.9 | 1.7 | 5.3 | 12.5 |
| T | 10.3 | 4.8 | 14.6 | 6.8 | 1.6 | 19.1 |
| S | 8.3 | 8.8 | 10.2 | 4.8 | 11.5 | 5.4 |
| RT | 7.2 | 4.9 | 13.1 | 1.9 | 1.7 | 11.8 |
| RS | 6.7 | 7.4 | 11.5 | 2.2 | 4.8 | 6.6 |
| TS | 7.6 | 4.5 | 11.5 | 4.3 | 1.8 | 6.1 |
| RTS | 6.5 | 4.4 | 11.4 | 2.3 | 1.8 | 7.2 |

Drift: change of the metric on an existing geometry when a training geometry
is added (positive means worse).

| variant | pairs | angle50: mean change | worse | mag50: mean change | worse |
|---|---|---|---|---|---|
| B, all subsets | 12 | 0.16 | 5 | 0.24 | 6 |
| EQ_HYD, all subsets | 12 | 0.43 | 12 | 1.10 | 12 |
| B, two to three geometries | 6 | -0.25 | 0 | -0.51 | 2 |
| EQ, two to three geometries | 6 | 0.56 | 4 | 0.80 | 5 |
| HYD, two to three geometries | 6 | -0.28 | 2 | -0.37 | 1 |
| LM, two to three geometries | 6 | -1.68 | 2 | -3.34 | 2 |
| EQ_HYD, two to three geometries | 6 | 0.38 | 6 | 0.82 | 6 |
| EQ_HYD_LM, two to three geometries | 6 | 18.22 | 4 | -34.51 | 0 |
| EQ_HYD_WALL, two to three geometries | 6 | 0.28 | 4 | 0.43 | 4 |

Learning curves (train {R,T,S}, seed 0; mean of the
median angle errors on R, T and S):

| fraction of training points | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | 
|---|---|---|---|---|---|
| B: angle50 | 12.5 | 10.5 | 9.3 | 8.5 | 7.7 | 
| B: seconds | 13 | 19 | 40 | 63 | 172 | 
| EQ: angle50 | 5.5 | 5.7 | 5.4 | 5.0 | 4.5 | 
| EQ: seconds | 11 | 12 | 18 | 63 | 199 | 

Median magnitude error (%) by |C_L| bin (train {R,T,S}, seed 0):

| variant | 1e-06 | 1e-04 | 3e-04 | 1e-03 | 3e-03 | 1e-02 | 3e-02 | 1e-01 | 
|---|---|---|---|---|---|---|---|---|
| B | 1513.4 | 355.8 | 77.2 | 26.6 | 12.8 | 7.0 | 4.7 | 3.6 | 
| EQ | 177.3 | 106.8 | 55.6 | 16.2 | 8.7 | 4.8 | 3.8 | 4.7 | 
| LM | 442.7 | 156.5 | 56.4 | 24.4 | 18.1 | 12.1 | 7.5 | 22.9 | 
| EQ_HYD | 527.1 | 81.8 | 36.2 | 18.3 | 8.1 | 5.3 | 3.8 | 3.1 | 
| EQ_HYD_LM | 7818.7 | 2157.4 | 590.5 | 181.7 | 55.5 | 24.9 | 40.8 | 70.8 | 


## E3: focusing positions

Re = 100 (maximum velocity, L = 50 um),
a / L = 0.2. Normalised position: distance from the centre
over the half-side (square, rectangle), over the inradius (triangle), r / R
(circle), or height above the flat wall over the height (semicircle).
p(exist): fraction of members with a matching stable point.

| case | stable (mean field) | members' counts | normalised positions | p(exist) | literature |
|---|---|---|---|---|---|
| square | 4 | 4 | 0.59, 0.59, 0.59, 0.59 | 1.00, 1.00, 1.00, 1.00 | 4; 0.52 to 0.65 |
| rect AR2 | 4 | 4 | 0.53, 0.77, 0.77, 0.53 | 0.80, 1.00, 1.00, 0.90 | 4; 0.5 to 0.6; 0.77 to 0.87 |
| triangle | 3 | 3 | 0.53, 0.53, 0.53 | 1.00, 1.00, 1.00 | 3; 0.3 to 0.7 |
| circle | 1 |  | 0.58 | 1.00 | 1; 0.55 to 0.65 |
| semicircle | 2 | 3, 2 | 0.22, 0.76 | 1.00, 0.50 | 2; 0.2, 0.7 |

Circle: 90 % interval of the members' ring radius
0.574 to 0.583.

Square, against the zeros of the interpolated DNS lift (median over the
zeros found; the interpolant gives duplicate zeros at some conditions):

| Re | a / L | stable | median normalised position | DNS stable zeros | DNS median |
|---|---|---|---|---|---|
| 100 | 0.1 | 4 | 0.662 | 4 | 0.639 |
| 100 | 0.15 | 4 | 0.623 | 4 | 0.608 |
| 100 | 0.2 | 4 | 0.592 | 4 | 0.582 |
| 100 | 0.25 | 4 | 0.567 | 3 | 0.558 |
| 100 | 0.3 | 4 | 0.543 | 18 | 0.523 |
| 50 | 0.2 | 4 | 0.576 | 12 | 0.559 |
| 100 | 0.2 | 4 | 0.592 | 4 | 0.582 |
| 150 | 0.2 | 4 | 0.602 | 4 | 0.600 |
| 200 | 0.2 | 4 | 0.607 | 4 | 0.607 |

## E4: inverse design

Objective: smallest distance between a stable focusing point of the small and
of the large particles, in units of H0. Separation of the mean field: from
the ensemble-mean lift field; of the members: mean over members of each
member's own separation. Domain-of-applicability threshold (kNN distance):
1.326. All designs are surrogate predictions.

| space | run | evaluated | feasible | flagged | chosen design | mean-field separation | members' separation (sd) | objective value |
|---|---|---|---|---|---|---|---|---|
| rectangle | naive | 12 | 12 | 0 | AR 3.61 | 0.561 | 0.049 (0.025) | 0.561 |
| rectangle | aware | 12 | 12 | 0 | AR 1.15 | 0.035 | 0.036 (0.008) | 0.027 |
| trapezoid | naive | 20 | 20 | 0 | phi_L_deg 8.49, phi_R_deg 30.00 | 0.067 | 0.143 (0.158) | 0.067 |
| trapezoid | aware | 20 | 20 | 0 | phi_L_deg -3.36, phi_R_deg 13.72 | 0.037 | 0.045 (0.010) | 0.027 |
| spline | naive | 40 | 40 | 0 | r0 1.40, r1 0.60, r2 1.38, r3 1.20, r4 0.60, r5 1.40 | 0.090 | 0.073 (0.026) | 0.090 |
| spline | aware | 40 | 40 | 0 | r0 1.40, r1 1.23, r2 1.40, r3 1.40, r4 1.16, r5 1.19 | 0.159 | 0.058 (0.012) | 0.147 |

Post hoc: every evaluated design re-scored by the members' mean separation
minus the penalty (1.0) times their spread.

| space | designs | median abs gap, mean field against members | best design | members' separation | score |
|---|---|---|---|---|---|
| rectangle | 24 | 0.007 | AR 3.25 | 0.046 | 0.030 |
| trapezoid | 40 | 0.011 | phi_L_deg 21.04, phi_R_deg 25.88 | 0.078 | 0.050 |
| spline | 80 | 0.021 | r0 1.40, r1 1.40, r2 1.35, r3 1.40, r4 0.60, r5 0.60 | 0.129 | 0.074 |

Rectangle, mean-field stable points without a mirror image: naive
3,
aware 0.

## Run times (minutes)

| step | minutes |
|---|---|
| e0 | 75 |
| e0_reuse | 5 |
| e1 | 35 |
| e3 | 2 |
| e2 | 60 |
| e2_posthoc | 30 |
| e4 | 43 |
