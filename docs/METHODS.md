# Methods

This project builds on Ward-Bond, Mashadian, Chan and Young (2026),
arXiv:2605.08109 (code: github.com/jwardbond/MF-lift). Their method is
reimplemented here; the additions are marked as such.

## 1. Data

**Source.** The DNS lift databases of Su, Chen, Zhu and Hu (2021), Lab Chip 21,
2544, Electronic Supplementary Information: rectangular (R, 8068 points),
triangular (T, 2420) and semicircular (S, 3672) straight channels. These are
the R, T and S datasets of Ward-Bond et al. Their trapezoidal set (P) is not
public and is not used (docs/DECISIONS.md).

**Geometry and conditions** (from the ESI text and its MATLAB script):

| set | cross-section | positions |
|---|---|---|
| R | height H, width AR H, AR in {1, 2, 3, 4} | quarter section |
| T | isosceles, base = height = H, apex up | half section |
| S | semicircle of radius H, flat wall down | half section |

H = 50 um. Channel Reynolds number Re = rho U_m H / mu in {50, 100, 150, 200},
with U_m the maximum velocity, rho = 1000 kg/m^3 and mu = 1e-3 Pa s (so
U_m = 1 to 4 m/s, as listed by Ward-Bond et al.). Blockage ratio
kappa = a / H in {0.10, ..., 0.30}, with a the particle diameter.

**Lift coefficient.** Su et al. define F = C_L^Su rho U_m^2 a^4 / H^2. Ward-Bond et
al. use C_L = F / (rho w^2 a^2) with w the undisturbed velocity at the particle
centre, so C_L = C_L^Su (a U_m / (w H))^2 (their eqn S1).

## 2. Features (Ward-Bond et al., eqn 7)

At the particle centre, with w and its derivatives taken from the undisturbed
fully developed flow:

| name | formula | meaning |
|---|---|---|
| Re_p | rho w a / mu | particle Reynolds number on the local velocity |
| wx_n, wy_n | w_x a / w, w_y a / w | normalised velocity gradient |
| wxx_n, wyy_n, wxy_n | w_xx a^2 / w, w_yy a^2 / w, w_xy a^2 / w | normalised curvature |

The features need w and its derivatives at every data point. The Su databases
do not contain them, so they are computed with the duct solver (Section 3). The
ranges agree with the scaler of the authors' released r0 checkpoint to 3 or 4
significant figures, and the authors' released checkpoints reproduce their
reported errors on our data (results/e0/summary.json, released_checkpoints).

**Extra features (E2, addition).** beta_h = a / D_h with the hydraulic diameter
D_h = 4 A / P (A area, P perimeter); Re_h = rho U_mean D_h / mu with the mean
velocity; and, in one variant only, dwall_n = d_wall / a (distance from the
particle centre to the nearest wall). dwall_n uses the geometry and so gives up
the geometry-free property.

## 3. Duct-flow solver (addition)

Fully developed laminar flow: mu (w_xx + w_yy) = dp/dz, w = 0 on the walls.
We solve w_xx + w_yy = -1 on a uniform Cartesian grid masked by the polygon
of the cross-section, second-order finite differences, with the Shortley-Weller
stencil next to the wall (the arm towards the wall is cut at the exact wall
distance). Derivatives on the grid use the same arms; the mixed derivative uses
the central four-point stencil. Values at arbitrary points come from cubic
B-spline interpolation of each grid field. Curved walls are polygons with 1024
vertices. The solution is then scaled to a requested maximum velocity.
Verification against the analytic rectangle (series), circle and equilateral
triangle solutions is in E0.

## 4. Model and training (reproduction)

MLP 6, 256, 128, 64, 2 with ReLU and a linear output; inputs min-max scaled on
the training set; targets not scaled; loss = mean over points of
|C_L,pred - C_L|^2 (their eqn 9). Training follows the released code: Adam,
learning rate 1e-3, ReduceLROnPlateau (factor 0.5, patience 20, minimum 1e-6),
batch 32, at most 300 epochs, early stopping with patience 30, best epoch
kept. (The paper text names Nesterov SGD; we also run it as a check.)

**Augmentation.** Each point is rotated by 0, 20, ..., 340 degrees, with and
without a reflection about the x-axis (36 copies). Under a rotation R:
g = (wx_n, wy_n) becomes R g, the Hessian K becomes R K R^T, and C_L becomes
R C_L. A reflection y -> -y changes the signs of wy_n, wxy_n and C_Ly.

**Metrics** (theirs): MSE over points and both components; angle error
arccos(C . C_pred / (|C| |C_pred|)); relative magnitude error
| |C_pred| - |C| | / |C|. Medians (50) and 90th percentiles (90).

**Splits.**
- r0 (comparison with Su et al.): rectangular points without the 80 channel-centre
  points (zero lift), 5660 training and 2328 test points as in the paper. Their
  released r0 configuration uses the test file for early stopping; we do the
  same ("paper protocol") and also report a strict variant that stops on a
  split of the training points.
- Generalisation table (their Table S5): augment, then split rows 70/15/15
  per geometry ("row" protocol), as the paper describes.
- E1 to E4 (addition): split DNS points 70/15/15 per geometry and keep all 36
  copies of a point in the same subset ("group" protocol), so rotated copies
  of a test point are never in training.

## 5. Uncertainty (E1, addition)

Deep ensemble (Lakshminarayanan, Pritzel and Blundell 2017): M = 10 members,
different seeds and bootstrap resamples of the training DNS points. Predictive
mean = member average; predictive standard deviation per component = spread
of the members. Heteroscedastic variant: each member outputs a mean and a
log-variance per component, trained on the Gaussian negative log-likelihood;
the mixture variance adds the mean member variance. Calibration is the
empirical coverage of the central Gaussian intervals. The out-of-distribution
test trains on two geometries and compares the median predictive standard
deviation on the third with that on the in-distribution test points.

## 6. Fixes (E2, addition)

**Exact equivariance.** Local frame e1 = g / |g|, e2 = e1 rotated by 90 deg.
Inputs are the invariants Re_p, |g|, K11 = e1'K e1, K22 = e2'K e2,
K12 = e1'K e2 (and scalar extras); the network predicts (c1, c2) in the frame
and C_L = c1 e1 + c2 e2. Reflections flip K12 and c2; exact reflection
equivariance comes from symmetrisation f_sym(x) = [f(x) + P f(P x)] / 2. A unit
test checks equivariance to 1e-12 in double precision.

**Log-magnitude loss.** L = (1 - cos angle) + lambda (log(|C_pred| + eps) -
log(|C| + eps))^2 with lambda = 1, eps = 1e-6: equal weight on relative errors
at all |C_L|.

**Drift.** For each test geometry G, training subset S containing G and added
geometry G' not in S: delta = metric(S + G', G) - metric(S, G), averaged over
seeds and then over all such triples. Positive delta means adding a geometry
hurts an existing one.

## 7. Focusing positions (E3, addition)

Candidate particle centres on a square grid inside the section, at least half
a particle diameter from the walls. Lift force F = C_L rho w^2 a^2. Equilibria
are zeros of F: grid cells where both components change sign seed a damped
Newton iteration on the model evaluated directly. Stability: both eigenvalues
of dF/dx (central differences) have negative real parts. Each ensemble member
gives its own stable points; these are matched to the stable points of the
mean field. Reported per point: probability of existence (fraction of members
with a matched stable point) and a 90 % region (Gaussian ellipse of the member
positions, chi-square quantile with 2 degrees of freedom). The circle has a ring
of equilibria; it is analysed through the radial lift along 36 rays. As a
model-free reference for the sections in the Su data, the same root finder is
applied to a linear interpolant of the DNS lift, mirrored over the symmetry
lines.

## 8. Inverse design (E4, addition)

Objective: the smallest distance between a stable focusing position of the
small particles (a = 0.10 H0) and one of the large particles (a = 0.20 H0), over
H0 = 50 um, at U_m = 2 m/s. Design spaces: rectangle aspect ratio; trapezoid
side-wall angles; star-shaped 6-point spline at fixed area with fabrication
constraints (minimum width and corner radius). Bayesian optimisation: GP
(Matern 5/2, ARD) with expected improvement, Sobol initial designs.
- naive: ensemble-mean separation;
- uncertainty-aware: separation minus the standard deviation of the member
  separations; designs outside the domain of applicability are rejected.

**Domain of applicability.** In the invariant feature space (Re_p, |g|, K11,
K22, |K12|), standardised: distance to the 5th nearest training point. The
threshold is the 99th percentile of that distance for the validation points.
A design is flagged if any of its mean-field focusing points, or more than
20 % of its candidate centres, lie outside. This check is a heuristic.

All E4 outputs are surrogate predictions, not DNS-verified designs.
