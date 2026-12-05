# Walkthrough

A reading guide to the code, in the order the data flows. Each step names the
file, the function to read and the one idea to take from it. Results are in
`docs/RESULTS_SUMMARY.md`; the method is in `docs/METHODS.md`; every choice
not fixed by the original work is in `docs/DECISIONS.md`.

## 0. The idea in one paragraph

A neutrally buoyant sphere in a straight microchannel feels a lift force in
the cross-section. Ward-Bond et al. (2026) showed that the lift coefficient
can be predicted from the undisturbed flow at the particle centre alone: its
velocity w and the first and second derivatives of w, made dimensionless with
the particle diameter a. Since these local quantities exist for any
cross-section, the model is "geometry-free". Focusing positions are where the
lift vanishes and is restoring. This repository reproduces that model, adds
uncertainty, tests fixes, and uses the model to find and design focusing
positions.

## 1. Cross-sections: `src/ifs/flow/geometry.py`

- `Polygon` stores counter-clockwise vertices and answers the geometric
  questions the solver needs: `contains`, `wall_distance`, `ray_hits`.
- Curved walls (circle, semicircle, spline) are polygons with many vertices.
- `spline_shape` builds the E4 free-form shape: a periodic cubic spline in
  log-radius through 6 control radii, so the radius stays positive.

## 2. Undisturbed flow: `src/ifs/flow/duct_solver.py`

- Fully developed laminar flow obeys mu (w_xx + w_yy) = dp/dz with w = 0 on
  the wall. `solve` solves w_xx + w_yy = -1 on a Cartesian grid and scales
  later, because the shape of the profile does not depend on the pressure
  gradient.
- Read `_arms`: next to a curved wall the finite-difference arm towards the
  wall is shortened to the exact wall distance (Shortley-Weller). This keeps
  second-order accuracy without a body-fitted mesh.
- `DuctFlow.eval` interpolates w and all derivatives with cubic B-splines;
  `set_max_velocity` fixes the velocity scale.
- `src/ifs/flow/analytic.py` holds the exact solutions (rectangle series,
  circle, equilateral triangle) used by the tests and by E0.

## 3. Data and features: `src/ifs/data/`

- `loader.py` reads the Su et al. (2021) DNS tables and converts their lift
  coefficient to the Ward-Bond definition (`convert_lift`, their eqn S1). Read
  `cross_section` to see the exact shapes behind each dataset.
- `features.py`, `base_features`: the six inputs. Re_p = rho w a / mu is the
  particle Reynolds number on the local velocity; the other five are w_x a / w,
  w_y a / w, w_xx a^2 / w, w_yy a^2 / w, w_xy a^2 / w. Dividing by w and
  multiplying by powers of a makes them dimensionless Taylor coefficients of
  the flow seen by the particle.
- `augment.py`, `transform`: under a rotation R of the cross-section the
  gradient rotates as R g, the Hessian as R K R^T and the force as R C. 36
  copies (18 rotations, with and without reflection) teach the plain MLP this
  symmetry.
- `splits.py`: the group split keeps all copies of one DNS point together.
- `build.py` ties it together and writes `data/processed/lift_dataset.csv`.

## 4. Models: `src/ifs/models/` and `src/ifs/training.py`

- `mlp.py`: the Ward-Bond network, 6 to 2 through layers of 256, 128 and 64.
- `equivariant.py`: the E2 fix. `local_frame` builds a frame from the
  velocity gradient; the network only sees rotation invariants and outputs the
  force in that frame, so rotating the input rotates the output exactly.
  Reflection symmetry comes from averaging f(x) and P f(P x).
- `hetero.py`: Gaussian negative log-likelihood for the variant that predicts
  its own noise.
- `ensemble.py`, `combine`: mean and spread of M members; for the
  heteroscedastic members the mixture variance adds the members' own variances.
- `training.py`, `train`: one loop for every experiment (Adam or Nesterov,
  plateau learning-rate decay, early stopping, best epoch restored).

## 5. Metrics: `src/ifs/metrics.py`

- `angle_error_deg` and `magnitude_error_pct` are the paper's two errors.
  Both are relative, so they are large where |C_L| is small, which is exactly
  near focusing positions.
- `interval_coverage`, `reliability_curve`, `selective_curve` measure whether
  the predicted uncertainty means anything.

## 6. Experiments: `src/ifs/experiments/`

- `jobs.py`, `make_sets` and `run_job`: every trained model in the project is
  described by a small dict (protocol, geometries, features, loss, seed) and
  trained by `run_job`, so runs are reproducible and parallel.
- `e0_reproduce.py`: solver convergence, the r0 reproduction (paper protocol
  and strict protocol), the generalisation table, and a check that the
  authors' released checkpoints give their reported errors on our features.
- `e1_uncertainty.py`: in-distribution ensemble, heteroscedastic ensemble,
  leave-one-geometry-out ensembles and the uncertainty ratio.
- `e2_fixes.py`: each fix alone and combined, the drift matrix, and the
  learning curves. The best combination is chosen on validation data only.
- `e3_focusing.py`: focusing positions for six cross-sections, compared with
  published positions and, where the DNS exists, with zeros of the DNS lift.
- `e4_design.py`: Bayesian optimisation over three design spaces, naive and
  uncertainty-aware.

## 7. From lift to focusing positions: `src/ifs/focusing.py`

- `FlowCase.force`: F = C_L rho w^2 a^2 on a grid of candidate centres at
  least half a diameter from the wall.
- `find_zeros`: cells where both force components change sign seed a damped
  Newton iteration. A zero is stable if both eigenvalues of the force
  Jacobian have negative real parts, so the particle is pushed back.
- `focusing`: repeats this for every ensemble member, matches member points
  to mean-field points, and reports the probability that each point exists
  and a 90 % region of its location.
- `ring_equilibrium`: the circle has a ring of zeros, not isolated points,
  so its radius is found from the radial lift along rays.

## 8. Design: `src/ifs/design/`

- `params.py`: the three design spaces and their fabrication checks.
- `objective.py`: the separation of the focusing points of two particle sizes;
  the aware variant subtracts the member spread and rejects designs outside
  the domain of applicability.
- `applicability.py`: nearest-neighbour distance in the invariant feature
  space; a heuristic for "the model has seen flows like this".
- `bo.py`: Gaussian-process regression with expected improvement.

## 9. Report: `src/ifs/report.py`

- `build_summary` collects every experiment into `results/summary.json`.
- `README.md` and `docs/RESULTS_SUMMARY.md` are rendered from templates in
  `docs/templates/`; `check_docs` fails if a number in them is not taken from
  `results/summary.json`.

## 10. Tests: `tests/`

Read them as executable specifications: the analytic Poiseuille features,
augmentation and equivariance to machine precision, solver convergence, the
root finder on a known vector field, coverage on synthetic Gaussians, BO on
an analytic function, and a small end-to-end run.
