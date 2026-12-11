# OptiLine — Project Blueprint

**Status:** Initial working specification  
**Purpose:** Source of truth for architecture and incremental implementation. Update this document deliberately as decisions evolve.

## 1. Product goal

OptiLine is a browser-based 2D vehicle-dynamics and racing-line optimisation simulator. A user creates or imports a track, calibrates its physical scale, selects a vehicle, and calculates and visualises a fast, physically feasible lap from a top-down view.

The product combines:
- Track geometry authoring and calibration.
- A deterministic vehicle simulation.
- A mathematical racing-line and speed-profile optimiser.
- A reinforcement-learning (RL) driving agent for experimentation and comparison.
- Top-down visualisation and telemetry.

OptiLine is an engineering simulator with a visual interface, not primarily a racing game.

## 2. Guiding principles

1. Validate deterministic geometry and physics before integrating RL.
2. Keep rendering separate from authoritative physics state.
3. Keep track, vehicle, simulation, optimisation and RL responsibilities separate.
4. Vehicle and simulation parameters must be configuration-driven, not scattered hard-coded constants.
5. Use SI units internally: metres, seconds, kilograms, radians, metres per second and newtons. Convert to km/h and other display units only in the UI.
6. Make simulation runs reproducible by default. Randomness must be explicit and seedable.
7. Never claim real-world accuracy solely because the track is scaled. Accuracy depends on the vehicle model and its validation.
8. Prefer small, testable, reversible changes. Explain new dependencies and avoid broad rewrites.
9. Keep the UI evolvable; refine it alongside working functionality rather than overdesigning it upfront.
10. Avoid accounts, cloud persistence and unnecessary infrastructure in the initial version.

## 3. Initial technology direction

Approved technology direction (M0, refined after the pre-M1 reuse audit):
- Frontend: React + TypeScript + Vite.
- 2D rendering: start with native HTML Canvas 2D. Add Konva/react-konva only if editor interaction complexity justifies it; evaluate PixiJS only if a rendering benchmark shows Canvas is insufficient.
- Backend: Python 3.12 with FastAPI, introduced when the HTTP boundary is required.
- Schemas: Pydantic v2 for versioned track and vehicle contracts.
- Track geometry: NumPy for numeric work and Shapely 2.2 for general planar validity, containment, distance and self-intersection checks. Track-specific corridor, start/finish and calibration rules remain OptiLine code.
- Numerics: NumPy from M1.1; add SciPy only when a concrete spline, spatial or optimisation need is established.
- Track and vehicle simulation: custom, deterministic vehicle model; use a general 2D physics engine only if collision/contact requirements justify it.
- Optimisation: evaluate CasADi for constrained optimal-control formulations at M4. CasADi is LGPL-3.0+ and IPOPT is EPL-2.0; review distribution obligations before adoption.
- RL interface: Gymnasium, introduced after deterministic simulation and validation exist.
- RL algorithms: Stable-Baselines3 as the initial candidate.
- Persistence: JSON track and vehicle configuration files initially; consider SQLite only when the use case requires it.
- Python tooling: uv for environment and lockfile management; pytest, ruff, and mypy for quality gates.
- Frontend tooling: npm, Vitest/React Testing Library, Playwright, ESLint, and Prettier, introduced with the frontend.

M0 installed only pytest, ruff, and mypy. M1.1 adds NumPy, Pydantic and Shapely for the track schema and geometry slice. FastAPI, SciPy, CasADi, Gymnasium, Stable-Baselines3 and the frontend stack remain deferred until their milestones.

Do not install all proposed dependencies at once. Select dependencies when a milestone requires them and explain why. Record adopted, deferred and rejected dependencies in `DEPENDENCIES.md`.

## 4. System boundaries

### Frontend
Responsible for track editing interactions, configuration forms, rendering, playback controls and displaying telemetry. It must not mutate or calculate authoritative physics state.

### Track domain
Stores calibrated geometry and metadata independent of how the track was authored. Image files are optional reference layers, not the authoritative track definition.

### Vehicle simulation
Consumes a track-independent vehicle configuration, state and control inputs. Advances the vehicle using a defined simulation timestep and returns state/telemetry. It must be deterministic for the same initial state, inputs and configuration.

### Optimiser
Consumes a track and vehicle model/constraints, and produces a candidate path, speed profile and predicted lap time. Validate candidate feasibility with the simulation; never present an unvalidated path as guaranteed optimal.

### RL environment
Wraps the same authoritative simulation with observations, actions, rewards, termination conditions and reproducible reset behaviour. It must not fork or silently redefine vehicle physics.

### API and persistence
Expose explicit versioned data contracts between browser and Python backend. Keep persistence local and simple initially.

## 5. Track creation and calibration

Support three authoring modes:
1. Manual drawing and editing.
2. Track construction from straights, arcs/turns and other primitives.
3. Image upload as a reference layer, with manual tracing of inner and outer track boundaries. Automatic boundary extraction is a later enhancement.

The normalised track representation must be independent of the authoring method and include, as applicable:
- Track identifier, name and schema version.
- Inner and outer boundaries, or an equivalent validated drivable corridor.
- Centreline derived from geometry, not treated as the only safety boundary.
- Start/finish location and direction of travel.
- Physical scale/calibration metadata and its source.
- Derived lap length in metres.
- Geometry validation status and warnings.

Calibration requirements:
- Support a user-provided known distance between two points or a known track dimension.
- Store the calibration transform and source.
- Clearly indicate uncalibrated tracks; do not report physically meaningful speed or lap-time claims for them.
- Check for self-intersections, gaps, invalid widths and ambiguous start/finish geometry.
- Keep screen pixels separate from world coordinates. Use metres in simulation.
- Track length must be calculated from the actual chosen path/geometry, not the image dimensions.
- An image alone does not establish physical scale or guarantee accurate boundaries.

M1.1 track contract:
- The persisted representation is an OptiLine-owned JSON document with a schema version, track identity/name, coordinate convention (`x_right_y_up_ccw_rad`), units, outer/inner boundaries, start/finish line and direction, and calibration provenance.
- Boundaries are closed polylines stored without repeating the first point. Canonical orientation is outer counter-clockwise and inner clockwise; the loader normalizes orientation and records a warning if it reverses a boundary.
- The start/finish is a directed segment spanning the corridor plus a unit forward vector.
- A calibrated track is stored in metres and may report physical lengths. An uncalibrated track is editable but uses `units="unspecified"`, is not simulation-ready and must not report physical lap lengths or speeds.
- Derived length, corridor width, curvature and validation results are computed on load and are not trusted from disk.
- TUM CSV, CommonRoad and OpenDRIVE are future import/export adapters only. They are not the internal schema.
- M1.1 supports the known-distance calibration path. Known track dimensions and image tracing remain later work.
- M1.1 supports corridors whose derived nearest-point centerline is continuous. A centerline segment longer than 5x the expected uniform spacing is reported as `CENTERLINE_DISCONTINUITY` and the track is not simulation-ready. General non-convex centerline generation remains later work.

## 6. Vehicle model progression

Use a shared physics engine across the vehicle catalogue. Existing browser presets include the Mazda MX-5 Miata and an estimated 2023 Red Bull RB19. Treat these as different classes with their own parameter sets and clearly labelled evidence quality. Keep each preset separate from the shared model implementation so later road cars, formula cars, and other categories can be added without cloning physics code.

The model progression is a shared, configuration-driven foundation with fidelity appropriate to each vehicle. Validate any model changes against representative light road-car and high-downforce formula-car presets before applying them to the catalogue. A car preset must identify measured, sourced, estimated, and user-adjustable values. A faster lap for one preset is not proof of correctness for another.

Vehicle configuration should cover relevant parameters such as:
- Mass and yaw inertia.
- Wheelbase and axle geometry.
- Steering limits and steering response.
- Engine or motor power/torque characteristics and drivetrain limits.
- Braking limits.
- Tyre/grip parameters and a documented tyre-force model.
- Aerodynamic drag and downforce where applicable.
- Vehicle class and drivetrain layout, including which wheels receive drive and brake forces.
- A provenance and confidence note for each sourceable or estimated parameter.
- Model type and configuration schema version.

Do not imply that a vehicle preset is empirically accurate unless its parameters have a traceable source and validation. Label estimated/default presets as illustrative.

M2.1 kinematic contract (implemented):
- Reference point: rear axle. State: `x_m`, `y_m`, `heading_rad`, `speed_mps`. Heading is counter-clockwise from world +x; all values are SI.
- Controls: instantaneous front-wheel steering angle and longitudinal acceleration. Steering rate, reverse motion, tyre forces and actuator dynamics are not modelled.
- Configuration: schema version 1, model type `kinematic_bicycle`, wheelbase, maximum steering angle (strictly below 90 degrees), maximum acceleration, maximum braking and maximum speed.
- Integration: fixed positive timestep with an explicit semi-implicit Euler update. Speed is clamped to `[0, max_speed]`; heading is wrapped to `[-pi, pi)`; position is advanced using the updated speed and heading.
- Validation: configuration values are positive and finite; steering and acceleration controls are finite and within configured limits; state values are finite and speed is non-negative and within the configured maximum; timestep is finite and positive.
- Determinism: no randomness, wall-clock access, rendering dependency or global mutable simulation state. Repeated runs from identical inputs produce identical states.
- The model is a kinematic approximation only. It does not establish tyre, load-transfer, actuator or real-world vehicle accuracy.

M3.1 dynamic contract (implemented):
- Six-state rear-axle representation: `X_m`, `Y_m`, `heading_rad`, `v_x_mps`, `v_y_mps`, `yaw_rate_radps`. Body axes are +x forward and +y left; heading is counter-clockwise from world +x; all values are SI.
- Configuration: mass, yaw inertia, front/rear axle distances, front/rear cornering stiffness, maximum steering angle (strictly below 90 degrees), maximum acceleration, maximum braking, maximum speed and the low-speed transition start/end speeds. Parameters are finite and physically positive; the transition end must exceed the start and must not exceed maximum speed.
- Tyres: linear cornering stiffness. With rear-axle velocities, `beta_f = atan2(v_y + (l_f + l_r) * r, v_x)`, `alpha_f = steering - beta_f`, `beta_r = atan2(v_y, v_x)`, `alpha_r = -beta_r`, `F_yf = C_f * alpha_f`, `F_yr = C_r * alpha_r`. Positive steering, slip angle and lateral force are to the left.
- Body forces and moments: `F_yf_body = F_yf * cos(steering)`, `F_xf_body = -F_yf * sin(steering)`, longitudinal force includes the driver acceleration command plus steering drag, and the yaw moment about the CG is `l_f * F_yf_body - l_r * F_yr`.
- Longitudinal-control semantics: `longitudinal_acceleration_mps2` is an acceleration-equivalent longitudinal force command `m * a_x`, not the realised body acceleration. The realised `v_x_dot` also includes the front tyre steering drag, Coriolis and CG-offset terms. At zero steering, lateral velocity and yaw rate, the command and realised longitudinal acceleration coincide.
- Derivation of the rear-axle CG correction: the CG velocity is `(v_x, v_y + l_r*r)` and its body acceleration is `(v_x_dot - r*v_y - l_r*r^2, v_y_dot + r*v_x + l_r*r_dot)`. Equating `m*a_CG` to the body forces and using `I_z*r_dot = l_f*F_yf_body - l_r*F_yr` gives the equations below. The front-axle velocity is `(v_x, v_y + (l_f + l_r)*r)` and the rear-axle velocity is `(v_x, v_y)`, which produces the slip-angle expressions above.
- Equations of motion: `r_dot = M / I_z`; `v_x_dot = F_x / m + r * v_y + r^2 * l_r`; `v_y_dot = F_y / m - r * v_x - r_dot * l_r`; world position uses the body-to-world rotation. The CG-offset terms are required because the reference point is the rear axle.
- Low-speed behaviour: a smoothstep blend from kinematic to dynamic behaviour between configurable start and end speeds. At or below the start speed the M2.1 kinematic model is used; at or above the end speed the dynamic model is used; in between, position, heading, longitudinal speed, lateral speed and yaw rate are blended. The blend operates on two next states independently advanced by one timestep from the same initial state, control and timestep; it does not blend derivatives. The kinematic branch contributes zero lateral velocity and its kinematic yaw rate. Heading interpolation uses the shortest angular difference. The dynamic equations are evaluated only when the current longitudinal speed is above the transition start. Longitudinal speed is clamped to `[0, max_speed]`; lateral velocity and yaw rate are not clamped; reverse motion is not supported. The blend is defined for states evolved through the model; an arbitrary state constructed below the transition with non-zero lateral velocity or yaw rate is outside the supported low-speed contract.
- Integration: RK4 and semi-implicit Euler are both implemented and tested with identical parameters, states, controls and timesteps. RK4 is selected for M3.1 because it is substantially more accurate at the same timestep on constant-cornering and braking-cornering cases, while both methods remain finite in the low-speed transition and long-run tests. The method is explicit in `DynamicSimulationConfig`; it is never changed silently during a run.
- Limitations: linear tyres only; no saturation, load transfer, combined slip, aerodynamics, suspension or four-wheel effects; the low-speed blend is a controlled approximation, not a general low-speed tyre model; no reverse motion. The model is not evidence of real-world vehicle accuracy.

## 7. Optimisation approach

Use a staged approach:
1. Produce a valid geometric baseline path.
2. Calculate a feasible speed profile subject to curvature, grip, acceleration and braking limits.
3. Optimise path and speed together where the selected model and solver support it.
4. Validate track-boundary and vehicle constraints in the authoritative simulation.
5. Report lap time, feasibility, solver status and relevant assumptions.

Evaluate CasADi and an appropriate constrained optimal-control formulation before committing. A geometric shortest path is not necessarily a minimum-time racing line. The objective is minimum lap time under explicit vehicle and track constraints, not minimum distance alone.

Provide a benchmark that is deterministic and repeatable. Distinguish solver convergence from proof of a global optimum.

M1.1 does not implement the optimiser. The first optimiser work remains a later, bounded experiment after the track and vehicle interfaces are stable. Use existing racing-line projects as references first; verify licence, provenance and compatibility before copying or porting code. Record the solver version, options, tolerances, warm-start state and validation results with every benchmark. Do not copy LGPL TUM code into the core without legal review.

M4.1 baseline-planning contract (implemented):
- Baseline path: the validated M1.1 track centreline is used directly. It is a geometric baseline, not a racing line, offset line or safety-boundary replacement. The track must be simulation-ready before a path is built.
- Closure representation: paths and speed profiles contain `N + 1` samples for `N` unique samples. The final sample repeats the first geometric position at `s = length`, carries the same tangent and curvature, and creates a real final interval from the penultimate sample to `s = length`. There is no artificial zero-length interval. Profile start and end speeds match.
- Arc length and curvature: path samples carry cumulative arc length, unit tangents and signed discrete curvature. Curvature is computed from the validated centreline with the existing widened-stencil method.
- Planning limits: `PlanningLimits` contains maximum speed, maximum longitudinal acceleration, maximum braking deceleration and maximum lateral acceleration. Speed and longitudinal limits are snapshotted from the authoritative dynamic vehicle configuration via `from_dynamic_vehicle_config`; the lateral limit is supplied explicitly as an independent planning constraint.
- Lateral limit: the initial demo value is `4.0 m/s^2`. It is an illustrative engineering assumption, not a measured grip limit, a tyre-model output or a universal vehicle property. It is configurable.
- Speed profile: curvature caps and maximum speed initialize unique samples; cyclic forward acceleration and backward braking passes run around the closed loop until convergence. The final interval participates in acceleration, braking and lap-time calculations.
- Lap timing: flying closed lap only. Each interval uses `dt = 2*ds / (v_i + v_{i+1})`; the final interval is included. Standing-start behaviour is outside M4.1.
- Independent feasibility: a separate validator independently recomputes path arc length/chord intervals, tangents, curvature, interval acceleration/braking, lateral acceleration, closure and lap time from the path and speed data. It also checks that every path segment is wholly inside the track corridor; a smooth centreline is not assumed to be a valid path. Corrupted stored curvature, arc length or tangent data is rejected.
- Sampling limitation: lateral acceleration is checked at path samples against the sampled curvature. Curvature between samples is not reconstructed, so coarse or highly discontinuous sampling can under-represent the underlying smooth geometry. M4.1 analytic tests use 360/720 samples. The minimum builder sample count is a coarse candidate and may produce chords that leave a curved or narrow corridor; the independent validator rejects such a result.
- Limits of scope: no CasADi, IPOPT, nonlinear optimisation, racing-line optimisation, controller, RL, frontend or API. No global minimum-time optimality claim. The baseline is not a validated tyre-grip prediction.

M4.2 racing-line contract (implemented):
- Representation: periodic cubic B-spline lateral offsets from the M4.1 centreline. Zero offsets reproduce the M4.1 centreline exactly. The resulting `RacingLinePath` retains the `N + 1` closed-path convention and stores control offsets, sampled offsets, reference-baseline identity and optimiser provenance.
- Boundary constraints: local normal-line intersections with the actual inner and outer boundaries define per-sample offset bounds. The nearest boundary intersection on each side is used; missing intersections, boundary overlaps and multiple ambiguous nearest intersections are rejected. A configurable positive boundary-clearance margin is applied, with an initial default of `0.5 m`.
- Geometric objective: minimise `sum(kappa_i^2 * ds_i)` with deterministic SciPy SLSQP. This is minimum curvature energy, not lap time and not a global optimum.
- Candidate evaluation: each candidate is adapted to the M4.1 path interface, evaluated by the unchanged M4.1 speed-profile builder and independently validated. The validator adds self-intersection, boundary-clearance, offset-bound, offset-fold, spline-provenance and reference-identity checks.
- Selection: the M4.1 baseline is always a candidate. A candidate is reported as a meaningful improvement only when it is independently feasible and `candidate_lap_time < baseline_lap_time - threshold`. The threshold is a configurable numerical reporting tolerance, not a physical parameter; its default is `0.01 s`. Otherwise the baseline is selected and no improvement is claimed.
- Limitations: M4.2 uses local geometric optimisation and pointwise lateral checks; its default objective remains geometric. M4.3 adds an optional direct lap-time objective. No racing-line global optimality claim and no real-world tyre-grip claim. A minimum-curvature line may be slower; the circle test demonstrates this fallback.
- Dependencies: SciPy 1.18.1 under BSD-3-Clause (with bundled OpenBLAS/LAPACK and GCC runtime components recorded in `DEPENDENCIES.md`). No CasADi, IPOPT, RL, controller or frontend work.

M4.3 direct lap-time objective (implemented):
- Objective selection: `RacingLineOptimisationConfig.objective` selects `"curvature_energy"` (default, preserving M4.2) or `"lap_time"`.
- Lap-time evaluation: every objective trial constructs the periodic-offset path, applies the existing boundary-margin and corridor offset constraints, builds the unchanged M4.1 speed profile and uses its lap time as the objective. A path-level clearance penalty discourages trials whose sampled chords violate the configured boundary margin. The final candidate still passes the independent racing-line validator.
- Reporting: the same configurable lap-time improvement threshold (default `0.01 s`) controls whether a feasible faster candidate is reported as an improvement. It is not the optimisation objective and not a physical parameter.
- Cost: direct lap-time optimization is finite-difference SLSQP over spline control offsets and therefore expensive. The metadata records the objective and objective-evaluation count; `max_iterations` remains the bound. Representative fixtures are tested with explicitly bounded control-point counts and iterations.
- Limitations: local SLSQP, finite-difference objective, no global minimum-lap-time claim, and dependence on the configured vehicle/planning limits, especially the illustrative lateral-acceleration constraint. No controller, RL, frontend or API work.

## 8. Reinforcement learning

RL is complementary to the optimiser, not a replacement for it. The optimiser supplies a benchmark and may optionally provide a reference trajectory.

The Gymnasium entry point is `from optiline.rl.env import DrivingEnv`, constructed as `DrivingEnv(track, vehicle, *, dt_s=0.05, max_steps=10_000)`. `reset(seed=..., options={"initial_state": ...})` supports reproducible episodes and an optional controlled starting state.

Use a two-value `float32` action in `[-1, 1]` for normalized steering and signed acceleration/braking. Scale steering by the configured maximum steering angle, positive acceleration by maximum acceleration and negative acceleration by maximum braking. The `float32` observation is `[speed_fraction, tanh(lateral_offset_m / 5), sin(heading_error_rad), cos(heading_error_rad), tanh(10 * curvature_10m_ahead_1_per_m)]`. Reward signed progress divided by lap length, subtract `0.25 / max_steps` per step, add `1` on valid lap completion and subtract `2` for off-track termination. Return lap completion and off-track as Gymnasium `terminated`; return the step limit as `truncated`.

The RL environment must use the same simulation model as validation and optimisation wherever practical. Validate deterministic headless driving episodes, track boundaries and episode termination before adding an RL environment or training. This work can proceed before the M5 telemetry UI because the episode runner uses the backend directly. Record random seeds, configuration versions, reward definitions and evaluation results.

## 9. Units, timing and telemetry

- Internal SI units only.
- Use a fixed, documented simulation timestep initially; make it configurable only if necessary.
- Distinguish simulated time from wall-clock compute time.
- Lap time is elapsed simulated seconds between valid start/finish crossings.
- Report speed in km/h in the UI by converting from m/s.
- Record distance along the lap, speed, steering, throttle, brake, lateral acceleration and other state supported by the model.
- Flag invalid laps and explain why (for example, track departure or failure to cross the finish).
- Do not infer actual real-world performance from visual plausibility alone.

## 10. Incremental milestones and acceptance criteria

### M0 — Repository and architecture
- Establish this blueprint as the working specification.
- Inspect current files and clean obsolete starter files without deleting Git history.
- Document the chosen stack and development commands.
- Acceptance: clean project skeleton, documented decisions, no unnecessary dependencies.

### M1 — Track domain and editor foundation
- **M1.1 (approved current slice):** define the versioned track schema, coordinate system, known-distance calibration, core geometry validation and analytic fixtures. Do not include vehicle dynamics, the optimiser, RL, image recognition or the full UI.
- **M1.1 acceptance:** create, save and reload analytic circle/oval tracks; verify calibration and known distances; validate boundaries, corridor width and start/finish; compute length within documented tolerances; round-trip JSON.
- **M1.2 (later):** implement the minimal manual editor and its save/reload workflow.
- **M1 acceptance:** tracks from the editor use the same normalised geometry contract; verify known distances and calculated length.

### M2 — Deterministic vehicle prototype
- **M2.1 (implemented):** kinematic bicycle model with a rear-axle state, instantaneous steering and longitudinal acceleration controls, configuration-driven parameters, fixed-step `step_kinematic_bicycle` and `run_fixed_steps` primitives, and focused deterministic tests.
- **M2.1 limitations:** first-order integration, no reverse motion, no steering actuator dynamics, no tyre forces, no load transfer and no rendering coupling.
- Acceptance: repeatable runs, predictable straight-line movement and steering response, no dependence on rendering frame rate.

### M3 — Dynamic model and validation
- **M3.1 (implemented):** six-state rear-axle dynamic single-track model with linear cornering stiffness, a smooth low-speed kinematic/dynamic blend, RK4 and semi-implicit Euler comparison, configuration/state validation and deterministic tests.
- **M3.1 limitations:** linear tyres, no saturation, load transfer, combined slip, aerodynamics, suspension, four-wheel effects or reverse motion; the low-speed blend is a controlled approximation.
- Acceptance: tests for braking, turning, grip limits and numerical stability; all model limitations documented.

### M4 — Baseline path and speed optimiser
- **M4.1 (implemented):** centreline-derived baseline path, arc-length and signed-curvature data, configurable planning limits, cyclic forward/backward flying-lap speed profile, deterministic lap timing, independent feasibility/corridor validation and analytic circle/oval tests.
- **M4.2 (implemented):** periodic B-spline lateral-offset racing line, boundary-constrained minimum-curvature SLSQP optimization, M4.1 speed-profile reuse through an adapter, independent racing-line validation, deterministic baseline fallback and validated lap-time comparison.
- **M4.3 (implemented):** selectable geometric-curvature or direct lap-time objective; direct objective evaluates the unchanged M4.1 speed profile, applies path-level clearance penalties during trials, uses the same independent final validation and improvement threshold, and records objective-evaluation counts.
- **M4.1 limitations:** centreline-only baseline, constant lateral-acceleration planning constraint, pointwise sampled lateral checks, no curvature reconstruction between samples, no tyre-saturation/load-transfer/combined-slip model, no offset/racing line in the baseline, no standing start and no optimiser in M4.1. The `4.0 m/s^2` lateral limit is illustrative.
- **M4.2 limitations:** geometric minimum-curvature objective only; local SLSQP optimization; pointwise lateral checks; boundary offset bounds use nearest local normal intersections; no direct lap-time optimization in M4.2, no global optimality and no real-world grip claim. A minimum-curvature candidate may be slower and is then rejected in favour of the baseline.
- **M4.3 limitations:** direct lap time is still a local finite-difference SLSQP result, not a global minimum; objective evaluations are expensive; path-level clearance is a trial penalty and the final independent validator is authoritative; results depend on the illustrative planning limits.
- Evaluate CasADi/IPOPT in a bounded experiment only after the vehicle and track interfaces are stable; record solver metadata and validate every candidate lap in the authoritative simulation.
- Acceptance: valid laps on simple test circuits; optimised time is compared with a baseline and no improvement is claimed without measurement.

### M5 — Telemetry and comparison
- Show the vehicle, line, speed, lap time and basic telemetry in the browser.
- Compare baseline and optimised runs.
- Acceptance: displayed values agree with backend run data and can be reproduced.
- **Physics and setup progression, first slice:** add optional longitudinal road load to the kinematic sandbox. Model aerodynamic drag as proportional to speed squared and tyre rolling resistance on level ground. Feed forward the expected loss at the target speed so steady-speed pedal telemetry reflects the throttle used to maintain it. Keep the historical benchmark vehicle's road load disabled and calibrate the new illustrative setup separately. Verify coastdown, steady-speed throttle, and Python/browser parity. [NASA drag equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/) · [EPA coastdown road-load analysis](https://www.epa.gov/sites/default/files/2020-05/documents/sae-2020-01-1064-use-trans-data-isola-indiv-loss-coastdown-road-load-coeff.pdf)
#### Multi-car physics roadmap

Use the Miata and RB19 as the first two validation cases. Each new class brings a reference preset and a validation report. Keep driver preferences portable across classes and learn corner corrections separately for each car, circuit and line.

1. **Track geometry (browser speed planner implemented).** Estimate curvature over adaptive distances in metres. Verify known radii on the circle and oval, then inspect tight turns and linked bends on mapped circuits.
2. **Wheel grip prediction (browser implemented).** Share load transfer, combined tyre limits and driven-wheel allocation between planning and simulation. Test both low-aero and high-downforce cases.
3. **Braking and corner speed (browser implemented).** Compute braking points from speed, available forces and the path ahead. Let drivers choose a safety margin and evaluate entry, minimum and exit speeds.
4. **Line optimization.** Search entry, apex and exit positions per corner and score linked turns together. Account for vehicle width when checking clearances.
5. **Tyres and controls.** Add nonlinear slip, wheel rotation, brake bias and actuator response. Configure front, rear or all-wheel drive and available driver aids per vehicle.
6. **Class-specific systems.** Add suspension response and aero maps where data supports them. Enable hybrid deployment and DRS only on equipped cars. Model fuel and tyre state for longer sessions.

Port the adaptive controller to the Python benchmark and compare traces before replacing historical parity fixtures. For each change, compare reproducible skidpad, acceleration, braking and corner-exit cases for both reference cars. Check sensitivity to ballast, tyre grip and applicable setup controls. Preserve Python/browser parity for shared models. Validate against independent measurements and report uncertainty.

#### Replay vehicles

The map uses each run's vehicle ID to draw a top-down roadster or open-wheel car in the run colour. Generic cars cover older replays and unrecognized presets. Marker sizes prioritize visibility and do not define track limits.

### M6 — RL integration
- **M6.1 (implemented):** headless fixed-step driving episodes using the kinematic bicycle step on validated, calibrated tracks. Episodes report signed centreline progress, detect directed crossings of the finite start/finish gate, and interpolate lap time within the simulation step. They terminate on lap completion, swept rear-axle departure from the corridor, or the step limit. The analytic circle and oval cover progress, lap completion, gate handling, and corridor departures. Progress uses nearest-centreline projection and can be ambiguous on tracks with nearby sections. Lap completion uses net gate crossings independently of that projection.
- **M6.2 (implemented):** `DrivingEnv` wraps the headless episode with seeded reset, bounded continuous actions, track-relative observations and progress rewards. Validate the Gymnasium contract and deterministic lap outcomes on the circle and oval.
- **M6.3 (first benchmark implemented):** train a shared policy on the analytic circle and oval and evaluate it alongside the M4.1 centreline feedback baseline. Use separate seeded starts for checkpoint selection and final evaluation. Compare completion across all trials and lap times among valid completions. This benchmark covers the two training circuits and their initial-state variation.

### M7 — Image tracing and quality improvements
- Support image references and manual boundary tracing robustly; evaluate assisted extraction later.
- Improve editing, calibration feedback, saving, errors and usability.
- Acceptance: tracks from different authoring modes produce the same normalised geometry contract.

### M8 — Shared driver leaderboard (planned)

- Rank completed laps in separate leaderboards by track, car, allowed setup, and simulator version. Use a standard start and publish the rules for each category.
- Submit a named driver configuration and reproduce the lap in an authoritative verifier. Check the track boundaries, start procedure, and finish crossing before recording a time.
- Link entries to a replay with the driven line, pedals, speed, and learned corner settings so players can see where a driver gained time.
- Add signed-in profiles and submissions after the local driver workflow and replay verification are stable.

Milestones can be reordered only with a stated reason. Do not implement the entire roadmap in one pass.

## 11. Testing and quality gates

- Unit-test geometry, coordinate transforms, unit conversions and lap timing.
- Test schema-version rejection, unknown-field rejection and JSON round-trip behavior.
- Test calibration with known distances, forward/inverse transforms and missing/invalid calibration.
- Test closed boundaries, self-intersections, inner/outer ordering, corridor width and start/finish faults.
- Test derived-centerline continuity and ensure unsupported non-convex corridors are not marked simulation-ready.
- Test analytic circle/oval lengths, widths and curvature within documented numerical tolerances; derive tolerances from discretization rather than tightening them arbitrarily.
- Test deterministic physics with fixed initial states and inputs.
- Test dynamic-model slip-angle signs, understeer/oversteer response, low-speed transitions, RK4/Euler comparison, timestep convergence and long-run numerical stability.
- Test baseline path closure and arc length, speed-profile limits and convergence, flying-lap timing, independent feasibility and corridor containment on the analytic circle and oval.
- Test racing-line spline closure, boundary constraints, self-intersection, offset folding, corridor clearance, deterministic SLSQP, baseline fallback and independently validated lap-time comparison.
- Test geometric versus direct lap-time objective selection, direct-objective convergence/fallback, objective evaluation counts, runtime bounds, baseline fallback and improvement-threshold behaviour.
- Test track validation for invalid geometry and boundary departures.
- Test optimiser feasibility independently of its objective score.
- Test API data contracts and schema validation.
- Use integration tests before RL training.
- Include a simple known track fixture with explicit dimensions.
- Record known limitations and avoid fabricating benchmark results.
- Review dependency licences, provenance and attribution before copying or porting third-party code.

## 12. Collaboration and coding-agent rules

When implementing:
1. Read this blueprint and relevant existing files first.
2. State the current milestone and the smallest proposed change.
3. Do not implement future milestones without approval.
4. Do not add a dependency without explaining the need and alternatives.
5. Do not create unnecessary abstractions, folders or modules.
6. Keep physics independent from rendering and RL.
7. Run relevant tests and report actual results; never claim tests passed if they were not run.
8. If a design decision materially conflicts with this blueprint, explain the trade-off and ask before proceeding.
9. At the end of each milestone, summarise files changed, behaviour implemented, tests run, known limitations and the next proposed step.
10. Treat this document as a living specification; propose edits when implementation reveals a meaningful need, rather than silently changing core assumptions.
11. Use existing implementations as references first. Before copying or porting code, verify its licence, provenance, compatibility and attribution requirements, and record the decision in `DEPENDENCIES.md`.
12. Do not reuse unlicensed code. LGPL/EPL/MPL code requires a specific integration decision and legal review before it enters the core.
13. Do not introduce an external simulator or physics engine as the authoritative core without new evidence that its benefits outweigh integration and physics-consistency costs.
14. Keep milestone changes separate and reviewable; do not mix M0 cleanup, M1.1 track work and later experiments in one change set.
15. Do not claim optimality or real-world physical accuracy beyond what tests establish.

## 13. First implementation task

Do not begin by building the full UI, RL agent or optimiser.

First inspect the repository and propose a minimal M0 project skeleton and dependency plan. Preserve Git history. Identify which existing files should be retained, revised or removed. Wait for approval before destructive cleanup or broad implementation.
