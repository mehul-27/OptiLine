# OptiLine

OptiLine is a browser-based 2D vehicle-dynamics and racing-line optimisation simulator. It combines track authoring and calibration, deterministic vehicle simulation, racing-line optimisation, and reinforcement-learning experiments.

The backend implements track geometry, vehicle dynamics, racing-line optimisation, headless driving episodes, and a Gymnasium environment. The browser replay viewer displays recorded vehicle motion and pedal commands on the corrected circuits.

## Documentation

- [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) — authoritative specification, milestones, and acceptance criteria.
- [decisions.md](decisions.md) — concise reasons for RL sequencing and environment design.
- [RULES.md](RULES.md) — architectural and change-management rules.
- [DEPENDENCIES.md](DEPENDENCIES.md) — adopted, deferred and rejected dependencies with licences.

## Prerequisites

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- Node.js 22.12 or newer and npm for the replay viewer

## Backend setup

```bash
cd backend
uv sync
```

Run the quality gates:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

Apply formatting with `uv run ruff format .`.

## Replay viewer

```bash
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite. Select a corrected circuit and choose the saved seven-track PPO agent, the 12 m/s baseline, or the 32 m/s baseline. Play pauses and resumes, Stop pauses and resets to the start, and Rewind returns to the start at the current play state. The scrubber controls both the car and the accelerator and brake readouts.

The viewer ships seed-`230000` recordings and reads them directly in the browser. To regenerate them with the saved seven-track checkpoint and its training manifest, run from `backend`:

```bash
uv run --locked --group training python scripts/export_ui_replays.py
```

Each frame records the pose and speed at its timestamp. The pedal values show the normalized commands applied during the preceding 0.1 s interval. Run `npm run build` from `frontend` to type-check and build the static site.

## Live sandbox

Use **Browse circuits** to search the [2026 F1 calendar](https://www.formula1.com/en/racing/2026) by round, venue or country. Round 16 uses [Sepang for the Bahrain GP in Malaysia](https://www.formula1.com/en/latest/article/formula-1-and-fia-confirm-malaysia-will-join-the-2026-calendar-as-host-venue-for-the-bahrain-grand-prix.6lL7vjFEM2VVynRHvg1TCf). Sakhir, Jeddah, Circle R50 and Oval 100×60 are extras. Share the selected circuit using the browser URL, for example `?mode=sandbox&track=japan`.

Silverstone and Monaco retain their existing mapped fixtures. Madrid uses [municipal geometry](docs/madrid.md). Other new circuits use [Tomislav Bacinger’s MIT-licensed routes](frontend/public/circuits/source/README.md). The imports use an estimated 12 m width, provisional timing gates and flat road surfaces. Circuit revisions can differ from the race weekend. Suzuka uses continuity along the path to distinguish the two decks.

To regenerate the 22 GeoJSON-derived routes, run `python tools/generate_f1_circuits.py` from the repository root. From `frontend`, run `npm run circuits:outlines` after changing layouts, then `npm run circuits:check` to run both preset cars on every circuit. The output gives simulated length in km, Miata time and RB19 time.


Choose **Live sandbox** in the viewer and select **Run comparison** to drive the 2024 Mazda MX-5 Miata Sport with and without 75 kg of centred ballast. Both setups start from seed `230000`. Simple view uses the vehicle’s performance and shows the car’s weight and basic lap telemetry. Advanced lets you set an optional speed limit and change ballast, drag, tyre grip, downforce, and gearing. It also shows gear, RPM, signal traces, and individual wheel loads. The map shows B’s time gap to A at their shared track position.

Choose **Single lap** to simulate one setup. **Follow lap** follows the car at track-width scale, and **Full track** shows the whole circuit and driven line in one fixed view. In either view, hover over a turn to highlight its road surface, then click to lock the camera there and jump to the closest pass to the inside edge. The chart under the map shows the car’s position across the track, and **Match distance** aligns comparison runs along the circuit.

The four-wheel planar model applies engine torque at the rear tyres. It uses Mazda’s published curb mass, static weight split, geometry, engine anchors, and gearbox ratios, with estimates for tyre and aerodynamic properties and torque between the published points. The simulated driver shifts automatically. Short gearing is an experimental final-drive ratio. Point ballast at the centre of gravity increases the mass and rolling resistance force while keeping the static weight split and yaw inertia fixed. [Mazda specification deck](https://filecache.mediaroom.com/mr5mr_mazdausa2/223524/download/2024%20MX-5%20Spec%20Deck.pdf#page=10)

The model checks straight-line top speed against the comparable UK 2.0-litre roadster. The tyre grip estimate is informed by skidpad data from the US soft-top Club. Each tyre gains combined force less quickly as its vertical load rises. The curve uses a published passenger-tyre fit with fixed stock reference loads as a proxy for the Sport tyres. Advanced shows each wheel’s vertical load, force capacity, and grip used. Silverstone speeds reflect the simulated path and braking points. [Mazda UK specifications](https://media-assets.mazda.eu/raw/upload/mazdauk/globalassets/uk/pdfs/fy159/p2/4.09.24/mx-5/mx-5-price-and-spec-sept-2024.pdf#page=19) · [MotorTrend road test](https://www.motortrend.com/reviews/2024-mazda-mx-5-miata-rf-club-first-test-review) · [Passenger-tyre fit](https://doi.org/10.3390/app152212269)

Choose **2023 Red Bull Racing RB19** from the **Car** menu and run a lap to inspect the simulated line. **Full track** shows the complete path and the turn views show entry, apex, and exit telemetry. The reference car uses published mass and powertrain architecture alongside estimated gearing, slick grip, and fixed aero. Its profile shows Verstappen’s qualifying lap and speed-trap results for comparison with the simulated driver. [Honda RB19 technical profile](https://global.honda/en/F1/machine/2023_RedBullRB19/) · [FIA Silverstone qualifying](https://www.fia.com/events/fia-formula-one-world-championship/season-2023/british-grand-prix/qualifying-classification)

Open **Driver lab** in the sandbox to create and name drivers, adjust their grip and previews, and test them against the preset driver. All 27 layouts support either car. **Advanced** lets you change the car setup used for a test or a training session.

Browser runs and training estimate curvature on the selected line, predict load transfer at all four wheels, and work backwards from bends to find braking points. Brake preview adds a speed-dependent margin. Tyre use sets a cornering target, and a lightly loaded inside wheel can limit it. Existing drivers may benefit from retesting their saved corner adjustments.

Run `npm run compare:planners` in `frontend` to compare the historical and adaptive controllers with identical setups on the original four benchmark circuits. The Python benchmark and exported snapshots still use the historical controller.

In **Single lap**, select a saved **Driver** to run with that profile and its corner memory for the current car and track. **Compare runs** lets you choose a driver independently for Run A and Run B, including the preset driver.

Select **Learn corners** to lower the driver’s speed target near an off-track incident and try faster targets in individual turns after a clean lap. **Tune driver settings** searches the global controls you select. **Use best driver** saves the tested settings and the exact corner targets that produced the best replay. Named drivers are stored in the browser, and each driver’s corner memory is scoped to the selected car and circuit.

Choose **Wide entry** or **Late apex** under **Racing line**, or select **Search racing lines** and click **Compare lines** to test the alternatives on the same car. **Use best driver** saves the selected line for future laps. Corner speed adjustments are kept separately for each line. In the replay, select a turn to compare entry, minimum, apex, and exit speeds from both runs.

For a failed run, select **Inspect track exit** to pause and zoom to the recorded departure. Compare speed with the target, then check brake, steering, and tyre grip to decide what to try next. Training history keeps the distance and turn for each off-track attempt.

Python supplies the circuit geometry and reference laps. The frontend tests check poses, progress, lap times, pedal commands, grip use, and terminal events against the Python reference data. To regenerate the inputs and reference results, run `uv` from `backend`.

```bash
uv run --locked python scripts/export_browser_sandbox.py
```

For Vercel, use `frontend` as the project root with the Vite preset. The build produces the browser worker and static assets in `dist`. [Vite deployment guide](https://vercel.com/docs/frameworks/frontend/vite)

## Repository layout

```text
backend/            Python package and tests
backend/src/optiline/core/track/
                    Track schema, geometry, calibration, validation and I/O
backend/src/optiline/core/vehicle/
                    Kinematic/dynamic configuration, state and control types
backend/src/optiline/core/simulation/
                    Fixed-step kinematic and dynamic single-track simulations
backend/src/optiline/core/planning/
                    Centreline path, speed profile, lap timing, validator and
                    geometric racing-line optimiser
backend/src/optiline/rl/
                    Headless episodes and Gymnasium environment
frontend/           React + TypeScript replay viewer
DEPENDENCIES.md     Dependency and licence register
PROJECT_BLUEPRINT.md
decisions.md
RULES.md
```

## Development rules

Read `PROJECT_BLUEPRINT.md` before changing architecture. Implement only the current milestone, explain new dependencies, keep physics independent of rendering and RL, and report the tests actually run. Internal calculations use SI units; display conversions belong in the UI.

## Status

M1.1 covers the versioned track schema, known-distance calibration, core geometry validation and analytic fixtures. It supports corridors whose derived nearest-point centerline is continuous; detected centerline discontinuities are not simulation-ready. M2.1 adds a deterministic, configuration-driven rear-axle kinematic bicycle. M3.1 adds a six-state rear-axle dynamic single-track model with linear cornering stiffness, a smooth low-speed kinematic/dynamic blend, and both RK4 and semi-implicit Euler integration; RK4 is selected for accuracy. The dynamic state uses rear-axle velocities; its longitudinal control is an acceleration-equivalent force command, not a realised acceleration. M4.1 adds a validated-centreline baseline path, arc-length/curvature data, a configurable planning-limit contract, a cyclic forward/backward flying-lap speed profile, deterministic lap timing and an independent corridor/feasibility validator. The initial `4.0 m/s^2` lateral limit is illustrative, not a tyre-grip prediction. M4.2 adds a periodic B-spline lateral-offset racing line, boundary-constrained minimum-curvature SLSQP optimisation, M4.1 speed-profile reuse, independent racing-line validation and deterministic baseline fallback. M4.3 adds a selectable direct lap-time objective that evaluates candidates through the unchanged M4.1 speed profile; `curvature_energy` remains the default objective, preserving M4.2 behaviour. A candidate is selected only if independently feasible and at least `0.01 s` faster under the M4.1 assumptions, using a configurable reporting threshold; direct lap-time optimisation is local and not a global minimum-lap-time claim. Nonlinear tyres, load transfer, downforce, global minimum-lap-time optimisation and the track editor remain planned. No licence has been selected yet.

## Gymnasium environment

M6.2 wraps the M6.1 headless episode in `DrivingEnv`. Pass a calibrated, validated `Track` and a kinematic `VehicleConfig`. The action contains normalized steering and signed acceleration or braking. The environment returns track-relative observations, rewards signed lap progress, and reports lap completion, departure, or the step limit.

```python
import numpy as np

from optiline.rl.env import DrivingEnv

env = DrivingEnv(track, vehicle, dt_s=0.05, max_steps=10_000)
observation, info = env.reset(seed=7)
action = np.array([0.0, 0.5], dtype=np.float32)
observation, reward, terminated, truncated, info = env.step(action)
```

`reset(options={"initial_state": state})` accepts a `VehicleState` for controlled rollouts.

## Circuit layouts and benchmark history

The [mapped circuit fixtures](backend/tests/fixtures/track/mapped_sources/README.md) use published outlines of the Silverstone Grand Prix layout, Circuit de Monaco and Spa-Francorchamps, scaled to their published lap lengths. The simulator uses flat geometry, constant-width corridors and gates placed approximately on the timing straights.

The historical training and held-out runs used the original hand-drawn `*_simple.json` fixtures. [The frozen mapped-circuit benchmark](#frozen-mapped-circuit-benchmark) evaluates the six saved checkpoints on the corrected fixtures.

## First agent benchmark

From `backend`, run the CPU training and evaluation with the locked training group.

```bash
uv run --locked --group training python scripts/train_first_agent.py
```

The script starts one policy from centreline-controller demonstrations and fine-tunes it with PPO. It selects a checkpoint with validation starts and evaluates both the selected policy and the baseline on 20 separate paired starts per track. `data/rl/first_agent/` contains the selected `policy.zip` and `evaluation.json` with settings and per-trial results.

The first run collected 32,768 PPO steps and selected the 24,576-step checkpoint. The baseline follows the M4.1 centreline speed profile in the same kinematic simulator. The evaluation varies starting states on the two training tracks.

| Track | Agent completions | Agent mean lap | Baseline completions | Baseline mean lap |
| --- | ---: | ---: | ---: | ---: |
| Circle | 20/20 | 26.653 s | 20/20 | 26.617 s |
| Oval | 20/20 | 33.826 s | 20/20 | 34.027 s |

To fine-tune the saved checkpoint with the ellipse and evaluate all three methods on fresh paired starts, run these from `backend`.

```bash
uv run --locked --group training python scripts/retrain_with_ellipse.py
uv run --locked --group training python scripts/evaluate_retrained_agent.py
```

`data/rl/three_track_retraining/` contains the fine-tuned checkpoint, validation manifest, per-trial comparison, and checkpoint trajectories used for the recording.

For the four-track continuation and paired comparison, run these from `backend`.

```bash
uv run --locked --group training python scripts/retrain_with_clover.py
uv run --locked --group training python scripts/evaluate_four_track_retraining.py
```

These scripts verify the saved checkpoints and write the new policy, validation manifest, per-trial comparison, and recording trajectories to `data/rl/four_track_retraining/`.

For the five-track continuation with the simplified Silverstone circuit, run these from `backend`.

```bash
uv run --locked --group training python scripts/retrain_with_silverstone.py
uv run --locked --group training python scripts/evaluate_five_track_retraining.py
```

The new checkpoint, five-way comparison, and recording trajectories are generated in `data/rl/five_track_retraining/`.

The Silverstone continuation ran for 81,920 additional PPO steps and selected the 40,960-step checkpoint using validation starts. All five methods completed 20/20 laps on each circuit using held-out paired seeds `16000`–`16019`. Mean valid lap times are in seconds.

| Track | Five-track agent | Four-track agent | Three-track agent | Original agent | Centreline baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Circle | 26.645 | 26.641 | 26.676 | 26.669 | 26.634 |
| Oval | 33.819 | 33.786 | 33.815 | 33.840 | 34.043 |
| Ellipse | 30.398 | 30.375 | 30.366 | 30.396 | 30.433 |
| Clover | 39.125 | 39.172 | 39.284 | 39.386 | 40.353 |
| Silverstone | 58.337 | 58.525 | 58.894 | 59.118 | 61.726 |

Compared with the four-track checkpoint, the five-track policy improved on clover and Silverstone and was slightly slower on circle, oval, and ellipse. The five-track policy trained on all five geometries; the comparison holds out starting states.

## Frozen Monaco benchmark

The Monaco fixture is a 676 m clockwise schematic with an 8 m corridor. The evaluator verifies the four saved checkpoints and pairs their starts with the same M4.1 centreline baseline. From `backend`, with the four checkpoint runs in `data/rl`, run:

```bash
uv run --locked --group training python scripts/evaluate_monaco.py
```

The evaluator writes the paired results and the seed-`17000` replay trajectory to `data/rl/monaco/`.

On the unseen schematic, all five methods completed 20/20 valid laps on paired seeds `17000`–`17019` before any Monaco training.

| Method | Mean lap | Valid lap range |
| --- | ---: | ---: |
| Five-track agent | 60.498 s | 60.337–60.637 s |
| Four-track agent | 60.688 s | 60.530–60.831 s |
| Three-track agent | 61.027 s | 60.849–61.179 s |
| Original agent | 61.251 s | 61.082–61.414 s |
| Centreline baseline | 65.742 s | 65.622–65.891 s |

## Six-track fine-tuning

From `backend`, continue the verified five-track checkpoint with Monaco added and compare the result with all four saved policies and the baseline.

```bash
uv run --locked --group training python scripts/retrain_with_monaco.py
uv run --locked --group training python scripts/evaluate_six_track_retraining.py
```

The six-track checkpoint, validation manifest, per-trial comparison, and recording trajectories are written to `data/rl/six_track_retraining/`.

Validation selected the 98,304-step checkpoint. All six methods completed 20/20 laps on every circuit using paired seeds `18000`–`18019`. Mean valid lap times are in seconds.

| Track | Six-track agent | Five-track agent | Four-track agent | Three-track agent | Original agent | Centreline baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | 26.675 | 26.667 | 26.663 | 26.697 | 26.691 | 26.652 |
| Oval | 33.757 | 33.842 | 33.808 | 33.836 | 33.862 | 34.059 |
| Ellipse | 30.377 | 30.419 | 30.396 | 30.387 | 30.417 | 30.446 |
| Clover | 39.039 | 39.143 | 39.191 | 39.302 | 39.405 | 40.365 |
| Silverstone | 58.226 | 58.359 | 58.550 | 58.917 | 59.141 | 61.743 |
| Monaco | 60.414 | 60.548 | 60.736 | 61.075 | 61.300 | 65.792 |

The six-track agent improved mean lap time on five circuits compared with the five-track checkpoint. Circle was 0.008 seconds slower. The comparison holds out starting states on the six training geometries.

## Frozen Spa-Francorchamps benchmark

From `backend`, compare all five saved policies with the M4.1 centreline baseline on the compact Spa schematic.

```bash
uv run --locked --group training python scripts/evaluate_spa.py
```

The evaluator uses paired seeds `19000`–`19019` and writes the comparison and seed-`19000` replay trajectory to `data/rl/spa/`.

On the 901 m flat Spa schematic, all six methods completed 20/20 valid laps before any Spa training.

| Method | Mean lap | Valid lap range |
| --- | ---: | ---: |
| Six-track agent | 80.485 s | 80.346–80.643 s |
| Five-track agent | 80.701 s | 80.549–80.849 s |
| Four-track agent | 81.015 s | 80.849–81.154 s |
| Three-track agent | 81.576 s | 81.391–81.705 s |
| Original agent | 81.917 s | 81.765–82.052 s |
| Centreline baseline | 86.905 s | 86.752–87.058 s |

## Seven-track fine-tuning

From `backend`, continue the six-track checkpoint with Spa added and compare the result with the five saved policies and the baseline.

```bash
uv run --locked --group training python scripts/retrain_with_spa.py
uv run --locked --group training python scripts/evaluate_seven_track_retraining.py
```

The selected checkpoint, validation manifest, per-trial comparison, and recorded checkpoint trajectories are written to `data/rl/seven_track_retraining/`.

The run collected 114,688 additional PPO steps and selected the 57,344-step checkpoint on validation. All seven methods completed 20/20 laps on every circuit using paired seeds `200000`–`200019`. Mean valid lap times are in seconds.

| Track | Seven-track agent | Six-track agent | Five-track agent | Four-track agent | Three-track agent | Original agent | Centreline baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | 26.682 | 26.641 | 26.633 | 26.629 | 26.664 | 26.657 | 26.598 |
| Oval | 33.800 | 33.722 | 33.806 | 33.773 | 33.801 | 33.826 | 34.004 |
| Ellipse | 30.401 | 30.342 | 30.385 | 30.362 | 30.354 | 30.383 | 30.397 |
| Clover | 39.045 | 39.005 | 39.109 | 39.159 | 39.270 | 39.371 | 40.319 |
| Silverstone | 58.080 | 58.198 | 58.336 | 58.524 | 58.894 | 59.117 | 61.695 |
| Monaco | 60.294 | 60.387 | 60.525 | 60.713 | 61.051 | 61.273 | 65.741 |
| Spa | 80.369 | 80.475 | 80.691 | 80.998 | 81.561 | 81.901 | 86.873 |

The seven-track policy was faster on Silverstone, Monaco, and Spa than the six-track checkpoint, and slower on the other four circuits. The final comparison holds out starting states across the seven training geometries.

## Frozen mapped-circuit benchmark

From `backend`, evaluate the six saved checkpoints and the M4.1 centreline controller on the corrected Silverstone, Monaco, and Spa fixtures.

```bash
uv run --locked --group training python scripts/evaluate_mapped_circuits.py
```

Each method uses the same 20 gate starts per circuit, seeds `230000`–`230019`, with the benchmark vehicle, a 0.1 s timestep, and a 900 s episode limit. The evaluator checks the checkpoint lineage and writes fixture and checkpoint hashes, per-trial results, and seed-`230000` replay trajectories under `data/rl/mapped_circuits/`.

Every method completed **20/20 laps on each circuit**. All 420 episodes finished without a departure or timeout. The table shows mean completed-lap time in simulated seconds.

| Method | Silverstone | Monaco | Spa-Francorchamps |
| --- | ---: | ---: | ---: |
| Original agent | 493.792 | 284.430 | 587.929 |
| Three-track agent | 493.929 | 284.187 | 588.060 |
| Four-track agent | 492.284 | 282.924 | 585.990 |
| Five-track agent | 492.085 | 282.742 | 585.728 |
| Six-track agent | 492.014 | 282.376 | 585.626 |
| Seven-track agent | 491.886 | 282.217 | 585.492 |
| Centreline baseline | **491.636** | **281.104** | **584.784** |

The seven-track checkpoint led the saved agents on all three circuits. Its mean paired laps were 0.250 s, 1.113 s, and 0.708 s slower than the centreline baseline on Silverstone, Monaco, and Spa, respectively.

## Baseline speed-cap sweep

The sweep changes the centreline controller's speed ceiling and the simulator's maximum speed together. The controller, acceleration and braking limits, fixtures, 0.1 s timestep, and 900 s episode limit stay fixed.

All six caps from 12 to 32 m/s in 4 m/s steps passed all four paired starts on each circuit. **32 m/s (115.2 km/h)** was the highest tested cap. To reproduce the screen and confirmation from `backend`, run:

```bash
uv run --locked python scripts/sweep_mapped_speed_caps.py
uv run --locked python scripts/sweep_mapped_speed_caps.py --caps 32 --starts 20
```

The script writes per-circuit reports and trial telemetry to `data/rl/mapped_speed_sweep/`.

The baseline completed 20/20 laps on each circuit at 32 m/s. The 12 m/s reference uses the centreline laps from the frozen mapped-circuit benchmark with the same fixture hashes and paired starts. Time and telemetry columns average completed laps.

| Circuit | Mean at 12 m/s (s) | Mean at 32 m/s (s) | Below 95% of 32 m/s | Braking at 32 m/s |
| --- | ---: | ---: | ---: | ---: |
| Silverstone | 491.636 | 228.836 | 60.5% | 25.0% |
| Monaco | 281.104 | 158.660 | 81.1% | 31.1% |
| Spa-Francorchamps | 584.784 | 256.995 | 51.8% | 22.5% |

Braking counts steps with a braking command of at least 0.30 m/s². The higher cap also changes Gymnasium's speed observation, which divides the car's speed by its cap. A frozen policy's higher-cap results therefore measure transfer to a changed operating range.
