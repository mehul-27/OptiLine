# OptiLine decisions

## Headless episodes

- **Do RL groundwork before the telemetry UI.** The backend can verify track progress and lap endings directly.
- **Run episodes through the existing kinematic bicycle model.** This keeps physics and corridor checks consistent with the headless simulator.
- **Use circle and oval fixtures.** Their known geometry makes progress, finish crossings, and departures repeatable.

## Gymnasium environment

- **Wrap `DrivingEpisode` in `DrivingEnv` and support an optional initial state.** Gymnasium supplies the standard API and seeding, while a supplied state makes controlled tests repeatable.
- **Use two continuous actions in `[-1, 1]`.** Normalized steering and signed acceleration or braking map directly to each vehicle's configured limits.
- **Use five bounded track-relative observations.** Speed, lateral offset, heading encoded as sine and cosine, and curvature 10 m ahead provide local driving cues on comparable scales.
- **Reward signed progress, charge a small step cost, and score the outcome.** Normalized progress makes the reward comparable across track lengths, while the finish bonus and departure penalty favour valid laps.
- **Terminate on a finish or departure and truncate on the step limit.** The distinction tells a future learning algorithm whether the episode ended because of a driving outcome or a time budget.
- **Verify the wrapper before training.** The Gymnasium checker and deterministic laps exercise the interface and reward before a policy depends on them.

## First trained policy

- **Train one policy on both tracks, starting from centreline-controller demonstrations and fine-tuning with PPO.** Demonstrations give the policy initial steering and speed control while PPO uses the environment reward to improve its rollouts.
- **Keep Stable-Baselines3 and CPU PyTorch in the optional training group.** Core simulator users can install the regular backend dependencies while training uses a locked CPU setup.
- **Use the existing centreline speed plan in a closed-loop baseline.** Rolling the baseline through `DrivingEnv` lets both methods use the same vehicle, 0.1 s timestep, and finish and departure rules.
- **Separate demonstrations, PPO starts, validation, and final evaluation.** Choose a checkpoint by validation completion count and then mean reward, and pair both methods on the same 20 final start states per track.
- **Vary starting position, heading, and speed at the gate.** These trials measure robustness to starting conditions on the two training circuits.
- **Count all trials in completion rates and time only valid laps.** This keeps failures visible and avoids assigning lap times to departures or timeouts.

## Unseen track and training recording

- **Hold out a 70 × 40 m semi-axis ellipse and verify the original checkpoint before loading it.** The ellipse exposes the frozen policy to continuously changing curvature on a geometry outside its circle and oval training set.
- **Keep the centreline controller, vehicle, timestep, and episode rules from the first benchmark.** Pair both methods on 20 new seeded gate starts so differences are measured under the same conditions.
- **Record a separate reproduction of the original training after running the frozen evaluation.** Fixed-seed rollouts at policy checkpoints show how driving changes while the original model and the unseen-track comparison remain intact.

## Three-track fine-tuning

- **Continue from the saved policy and its PPO optimizer.** A separate output checkpoint preserves the two-track policy as a direct comparison.
- **Use two rollout workers per circuit.** Equal step exposure gives the ellipse training time while keeping the circle and oval in the mix.
- **Select by validation lap completion, then mean valid lap time.** This prioritises reliable laps and measures speed among checkpoints with equal completion counts.
- **Evaluate all three methods on 20 fresh paired starts per track.** The saved policy, fine-tuned policy, and centreline baseline face identical initial states and simulation rules.
- **Replay the saved policy and each fine-tuning checkpoint at the same validation start.** The three panels make changes in driving visible across circuits and identify the selected checkpoint.

## Harder unseen circuit

- **Freeze the 439 m clover circuit before running the policies.** Its 11 m corridor, tighter curvature, and alternating bend directions introduce steering reversals beyond the circle, oval, and ellipse used in training.
- **Evaluate both saved checkpoints and the same centreline controller on 20 fresh paired starts.** The checkpoint hashes, vehicle limits, timestep, and episode rules keep the comparison tied to the same conditions without more training.
- **Replay seed `13000` on a shared clock.** Choosing the first test seed in advance avoids picking a favourable run, and freezing each car at its termination makes departures and finishes visible.

## Four-track fine-tuning

- **Continue from the three-track checkpoint and its PPO optimizer.** This adds clover experience to the latest policy and leaves both saved checkpoints available for comparison.
- **Use two rollout workers per track for 65,536 additional steps.** Equal exposure adds clover training while keeping the circle, oval, and ellipse in the rollout mix.
- **Select from four checkpoints using 16 separate validation starts.** Rank by completion first and mean valid lap time second, then compare all four methods on fresh paired seeds `14000`–`14019` per track.
- **Record all four tracks from the starting policy through each checkpoint.** Reusing one validation start per track makes the handling changes visible under the same initial conditions.

## Silverstone and policy history

The named-circuit benchmark decisions below describe the original hand-drawn fixtures.

- **Build a compact Silverstone-inspired fixture with original geometry.** It keeps the clockwise layout, linked bends, and long straights while fitting the existing simulator time budget. [Official circuit map](https://www.silverstone.co.uk/sites/default/files/pdf/SF%20Accessibility%20Guide%202024%20v2.pdf#page=2)
- **Freeze the circuit and all three checkpoint hashes before evaluation.** The same centreline controller and 20 paired starts let us measure the saved policies on a new geometry before further training.
- **Replay the first paired Silverstone start, seed `15000`.** Choosing the seed before evaluation makes the video traceable to an exact benchmark trial.
- **Replay the original untrained and demonstration stages alongside the three saved policies.** Matching the circle and oval starts across milestones shows where behaviour changed without mixing track layout and starting-state effects.

## Five-track fine-tuning

- **Continue from the four-track checkpoint and add Silverstone.** Two rollout workers per circuit give all five tracks equal exposure during 81,920 additional PPO steps.
- **Select among four checkpoints on 20 separate validation laps.** Completion takes priority over mean valid lap time, and the final comparison uses a fresh set of paired starts for all five methods.
- **Record one fixed start per track at each checkpoint.** This provides a consistent view of the saved policy and the fine-tuning stages on all five circuits.
- **Publish source, fixtures, decisions, and benchmark summaries on GitHub `main`.** Generated policies, raw rollout logs, and media use the workspace data directory so the project history stays focused on reproducible inputs and results.
- **Preserve benchmark fixture bytes in Git.** Checkpoint manifests fingerprint exact JSON bytes, so checkout line-ending conversions would change the recorded hashes.

## Unseen Monaco benchmark

- **Use a compact Monaco-inspired schematic.** The hairpin, tunnel approach, and harbour complex preserve the street circuit’s character within OptiLine’s fixed episode budget. [Formula 1 circuit guide](https://www.formula1.com/en/latest/article/circuit-guide-everything-you-need-to-know-about-the-circuit-de-monaco.vFsmfGHr6RWyLFtxi58wi)
- **Freeze Monaco and verify all four checkpoint hashes before driving it.** Paired starts `17000`–`17019` and the existing centreline controller make the comparison repeatable before retraining.
- **Replay seed `17000` on a shared simulation clock.** A preselected start lets viewers see the same lap conditions for all five methods.

## Six-track fine-tuning

- **Resume the five-track policy and add the frozen Monaco fixture.** Two rollout workers per track give Monaco equal exposure with the five existing circuits over 98,304 additional PPO steps.
- **Select using 24 validation laps and compare on fresh paired starts.** Completion comes first and valid lap time breaks ties. All six methods use seeds `18000`–`18019` in the final comparison.
- **Record each checkpoint from one common start per circuit.** The replay puts the pre-training policy and four fine-tuning stages in the same six-panel view.

## Unseen Spa-Francorchamps benchmark

- **Build a compact Spa-inspired 2D schematic.** The La Source hairpin, Eau Rouge–Raidillon bends, Kemmel Straight, and Bus Stop give the benchmark Spa’s sequence of straights and corners within the fixed episode budget. [Formula 1 circuit guide](https://www.formula1.com/en/latest/article/circuit-guide-everything-you-need-to-know-about-the-circuit-de-spa-francorchamps.pC5N3J3W9LEj8REFvU6FX.pC5N3J3W9LEj8REFvU6FX)
- **Freeze the fixture and verify all five saved checkpoints before running Spa.** The same centreline controller and paired seeds `19000`–`19019` isolate the held-out circuit from any subsequent training.
- **Record seed `19000` on a shared simulation clock.** A preselected start makes the replay directly traceable to the benchmark and lets viewers compare all six methods.

## Seven-track fine-tuning

- **Resume the six-track policy and add the frozen Spa fixture.** Two rollout workers per circuit give Spa equal exposure over 114,688 additional PPO steps.
- **Select by completion and then valid lap time on 28 validation laps.** Final evaluation uses paired seeds `200000`–`200019`, a range outside the training streams and earlier comparisons.
- **Record the starting policy and four checkpoints at the same start on each track.** One repeatable rollout per circuit makes changes during fine-tuning easier to compare.

## Mapped circuit layouts

- **Derive Silverstone, Monaco, and Spa-Francorchamps from published circuit outlines.** The mapped corner sequences and relative distances correct the hand-drawn layouts. The 2D simulator uses synthetic widths and approximate timing gates.
- **Give the mapped layouts new fixture IDs.** The original fixture hashes still identify the geometries used by the saved policies, benchmark results, and replays.

## Frozen benchmark on the mapped circuits

- **Evaluate all six saved PPO checkpoints on the three mapped layouts before retraining.** Checkpoint and fixture hashes tie the comparison to the exact policies and geometry used.
- **Use 20 paired starts per circuit and allow 900 seconds per episode.** Seeds `230000`–`230019` give every method the same starts, and the longer limit accommodates the full-length laps at the existing vehicle's 12 m/s speed cap.
- **Replay seed `230000` on a shared simulation clock at 20× playback.** The first paired trial provides a reproducible comparison, and the accelerated playback fits each full-length lap into 30 seconds or less.

## Baseline speed-cap sweep

- **Vary the speed cap with the controller, vehicle limits, tracks, and paired starts fixed.** This isolates the cap as a factor in lap completion, time, and braking.
- **Screen six caps from 12 to 32 m/s on four starts per circuit, then check the highest passing cap on the full 20-start set.** A common cap keeps the next benchmark comparable across all three circuits.
- **Use 32 m/s for the next frozen-policy test.** The baseline completed all 60 confirmation laps and spent 22.5–31.1% of lap steps issuing a braking command of at least 0.30 m/s².

## Replay viewer

- **Use PITWALL's editorial palette and typography in the planned React, TypeScript, and Vite stack.** The viewer pairs a circuit map with a telemetry panel and uses native controls and SVG for the replay. [PITWALL design reference](https://github.com/mehul-27/PITWALL/blob/main/pitwall/app/static/style.css)
- **Bundle deterministic replay data with the UI.** The browser can scrub exact simulator samples and display the actual accelerator and brake commands from one shared clock.
- **Include both baseline speed caps and the 12 m/s saved PPO run.** The 32 m/s baseline shows more braking while the PPO trace represents its existing benchmark conditions.

## Silverstone browser sandbox

- **Run paired speed-cap experiments with the existing kinematic baseline.** Using one circuit, one start state, and one adjustable parameter makes each lap comparison reproducible.
- **Run the simulator in a Web Worker and reuse the replay player for the results.** Both laps are generated on the visitor's device and share the same playback clock.
- **Verify the browser implementation against Python at 12, 20, and 32 m/s.** The parity checks cover poses, progress, lap timing, and terminal outcomes before the browser model is extended.

## Sandbox road load and drag presets

- **Add drag and rolling resistance to the live sandbox vehicle and compensate for them in the controller.** This makes steady-speed throttle a consequence of the simulation, and preserves the saved zero-road-load benchmarks.
- **Compare standard and low drag at the same speed cap.** The presets isolate aerodynamic drag from the other vehicle settings. Their coefficients are illustrative, with tyre grip and downforce calibration to follow.

## Combined braking and cornering grip

- **Limit each axle’s combined tyre force with a friction circle.** Static axle loads and illustrative grip values let us verify the braking and cornering trade-off before fitting tyre-specific slip curves. [Gäfvert & Svendenius, *Vehicle System Dynamics*, 2005](https://doi.org/10.1080/00423110412331282896) · [Pacejka & Bakker, *Vehicle System Dynamics*, 1992](https://doi.org/10.1080/00423119208969994)
- **Use a grip-aware speed profile on the existing Silverstone path.** A fixed path isolates setup effects, and the acceleration and braking passes account for the grip already needed to turn. [Brayshaw & Harrison, *Journal of Automobile Engineering*, 2005](https://doi.org/10.1243/095440705X11211)
- **Use pure pursuit steering and plan within 40% of the nominal grip envelope.** The old steering controller ran wide at the first fast corner. The new lookahead and conservative speed targets let both settings complete the test lap.
- **Check browser runs against the Python reference and compare telemetry along the lap.** Pose and finish agreement establish parity. Speed, pedal commands, and peak axle grip let us inspect where the setup changes the lap. [Dal Bianco et al., *Journal of Automobile Engineering*, 2018](https://doi.org/10.1177/0954407017728158)
- **Compare μ 0.55 and μ 1.00 at Silverstone with a 32 m/s cap, standard drag, and seed `230000`.** Both finished in 314.497 s and 246.967 s respectively. Peak axle grip under braking was 100.0% and 88.2%.

## Sandbox setup and results

- **Group setup controls by run and keep three metrics per row.** Matching run colours, a lap gap, and consistent spacing make comparisons easier to scan. Show speed in km/h in the interface and use short setup hints so players can experiment immediately.

## Load transfer and downforce

- **Shift vertical load between the axles during braking and acceleration.** A quasi-static bicycle model captures the front-to-rear shift through the centre-of-gravity height and wheelbase without adding suspension states. [Dal Bianco et al., *Journal of Automobile Engineering*, 2018](https://doi.org/10.1177/0954407017728158)
- **Apply speed-squared downforce with a fixed front/rear split.** Feed that load into the per-axle grip limits and the planner. Keep drag independently adjustable so paired Silverstone runs isolate downforce. The settings are illustrative. [Perantoni & Limebeer, *Vehicle System Dynamics*, 2014](https://doi.org/10.1080/00423114.2014.889315)
- **Default to a downforce-only A/B test.** With grip 0.70, standard drag, a 115.2 km/h cap, and seed `230000`, Off (0 m²) ran 282.953 s and High (2.8 m²) ran 274.928 s. High reached 1.76 kN of downforce.

## Four-wheel sandbox and lap delta

- **Resolve forces at four tyre contact points in the live sandbox.** Per-wheel slip angles and normal loads let cornering transfer weight to the outside tyres and change the car’s yaw response. The planar model uses shared front steering and quasi-static load transfer. [Perantoni & Limebeer, *Vehicle System Dynamics*, 2014](https://doi.org/10.1080/00423114.2014.889315)
- **Show B’s time against A at their latest shared distance.** Comparing arrival times at the same track position makes the map delta meaningful during playback and scrubbing. At the finish, use the timed lap gap.
- **Keep the Silverstone Off/High comparison aligned with the previous model.** Both runs use tyre grip 0.70, standard drag, and the same 115.2 km/h cap and start. The illustrative front and rear track widths are 1.60 m and 1.55 m, with 55% of lateral transfer moment assigned to the front.
- **Check wheel-by-wheel telemetry and lap timing against Python.** Off finished in 283.323 s and High in 275.142 s. The timing and each wheel’s load and grip are sampled in the parity tests.

## Engine and gearing

- **Convert engine torque into drive force through the selected gear and final drive.** An illustrative torque curve and automatic shifts make acceleration depend on engine RPM. Both gear setups share the same engine, tyre settings, and aero defaults. [James, Anderson & Da Lio, *IEEE Access*, 2020](https://doi.org/10.1109/ACCESS.2020.2988592)
- **Show gear, RPM, and shift points in the replay.** Compare when each run first reaches 80 km/h, its gear changes, and lap time on the same track and start.
- **Vary only the final drive in the default Silverstone test.** Short (4.8) ran 275.490 s and Long (3.7) ran 275.610 s with standard drag, grip 0.70, High downforce, and the 115.2 km/h cap. From the shared rolling start, they reached 80 km/h in 6.15 s and 6.27 s.

## First named car and setup views

- **Start with the 2024 Mazda MX-5 Miata Sport 6MT.** Mazda publishes its curb mass, weight split, geometry, engine anchors, and gear ratios. A named preset gives future cars the same configuration structure. [Mazda specification deck](https://filecache.mediaroom.com/mr5mr_mazdausa2/223524/download/2024%20MX-5%20Spec%20Deck.pdf#page=10)
- **Apply drive at the rear tyres and place ballast at the centre of gravity.** Point ballast preserves the stock static split and yaw inertia while changing acceleration, load transfer, and rolling resistance. Tyre, aero, inertia, and intermediate torque values use estimates.
- **Default to Simple with a stock-versus-ballast comparison.** Advanced opens per-run setup controls and additional telemetry. Both views share the same settings and replay position.
- **Use 35% of nominal grip for the Miata’s centreline speed targets.** At 40%, both setups ran wide late in the lap. The 35% setting lets the two setups complete a paired test at the same speed cap.
- **Benchmark 0 and 75 kg of ballast on Silverstone.** With stock gearing, grip 0.70, downforce off, a 115.2 km/h cap, and seed `230000`, both finished. The laps took 298.382 s and 298.504 s, with 4.73 s and 4.72 s to reach 80 km/h from the shared rolling start.
- **Plan car-specific racing-line comparison as a later milestone.** Give each car its own optimized path and overlay synchronized corner entry, apex, and exit data so players can see where and why the paths diverge.

## Miata performance limits

- **Default to vehicle performance and keep lower speed limits in Advanced.** The old 115.2 km/h limit was the shared benchmark setting. The Miata now has room to reach the speed allowed by the simulated drivetrain and resistance.
- **Use the comparable 2.0-litre roadster’s published 136 mph (219 km/h) for straight-line calibration.** Fit effective drag area against that speed using the simulated engine and gearbox. [Mazda UK specifications](https://media-assets.mazda.eu/raw/upload/mazdauk/globalassets/uk/pdfs/fy159/p2/4.09.24/mx-5/mx-5-price-and-spec-sept-2024.pdf#page=19)
- **Use the soft-top Club’s 0.92 g skidpad measurement as a grip reference.** The Sport has a different tyre fitment and its grip remains an estimate. Use the circuit geometry and simulated tyres to set corner targets. [MotorTrend road test](https://www.motortrend.com/reviews/2024-mazda-mx-5-miata-rf-club-first-test-review) · [Mazda US specification deck](https://filecache.mediaroom.com/mr5mr_mazdausa2/223524/download/2024%20MX-5%20Spec%20Deck.pdf#page=10)
- **Give the Silverstone controller an 80 m speed preview and 40% grip budget.** Earlier braking and conservative corner targets let both setups finish. Stock reaches 170.0 km/h and sustains a peak 0.89 g over one second on the lap. The straight-line test settles at 219.5 km/h.

## Load-sensitive tyres

- **Use a load-sensitive combined-force limit at each tyre.** A fit to Segel and Ervin’s passenger-tyre data gives a force exponent of 0.893. Use that as a proxy for the Miata Sport and share a fixed reference load of one quarter of its stock weight across all four tyres. [Yoo, Kim & Lee, 2025, §3.3 and Fig. 5](https://www.mdpi.com/2076-3417/15/22/12269#sec3dot3-applsci-15-12269)
- **Give the Silverstone planner the same tyre-capacity curve.** Use the estimated wheel loads to plan speed and retain the driver's grip margin. Python and browser checks cover the same setups. [Tremlett et al., 2015, §2.2](https://escholarship.org/content/qt6dw2255c/qt6dw2255c.pdf#page=9)
- **Show force capacity alongside wheel load and grip used.** Two tyres carrying different loads can both read 100% usage while delivering different amounts of force.
- **Check cornering and braking separately from Silverstone.** On a 45.72 m radius the calculated steady cornering limit falls from 0.869 g to 0.852 g with 150 kg of ballast. The stock model takes 42.9 m to stop from 60 mph, compared with 32.9 m in the comparable soft-top Club road test. [MotorTrend road test](https://www.motortrend.com/reviews/2024-mazda-mx-5-miata-rf-club-first-test-review)
- **Repeat the Silverstone ballast comparison with stock grip and aero.** The 150 kg penalty rises from 1.157 s with linear grip to 2.795 s with load sensitivity. With the new model, grip 1.00 and 150 kg still beats the stock car by 9.280 s.

## Driven lines and apex replay

- **Draw the recorded path at circuit scale with a turn close-up.** Derive turn windows from mapped curvature and mark the sample nearest the inside edge in each window. Generic turn labels keep the markers tied to the simulator geometry.
- **Plot lateral position against lap distance.** Using the track direction for left and right makes the width trace meaningful even when the car yaws. Comparison can match the two cars by distance.
- **Run single laps through the same replay tools.** The sandbox can simulate one setup and show its entry, apex, and exit without needing another run.
- **Follow the car at track-width scale throughout the replay.** Lock the camera onto a turn by clicking its highlighted road surface or choosing it from the menu. This keeps the driven path and both track edges readable through the full lap.
- **Offer a fixed full-track view with the same line overlays.** It shows the whole lap at once, and switching between camera modes keeps the current playback position.

## Red Bull RB19 reference model

- **Add the 2023 RB19 alongside the Miata.** Honda identifies the 1.6-litre Honda RBPT hybrid V6, Pirelli tyres, and a 798 kg minimum including the driver and excluding fuel. The FIA requires eight forward ratios and sets a 3,600 mm wheelbase limit. Exact ratios, total system power, and geometry are estimated where unpublished. [Honda RB19 technical profile](https://global.honda/en/F1/machine/2023_RedBullRB19/) · [FIA 2023 technical regulations](https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_issue_6_-_2023-04-25.pdf)
- **Use a fixed Silverstone aero package and a combined hybrid power curve.** Speed-squared aero and load-sensitive slick grip capture the main differences from the road car. Effective drag, load distribution, slick parameters, and gear ratios are estimates. The model represents hybrid output through the torque curve. [Mercedes F1 downforce explainer](https://www.mercedesamgf1.com/news/feature-downforce-in-formula-one-explained) · [Honda power unit](https://global.honda/en/POWEREDbyHONDA/2023_Honda_rbpth001/)
- **Model a dry slick tyre with load-sensitive combined grip.** The 18-inch Pirelli fronts and rears have published 305 mm and 405 mm tread widths. The shared model estimates force capacity and load sensitivity from racing tyre behaviour. [Pirelli tyre dimensions](https://press.pirelli.com/a-look-into-the-future-of-formula-1-with-new-18-inch-tyres-for-2022-cars/) · [Tremlett et al., Vehicle System Dynamics](https://doi.org/10.1080/00423114.2015.1093150)
- **Start the RB19 replay at 234 km/h and use a shorter steering preview.** This represents a flying-lap entry and lets the centreline controller complete the mapped lap with more usable tyre capacity in both engines.
- **Benchmark model output against separate FIA references.** Verstappen set a 1:26.720 pole. His qualifying-session speed trap maximum was 326.1 km/h and informed the effective drag estimate. The lap time is a separate check of the simulated driver and circuit. [FIA qualifying classification](https://www.fia.com/events/fia-formula-one-world-championship/season-2023/british-grand-prix/qualifying-classification) · [FIA qualifying speed trap](https://www.fia.com/sites/default/files/2023_11_gbr_f1_q0_timing_qualifyingsessionmaximumspeeds_v01.pdf#page=1)
- **Keep the controller’s output visible as a benchmark.** The default lap took 2:16.683 and peaked at 315.0 km/h. Adding 20 kg took the lap to 2:17.834, and reducing downforce by 15% took it to 2:22.388. The gap to pole shows the remaining limits of the current driver and track model.

## Browser Driver Lab

- **Expose the driver's grip target and brake and steering previews.** These settings change how the driver uses the car. Each test pits the user's settings against the preset driver on the same car setup.
- **Train with a bounded local search in a browser worker.** Users choose which settings can change and how many attempts to run. The search uses simulated laps, prioritizes completions, and ranks complete laps by time.
- **Show every trial and replay the starting and best drivers.** Users can reload any attempt, inspect where it went off track, or compare the line and telemetry of the two replays. Driver settings are stored locally per car.
- **Check the training loop on the RB19 at Silverstone.** An eight-attempt search with steering preview locked completed six laps and improved the default run from 2:16.683 to 2:08.301. The saved settings reproduced that lap in a separate browser test.

## Corner learning and named drivers

- **Separate driver names from setup details in the replay.** The telemetry selector stays readable and the setup remains accessible. The track-exit view shows recorded speed, planned speed, braking, steering, and grip so a failed run is easier to investigate.
- **Learn speed targets locally.** After a departure, lower the target around that turn and let the speed planner start braking on the approach. Clean runs probe faster targets in other corners and keep the fastest completed replay. Applying the winner uses exactly the settings tested on that lap.
- **Save profiles in the browser and scope corner memory by car and track.** The same named driver can take its grip and preview preferences to another car or circuit. A learned speed change belongs to the pairing that produced it. Earlier per-car settings are imported as named drivers.
- **Enable Circle R50, Oval 100×60, and Monaco using validated track fixtures.** Both cars completed a test lap on each. Monaco uses track-specific driver presets, and the tight analytic circuits use a slower RB19 starting speed. Spa needs more controller work before it joins the sandbox.
- **Verify corner recovery with the RB19 at Monaco.** The driver left the track at 2.09 km. It adjusted two corners over eight attempts and finished in 1:57.407. A browser reload and retest with the saved driver reproduced the lap.
- **Reproduce the aggressive Silverstone Miata setup.** At 60% grip target, 100 m brake preview, and 1.60 s steering preview, the first departure was at 0.819 km with peak tyre use at 100%. The 24-attempt corner search produced seven completions and a best lap of 3:48.016.
- **Plan a shared leaderboard around reproducible laps.** Rank submitted drivers by track, car, setup rules, and simulator version, with verified laps and replay access. See [M8 in the project blueprint](PROJECT_BLUEPRINT.md#m8--shared-driver-leaderboard-planned).

## Saved drivers in standard runs

- **Select a preset or saved driver for each run.** Single lap and Compare runs use the same driver settings and car/track corner memory as Driver Lab. The result identifies the driver and the tested setup.
- **Use a clean-lap baseline before probing local pace.** The deployed RB19 session repeatedly reached the local correction floor at an 80% grip target. Controlled Silverstone runs with fresh corner memory completed at 40% while holding the driver's 77 m brake and 1.06 s steering previews fixed.
- **Prioritize completion recovery and wheel-level planning.** A future recovery pass should back off the global grip target when local training stalls, then build pace from a clean lap. Use the same per-wheel grip limits for planning and simulation and log the approach to each incident.

## Driver racing-line search

- **Generate wide-entry and late-apex paths inside the track boundaries.** The driver steers to the selected path and plans speed from its curvature using the same estimation window as the centreline export. Lap timing and progress still use the circuit reference.
- **Rank driven laps and save the chosen line with the driver.** Only completed laps can win on lap time. Saved corner adjustments stay associated with their car, track, and line so they can be replayed together.
- **Compare corner minimums and exits against the lap result.** The Silverstone RB19 reference ran 2:16.683 on the centreline, 2:15.813 with wide entry, and 2:15.025 with late apex. The replay’s Turn 11 minimum rose from 136.9 to 155.8 km/h with late apex. The Miata’s wide-entry lap ended off track.

## Multi-car physics and replay

- **Test shared physics on both the Miata and RB19.** Their different power, mass and aero expose assumptions that a single reference car could hide. The blueprint makes adaptive curvature, wheel grip prediction and braking the next steps.
- **Draw the car recorded in each run.** Small top-down silhouettes retain the comparison colours and heading at every zoom. Their size is illustrative so the cars remain visible in the full-track view.

## Adaptive browser speed planning

- **Measure curvature on the chosen path.** Target 8–36 m either side, shrinking the window as heading changes. A three-sample median reduces sensitivity to isolated coordinate errors.
- **Share wheel load transfer and load-sensitive grip with the driving model.** Predict steady yaw with equal lateral demand per tyre on each axle. Check individual combined forces so an inside tyre can limit pace even when axle grip remains.
- **Plan braking backwards and acceleration forwards around the lap.** Include drag, gearing, drive split and equal wheel braking. Follow the planned change in kinetic energy and add a preview margin of up to 25% of the driver setting at maximum vehicle speed.
- **Keep learned slowdowns effective at the wheel limit.** Apply corner memory to planned speed and constrain faster probes by the physical estimate. Retest older profiles because the controller has changed.
- **Show laps as m:ss.sss.** Preserve raw seconds for calculations and gaps. Keep the legacy planner for Python snapshot comparisons while the adaptive controller runs in the browser.

### Paired validation

Run `npm run compare:planners` in `frontend`. Each entry is one deterministic centreline run with fresh memory, stock setup, standard drag, no ballast and the same driver settings for both planners.

| Track | Driver and car | Legacy | Adaptive |
|---|---|---:|---:|
| Silverstone | Miata preset | 4:21.499 | 4:11.109 |
| Silverstone | RB19 preset | 2:16.683 | 2:19.473 |
| Silverstone | RB19 80%, 77 m, 1.06 s | Off at 340.5 m | 2:04.410 |
| Monaco | Miata preset | 3:33.939 | 3:24.236 |
| Monaco | RB19 preset | 2:08.249 | 2:02.836 |
| Circle R50 | Miata preset | 0:24.581 | 0:24.571 |
| Circle R50 | RB19 preset | 0:15.248 | 0:15.259 |
| Oval 100×60 | Miata preset | 0:37.558 | 0:29.640 |
| Oval 100×60 | RB19 preset | 0:24.026 | 0:18.535 |

The Silverstone RB19 preset spent 39.8 s at ≥5% braking versus 24.8 s previously, despite peak speed increasing from 315.0 to 316.2 km/h. The 80% run completed without retraining. These tests check simulation behaviour only.

## 2026 circuits and session UI

- **Use the [23-round calendar](https://www.formula1.com/en/racing/2026).** Round 16 runs at [Sepang](https://www.formula1.com/en/latest/article/formula-1-and-fia-confirm-malaysia-will-join-the-2026-calendar-as-host-venue-for-the-bahrain-grand-prix.6lL7vjFEM2VVynRHvg1TCf). Group Sakhir and Jeddah with the extra layouts so calendar numbering stays accurate.
- **Build tracks from compact centreline files.** Keep Silverstone and Monaco, use [Madrid’s municipal data](docs/madrid.md) and [MIT-licensed GeoJSON](frontend/public/circuits/source/README.md) elsewhere. New layouts assume a 12 m width, flat surfaces and approximate timing lines.
- **Follow local track progress through crossings.** Project within neighbouring segments and check the driven branch every 0.5 m or less. This keeps Suzuka’s bridge from switching the car onto another section of road.
- **Preview before running.** A searchable gallery, round navigation, shareable circuit links and illustrated car buttons make it easier to switch sessions. Precompute outlines so opening the picker does not load 27 complete simulations.
- **Test every venue with both presets.** Both cars completed all 23 rounds plus four extra courses on the centreline. The smoke test checks completion and distance, while separate tests cover bridge continuity and gallery consistency.

## 2026-12-12 — Interactive 3D replay

- **Reuse lap frames and circuit edges.** Chase, trackside and drone views share the 2D timeline and telemetry. Derive camera cuts from distance so seeking is repeatable.
- **Load Three.js on demand.** Keep the 2D map as the default and fallback for devices without WebGL 2. Start 3D at real time and offer slow motion for corner analysis.
- **Show the selected driver's inputs on the road.** Switch to both driver lines for trajectory comparisons. Hide the second model during overlap to keep the focused car readable.
- **Use stylized models and scenery.** Build the Miata, RB19 and surroundings in code. The flat circuit, decorative kerbs and scenery do not change physics or represent surveyed elevations.

## 2026-12-12 — Comparison visibility and road-car presets

- **Keep both cars on their recorded lines.** The earlier overlap rule hid the unfocused car. Use translucent bodywork and compact A/B tags when close in 3D, and a coloured outline on the 2D map.
- **Add the [Toyota GR86 6MT](https://media.toyota.co.uk/wp-content/uploads/sites/5/pdf/230123M-GR86-Press-Pack.pdf#page=16) and [Porsche 911 GT3 RS](https://newsroom.porsche.com/dam/jcr%3A1d390f77-93c3-49c0-89c7-634f5f02b26a/S22_3515_en.pdf).** Use published power, mass, dimensions and gearing with separate tyre, braking and inertia estimates. The rear-heavy Porsche needs greater rear cornering stiffness for high-speed stability.
- **Calibrate straight-line resistance without a speed cap at the reference.** Effective Toyota drag and Porsche drivetrain efficiency yield 224.7 and 295.7 km/h respectively in a flat engine/road-load test. These are calibration targets, not independent validation.
- **Use fixed aero for the GT3 RS.** Derive the downforce coefficient-area from [409 kg at 200 km/h](https://newsroom.porsche.com/en/2022/products/porsche-911-gt3-rs-world-premiere-29177.html). Active wing behaviour and detailed tyre maps remain outside the model.
- **Check all four presets on 27 layouts.** All 108 default centreline runs finished. Silverstone took 4:11.109 (MX-5), 4:04.441 (GR86), 3:26.944 (GT3 RS) and 2:19.473 (RB19), using each preset’s own start and driver settings.

## 2026-12-12 — Continuous racing lines and corner experiments

- **Plan one continuous lap.** Independent outside–inside–outside moves could jump between overlapping turns. Minimize approximate curvature, lateral changes and distance on a uniform periodic grid, then interpolate with a cubic spline. Inspired by [Heilmeier et al.](https://portal.fis.tum.de/de/publications/minimum-curvature-trajectory-planning-and-control-for-an-autonomo/).
- **Separate geometry from speed.** Recalculate tyre-limited speeds on each path and score the actual driven lap, following the principle in [Kapania et al.](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/2015_dscc_kapania_sequential_2step_0.pdf). The browser uses a simplified solver and estimates tracking clearance from track width and wheelbase.
- **Explore lines and pace.** Time approaches through exits, blend the best local styles, then test alternatives and speed changes. Only a completed lap can outrank another completed lap. Store the tested settings per driver, car, circuit and line.
- **Keep the centreline baseline.** New driver profiles start on Smooth arc. Existing choices remain available, and saving an explored result is explicit. No real telemetry or change to tyre properties is involved.
- **Test for weaving.** On Silverstone the Miata’s wide-entry lap had 15 changes of turn direction versus 56 previously, ignoring heading increments below 0.002 radians. Wide entry and Smooth arc each completed 108/108 default runs across four cars and 27 tracks.
- **Compare eight attempts at Silverstone from the centreline.** Best laps were MX-5 3:58.645, GR86 3:52.329, GT3 RS 3:16.447 and RB19 2:10.912. These measure simulated driver performance only.
