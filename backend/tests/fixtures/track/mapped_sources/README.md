# Mapped Grand Prix circuit fixtures

Use the `*_mapped.json` fixtures for the modern Silverstone Grand Prix, Monaco and Spa-Francorchamps layouts. They represent a flat centreline with a constant-width simulator corridor. Each uses one approximate timing gate on the real timing straight. The original `*_simple.json` fixtures reproduce the historical RL experiments.

The full-length layouts need a longer episode budget. Spa takes about 584 seconds even at the benchmark vehicle's 12 m/s speed limit. The historical benchmarks allow 120 seconds.

## Source and attribution

The original centreline SVGs are from [F1 Circuits SVG by Jules Roy](https://github.com/julesr0y/f1-circuits-svg/tree/8bc9b046249926d738bc83078d5592ad8303b0ba/circuits/f1-orientation/minimal/black), licensed under [CC BY 4.0](LICENSE.txt). The upstream project credits [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [Wikipedia](https://en.wikipedia.org/wiki/List_of_Formula_One_circuits) and [Motorsport Magazine](https://www.motorsportmagazine.com/database/circuits/) as sources.

OptiLine samples the SVG paths, converts the coordinate system and travel direction, rescales the coordinates, and constructs the synthetic boundaries and timing gates. The resulting mapped fixture geometry is available under the same [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/).

Gate placement uses the timing straights shown in the official circuit maps.

| Circuit | Timing gate | Official reference |
| --- | --- | --- |
| Silverstone | Hamilton Straight, after Club and before Abbey | [2026 British GP media guide](https://api.fia.com/sites/default/files/2026_formula_1_pirelli_british_grand_prix_-_media_guide.pdf#page=10) |
| Monaco | Boulevard Albert Ier, after Turn 19 and before Sainte-Dévote | [2026 Monaco GP speed map](https://www.fia.com/sites/default/files/media_kit_2026_gb_03.06_1.pdf#page=19) |
| Spa-Francorchamps | The F1 pit straight, after the Bus Stop and before La Source | [2025 Belgian GP circuit map](https://www.fia.com/system/files/decision-document/2025_spa_francorchamps_event_-_circuit_map_-_spa_2025.pdf#page=2) |

## Regenerate fixtures

From `backend`, use the locked project environment. Gate fractions are measured in the direction of travel from the corresponding SVG path's first point.

```bash
track_dir=tests/fixtures/track
source_dir="$track_dir/mapped_sources"
attribution='f1-circuits-svg by Jules Roy, CC BY 4.0'

uv run --locked python scripts/import_mapped_circuits.py \
  "$source_dir/silverstone-8.svg" "$track_dir/silverstone_mapped.json" \
  --track-id silverstone-mapped --name 'Silverstone mapped centerline' \
  --source "$attribution; original SVG silverstone-8.svg" \
  --length-m 5891 --width-m 12 --gate-fraction 0.157

uv run --locked python scripts/import_mapped_circuits.py \
  "$source_dir/monaco-6.svg" "$track_dir/monaco_mapped.json" \
  --track-id monaco-mapped --name 'Monaco mapped centerline' \
  --source "$attribution; original SVG monaco-6.svg" \
  --length-m 3337 --width-m 9 --gate-fraction 0.095 --smoothing 0.15

uv run --locked python scripts/import_mapped_circuits.py \
  "$source_dir/spa-francorchamps-4.svg" "$track_dir/spa_mapped.json" \
  --track-id spa-mapped --name 'Spa-Francorchamps mapped centerline' \
  --source "$attribution; original SVG spa-francorchamps-4.svg" \
  --length-m 7004 --width-m 12 --gate-fraction 0.574
```
