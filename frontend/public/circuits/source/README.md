# F1 circuit geometry source

The input `f1-circuits.geojson` was obtained from [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits), a GeoJSON dataset of F1 circuit routes. The source repository distributes it under the MIT License. Its copyright and license are included in `LICENSE.md`.

`tools/generate_f1_circuits.py` projects each route locally to metres, smooths its sampled path, enforces the published travel direction, resamples at approximately 12 m intervals and scales to the source length property. Generated `frontend/public/circuits/*.json` files retain the source circuit identity and provenance in `manifest.json`.

The source does not provide a measured track width, elevation profile, exact start/finish placement, or current layout revision for every circuit. Generated routes are visualization and experimental simulation geometry and should be checked against a current circuit map before being presented as a precision recreation. Monaco and Silverstone retain their existing validated project fixtures. The 2026 Madrid layout is provided by a separate project-specific source.
