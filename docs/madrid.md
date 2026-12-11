# Madrid (Madring) circuit geometry

- Source and attribution: Ayuntamiento de Madrid, Geoportal, dataset “Circuito F1 - MADRING.”, updated 3 July 2026.
- Download: [official SHP archive](https://geoportal.madrid.es/fsdescargas/IDEAM_WBGEOPORTAL/CIRCUITO_F1/CIRCUITO_F1_MADRING.zip)
- Dataset page: [Circuito F1 - MADRING](https://geoportal.madrid.es/IDEAM_WBGEOPORTAL/dataset.iam?id=SPA_28079_CIRCUITO_F1_MADRING)
- Map service: [Ayuntamiento ESRI REST service](https://sigma.madrid.es/hosted/rest/services/GEOPORTAL/CIRCUITO_F1_MADRING/MapServer)
- Reuse terms: [Madrid Open Data general conditions](https://datos.madrid.es/pages/condiciones-generales-ayuntamiento-de-madrid). They allow commercial and noncommercial reuse subject to attribution, preserving the source update date and applicable reuse conditions, and not implying City of Madrid sponsorship or endorsement.
- Geometry: the layer's single “Eje circuito” polyline, in EPSG:25830 (ETRS89 / UTM zone 30N), resampled at approximately 10 m and translated to a local origin. The `x` coordinate points east and `y` north. The order follows the source line and is closed without duplicating the endpoint in JSON.
- Source centreline length: 5,416.371 m. The FIA event circuit map reports 5.414 km. This 0.04% difference is small, but the route remains map geometry for visualization and simulation. It is not a survey-grade or official FIA timing reference.
- FIA check: [Madrid 2026 circuit map, FIA](https://www.fia.com/system/files/decision-document/2026_madrid_event_-_circuit_map_-_madrid_2026.pdf), which reports 5.414 km and shows the numbered corner order.
- Simulator file: `frontend/public/circuits/madrid.json`. Generated coordinates are a derived centreline from the cited source, not an independently measured track.
