import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "frontend/public/circuits/source/f1-circuits.geojson"
OUT = ROOT / "frontend/public/circuits"
EARTH_RADIUS_M = 6_371_008.8
SAMPLE_SPACING_M = 12.0
SMOOTHING_PASSES = 2

# Madrid is emitted by the project-specific Madring source task. Monaco and
# Silverstone retain their validated fixtures. Sepang hosts the replacement
# 2026 Bahrain GP in Malaysia, while Sakhir and Jeddah are useful non-calendar extras.
CALENDAR = [
    ("australia", "Australian Grand Prix", "au-1953", "clockwise"),
    ("china", "Chinese Grand Prix", "cn-2004", "clockwise"),
    ("japan", "Japanese Grand Prix", "jp-1962", "clockwise"),
    ("miami", "Miami Grand Prix", "us-2022", "counterclockwise"),
    ("canada", "Canadian Grand Prix", "ca-1978", "clockwise"),
    ("monaco", "Monaco Grand Prix", "mc-1929", "clockwise"),
    ("barcelona", "Barcelona-Catalunya Grand Prix", "es-1991", "clockwise"),
    ("austria", "Austrian Grand Prix", "at-1969", "clockwise"),
    ("great-britain", "British Grand Prix", "gb-1948", "clockwise"),
    ("belgium", "Belgian Grand Prix", "be-1925", "clockwise"),
    ("hungary", "Hungarian Grand Prix", "hu-1986", "clockwise"),
    ("netherlands", "Dutch Grand Prix", "nl-1948", "clockwise"),
    ("italy", "Italian Grand Prix", "it-1922", "clockwise"),
    ("spain", "Spanish Grand Prix", "es-2026", "clockwise"),
    ("azerbaijan", "Azerbaijan Grand Prix", "az-2016", "counterclockwise"),
    ("malaysia", "Bahrain GP in Malaysia", "my-1999", "clockwise"),
    ("singapore", "Singapore Grand Prix", "sg-2008", "counterclockwise"),
    ("united-states", "United States Grand Prix", "us-2012", "counterclockwise"),
    ("mexico", "Mexico City Grand Prix", "mx-1962", "clockwise"),
    ("sao-paulo", "São Paulo Grand Prix", "br-1940", "counterclockwise"),
    ("las-vegas", "Las Vegas Grand Prix", "us-2023", "counterclockwise"),
    ("qatar", "Qatar Grand Prix", "qa-2004", "clockwise"),
    ("abu-dhabi", "Abu Dhabi Grand Prix", "ae-2009", "counterclockwise"),
]
EXTRAS = [
    ("bahrain", "Bahrain International Circuit", "bh-2002", "clockwise"),
    ("saudi-arabia", "Jeddah Corniche Circuit", "sa-2021", "counterclockwise"),
]


def project(coords):
    lon0 = sum(point[0] for point in coords[:-1]) / (len(coords) - 1)
    lat0 = sum(point[1] for point in coords[:-1]) / (len(coords) - 1)
    scale_x = EARTH_RADIUS_M * math.cos(math.radians(lat0)) * math.pi / 180
    scale_y = EARTH_RADIUS_M * math.pi / 180
    return [((lon - lon0) * scale_x, (lat - lat0) * scale_y) for lon, lat, *_ in coords]


def signed_area(points):
    return sum(points[i][0] * points[(i + 1) % len(points)][1]
               - points[(i + 1) % len(points)][0] * points[i][1]
               for i in range(len(points))) / 2


def chaikin(points):
    result = []
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        result.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
        result.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
    return result


def cumulative(points):
    distances = [0.0]
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        distances.append(distances[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return distances


def resample(points, published_length):
    raw_cum = cumulative(points)
    circumference = raw_cum[-1]
    count = max(300, round(published_length / SAMPLE_SPACING_M))
    result = []
    segment = 0
    for index in range(count):
        target = circumference * index / count
        while segment + 1 < len(raw_cum) and raw_cum[segment + 1] < target:
            segment += 1
        a = points[segment]
        b = points[(segment + 1) % len(points)]
        span = raw_cum[segment + 1] - raw_cum[segment]
        fraction = (target - raw_cum[segment]) / span if span else 0.0
        result.append(((a[0] + fraction * (b[0] - a[0])) * published_length / circumference,
                       (a[1] + fraction * (b[1] - a[1])) * published_length / circumference))
    # Chords between uniformly spaced points are shorter than the smoothed
    # curve. Scale once more so the serialized polygon matches its stated lap length.
    output_length = sum(math.dist(result[i], result[(i + 1) % len(result)]) for i in range(len(result)))
    correction = published_length / output_length
    return [(x * correction, y * correction) for x, y in result]


def write_track(feature, slug, event_name, direction, calendar_order=None):
    props = feature["properties"]
    raw = project(feature["geometry"]["coordinates"])
    if len(raw) > 2 and math.dist(raw[0], raw[-1]) < 1e-4:
        raw.pop()
    current = raw
    for _ in range(SMOOTHING_PASSES):
        current = chaikin(current)
    should_positive = direction == "counterclockwise"
    if (signed_area(current) > 0) != should_positive:
        current = [current[0], *reversed(current[1:])]
    length = float(props["length"])
    points = resample(current, length)
    data = {"points": [[round(x, 2), round(y, 2)] for x, y in points]}
    (OUT / f"{slug}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return {
        "slug": slug,
        "name": event_name,
        "sourceName": props["Name"],
        "sourceCircuitId": props["id"],
        "lengthM": round(length),
        "direction": direction,
        "calendarOrder": calendar_order,
        "pointCount": len(points),
        "startFinish": "The source geometry's first point is a provisional start; the dataset does not give the exact start-line location.",
        "layoutNote": "Source circuit route geometry. Track width and elevation are not provided. Layout vintage follows the linked source entry.",
    }


def main():
    dataset = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_id = {item["properties"]["id"]: item for item in dataset["features"]}
    manifest = {"calendarYear": 2026, "source": "https://github.com/bacinger/f1-circuits", "license": "MIT", "tracks": []}
    for order, (slug, label, circuit_id, direction) in enumerate(CALENDAR, start=1):
        if slug in {"monaco", "great-britain", "spain"}:
            continue
        manifest["tracks"].append(write_track(by_id[circuit_id], slug, label, direction, order))
    for slug, label, circuit_id, direction in EXTRAS:
        manifest["tracks"].append(write_track(by_id[circuit_id], slug, label, direction))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest['tracks'])} centerlines from {len(CALENDAR)} calendar entries, including 20 non-Madrid layouts and {len(EXTRAS)} extras.")


if __name__ == "__main__":
    main()
