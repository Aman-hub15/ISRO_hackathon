from __future__ import annotations

from dataclasses import dataclass

AQI_CATEGORIES: list[tuple[int, int, str]] = [
    (0,   50,  "Good"),
    (51,  100, "Satisfactory"),
    (101, 200, "Moderately polluted"),
    (201, 300, "Poor"),
    (301, 400, "Very poor"),
    (401, 500, "Severe"),
]

AQI_COLOURS: dict[str, str] = {
    "Good":                "#4a9d5f",
    "Satisfactory":        "#a3c853",
    "Moderately polluted": "#f0e441",
    "Poor":                "#e8883a",
    "Very poor":           "#d1453c",
    "Severe":              "#7d2630",
}

BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm25": [
        (0.0,   30.0,    0,  50),
        (31.0,  60.0,   51, 100),
        (61.0,  90.0,  101, 200),
        (91.0,  120.0, 201, 300),
        (121.0, 250.0, 301, 400),
        (251.0, 380.0, 401, 500),
    ],
    "pm10": [
        (0.0,   50.0,    0,  50),
        (51.0,  100.0,  51, 100),
        (101.0, 250.0, 101, 200),
        (251.0, 350.0, 201, 300),
        (351.0, 430.0, 301, 400),
        (431.0, 510.0, 401, 500),
    ],
    "no2": [
        (0.0,   40.0,    0,  50),
        (41.0,  80.0,   51, 100),
        (81.0,  180.0, 101, 200),
        (181.0, 280.0, 201, 300),
        (281.0, 400.0, 301, 400),
        (401.0, 520.0, 401, 500),
    ],
    "o3": [
        (0.0,   50.0,    0,  50),
        (51.0,  100.0,  51, 100),
        (101.0, 168.0, 101, 200),
        (169.0, 208.0, 201, 300),
        (209.0, 748.0, 301, 400),
        (749.0, 1000.0, 401, 500),
    ],
    "co": [
        (0.0,  1.0,    0,  50),
        (1.1,  2.0,   51, 100),
        (2.1,  10.0, 101, 200),
        (10.1, 17.0, 201, 300),
        (17.1, 34.0, 301, 400),
        (34.1, 50.0, 401, 500),
    ],
    "so2": [
        (0.0,    40.0,    0,  50),
        (41.0,   80.0,   51, 100),
        (81.0,   380.0, 101, 200),
        (381.0,  800.0, 201, 300),
        (801.0,  1600.0, 301, 400),
        (1601.0, 2620.0, 401, 500),
    ],
    "nh3": [
        (0.0,    200.0,   0,  50),
        (201.0,  400.0,  51, 100),
        (401.0,  800.0, 101, 200),
        (801.0,  1200.0, 201, 300),
        (1201.0, 1800.0, 301, 400),
        (1801.0, 2400.0, 401, 500),
    ],
    "pb": [
        (0.0, 0.5, 0,  50),
        (0.6, 1.0, 51, 100),
        (1.1, 2.0, 101, 200),
        (2.1, 3.0, 201, 300),
        (3.1, 3.5, 301, 400),
        (3.6, 4.0, 401, 500),
    ],
}

AVERAGING: dict[str, str] = {
    "pm25": "24h_mean", "pm10": "24h_mean", "no2": "24h_mean",
    "so2": "24h_mean", "nh3": "24h_mean", "pb": "24h_mean",
    "co": "max_8h_mean", "o3": "max_8h_mean",
}

UNITS: dict[str, str] = {
    "pm25": "ug/m3", "pm10": "ug/m3", "no2": "ug/m3", "o3": "ug/m3",
    "so2": "ug/m3", "nh3": "ug/m3", "pb": "ug/m3",
    "co": "mg/m3",
}

MIN_POLLUTANTS_FOR_AQI = 3
MANDATORY_ONE_OF = ("pm25", "pm10")

SANITY_MAX: dict[str, float] = {
    "pm25": 2000.0, "pm10": 4000.0, "no2": 1000.0, "o3": 1200.0,
    "co": 80.0,
    "so2": 3000.0, "nh3": 3000.0, "pb": 10.0,
}


@dataclass(frozen=True)
class SubIndex:
    pollutant: str
    concentration: float
    sub_index: float
    category: str
    unit: str
    clamped: bool = False


def category_for_index(aqi: float) -> str:
    for lo, hi, name in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return name
    return "Severe" if aqi > 500 else "Good"


def assert_units(pollutant: str, concentration: float) -> None:
    if pollutant not in SANITY_MAX:
        raise KeyError(f"Unknown pollutant '{pollutant}'. "
                       f"Known: {sorted(BREAKPOINTS)}")
    if concentration < 0:
        raise ValueError(f"{pollutant}: negative concentration {concentration}")
    if concentration > SANITY_MAX[pollutant]:
        hint = ("  CO must be in mg/m3, not ug/m3 - divide by 1000."
                if pollutant == "co" else "")
        raise ValueError(
            f"{pollutant}: {concentration} {UNITS[pollutant]} exceeds the "
            f"plausibility ceiling {SANITY_MAX[pollutant]}.{hint}")
