"""
breakpoints.py - The authoritative CPCB National AQI breakpoint table.

PHASE 7. THIS FILE MUST NOT BE EDITED TO MAKE A RESULT LOOK BETTER.
These are published statutory health breakpoints, not tunable parameters.

SOURCES (verified 2026-12-11)
-----------------------------
[1] CPCB, "About National Air Quality Index", Central Pollution Control Board,
    Ministry of Environment, Forest & Climate Change, Government of India.
    https://cpcb.gov.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvQWJvdXRfQVFJLnBkZg==
    Mirror: http://www.airquality.cpcb.gov.in/ccr_docs/About_AQI.pdf
[2] CPCB, "National Air Quality Index (AQI) Calculator" (official spreadsheet).
    https://app.cpcbccr.com/ccr_docs/AQI-Calculator.xls
[3] CPCB / IIT Kanpur, "National Air Quality Index" report, October 2014
    (Expert Group under Dr. A. K. Agrawal). Defines the maximum-operator
    aggregation and the minimum-data rule.
    https://app.cpcbccr.com/ccr_docs/FINAL-REPORT_AQI_.pdf
[4] Arthapedia (Indian Economic Service), "National Air Quality Index" -
    gives the three worked sub-index values used as unit tests below.
    https://ies.gov.in/arthapedia/concept/national-air-quality-index

RULES ESTABLISHED BY THOSE SOURCES
----------------------------------
1. Eight pollutants: PM10, PM2.5, NO2, O3, CO, SO2, NH3, Pb.
2. Averaging period: 24-hourly for PM10, PM2.5, NO2, SO2, NH3, Pb;
   8-hourly (maximum rolling) for CO and O3.                          [1]
3. Sub-index is a LINEAR function of concentration between breakpoints. [1][4]
4. Overall AQI = MAXIMUM of the available sub-indices ("worst sub-index
   reflects overall AQI"); it is a maximum operator, not an average.   [3]
5. AQI is computed only if at least THREE pollutants are available, of
   which at least one must be PM2.5 or PM10.                           [2][3]
6. A minimum of 16 hours of data is needed to compute a sub-index.     [4]
   (This is why cpcb_clean.to_daily uses min_hours_24 = 16.)
7. Sub-indices are still reported for individual pollutants even when
   the data are inadequate to form an overall AQI.                     [4]

UNIT CONVENTION
---------------
All concentrations in ug/m3 EXCEPT CO, which is in mg/m3. This mirrors how
CPCB reports and how cpcb_clean.py stores them, so no conversion happens
anywhere in the pipeline. assert_units() below enforces it.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------
# AQI category index ranges. Note the lower edges are 0, 51, 101, ...
# not 0, 50, 100: the category STARTS at 51, and using 50 would produce
# sub-indices that disagree with CPCB's own worked examples.
# ---------------------------------------------------------------------
AQI_CATEGORIES: list[tuple[int, int, str]] = [
    (0,   50,  "Good"),
    (51,  100, "Satisfactory"),
    (101, 200, "Moderately polluted"),
    (201, 300, "Poor"),
    (301, 400, "Very poor"),
    (401, 500, "Severe"),
]

# Colours from the CPCB public AQI bulletin palette, for maps and figures.
AQI_COLOURS: dict[str, str] = {
    "Good":                "#4a9d5f",
    "Satisfactory":        "#a3c853",
    "Moderately polluted": "#f0e441",
    "Poor":                "#e8883a",
    "Very poor":           "#d1453c",
    "Severe":              "#7d2630",
}

# ---------------------------------------------------------------------
# Concentration breakpoints, exactly as [1] and [2] give them.
# Each entry: (BP_LO, BP_HI, I_LO, I_HI)
# ---------------------------------------------------------------------
BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    # PM2.5, 24-hour mean, ug/m3
    "pm25": [
        (0.0,   30.0,    0,  50),
        (31.0,  60.0,   51, 100),
        (61.0,  90.0,  101, 200),
        (91.0,  120.0, 201, 300),
        (121.0, 250.0, 301, 400),
        (251.0, 380.0, 401, 500),
    ],
    # PM10, 24-hour mean, ug/m3
    "pm10": [
        (0.0,   50.0,    0,  50),
        (51.0,  100.0,  51, 100),
        (101.0, 250.0, 101, 200),
        (251.0, 350.0, 201, 300),
        (351.0, 430.0, 301, 400),
        (431.0, 510.0, 401, 500),
    ],
    # NO2, 24-hour mean, ug/m3
    "no2": [
        (0.0,   40.0,    0,  50),
        (41.0,  80.0,   51, 100),
        (81.0,  180.0, 101, 200),
        (181.0, 280.0, 201, 300),
        (281.0, 400.0, 301, 400),
        (401.0, 520.0, 401, 500),
    ],
    # O3, maximum 8-hour rolling mean, ug/m3
    "o3": [
        (0.0,   50.0,    0,  50),
        (51.0,  100.0,  51, 100),
        (101.0, 168.0, 101, 200),
        (169.0, 208.0, 201, 300),
        (209.0, 748.0, 301, 400),
        (749.0, 1000.0, 401, 500),
    ],
    # CO, maximum 8-hour rolling mean, mg/m3  <-- NOTE THE UNIT
    "co": [
        (0.0,  1.0,    0,  50),
        (1.1,  2.0,   51, 100),
        (2.1,  10.0, 101, 200),
        (10.1, 17.0, 201, 300),
        (17.1, 34.0, 301, 400),
        (34.1, 50.0, 401, 500),
    ],
    # SO2, 24-hour mean, ug/m3
    "so2": [
        (0.0,    40.0,    0,  50),
        (41.0,   80.0,   51, 100),
        (81.0,   380.0, 101, 200),
        (381.0,  800.0, 201, 300),
        (801.0,  1600.0, 301, 400),
        (1601.0, 2620.0, 401, 500),
    ],
    # NH3, 24-hour mean, ug/m3
    "nh3": [
        (0.0,    200.0,   0,  50),
        (201.0,  400.0,  51, 100),
        (401.0,  800.0, 101, 200),
        (801.0,  1200.0, 201, 300),
        (1201.0, 1800.0, 301, 400),
        (1801.0, 2400.0, 401, 500),
    ],
    # Pb, 24-hour mean, ug/m3. Not measured by CAAQMS, included for completeness.
    "pb": [
        (0.0, 0.5, 0,  50),
        (0.6, 1.0, 51, 100),
        (1.1, 2.0, 101, 200),
        (2.1, 3.0, 201, 300),
        (3.1, 3.5, 301, 400),
        (3.6, 4.0, 401, 500),
    ],
}

# Averaging period required per pollutant, as established by [1].
AVERAGING: dict[str, str] = {
    "pm25": "24h_mean", "pm10": "24h_mean", "no2": "24h_mean",
    "so2": "24h_mean", "nh3": "24h_mean", "pb": "24h_mean",
    "co": "max_8h_mean", "o3": "max_8h_mean",
}

UNITS: dict[str, str] = {
    "pm25": "ug/m3", "pm10": "ug/m3", "no2": "ug/m3", "o3": "ug/m3",
    "so2": "ug/m3", "nh3": "ug/m3", "pb": "ug/m3",
    "co": "mg/m3",                      # the one exception
}

# Rule 5: at least 3 sub-indices, at least one of which is PM2.5 or PM10.
MIN_POLLUTANTS_FOR_AQI = 3
MANDATORY_ONE_OF = ("pm25", "pm10")

# Plausibility ceilings used by assert_units() to catch a mg/ug mix-up before
# it silently produces a CO sub-index of 500 on every row.
SANITY_MAX: dict[str, float] = {
    "pm25": 2000.0, "pm10": 4000.0, "no2": 1000.0, "o3": 1200.0,
    "co": 80.0,                         # a CO value of 1200 means ug/m3 was passed
    "so2": 3000.0, "nh3": 3000.0, "pb": 10.0,
}


@dataclass(frozen=True)
class SubIndex:
    """One pollutant's sub-index result."""
    pollutant: str
    concentration: float
    sub_index: float
    category: str
    unit: str
    clamped: bool = False       # True if concentration exceeded the top breakpoint


def category_for_index(aqi: float) -> str:
    """AQI value -> CPCB category name. Values above 500 stay 'Severe'."""
    for lo, hi, name in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return name
    return "Severe" if aqi > 500 else "Good"


def assert_units(pollutant: str, concentration: float) -> None:
    """
    Raise if a concentration is implausible for its declared unit.

    This exists for exactly one reason: CO is reported in mg/m3 while every
    other pollutant is in ug/m3. Passing CO in ug/m3 is the most common bug
    in Indian AQI code, and it silently yields a sub-index of 500 forever.
    """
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
