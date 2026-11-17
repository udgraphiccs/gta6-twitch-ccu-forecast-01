"""Forecast GTA VI's launch-day Twitch viewers, hour by hour (gta6-twitch-ccu-forecast-01).

Method: learn the release-day shape from past big launches, not from a flat
persistence guess. Every comparable launch contributes its release-day hourly
curve, normalised by its own hour-1 print: d(h) = ln(viewers(h) / viewers(1)).
The shape a launch takes depends strongly on how big its hour-1 crowd already
is -- a launch whose midnight crowd is huge has mostly arrived already (its
later peak is barely above hour 1), while a launch with a small midnight crowd
ramps hard once the US unlocks (hours 6-9) and peaks in the evening. So for
each hour h = 2..24 we fit one OLS line of d(h) on ln(hour-1 print) across the
reference launches and evaluate it at this case's own hour-1 print, clamped
to the reference range (no extrapolation past the biggest launch ever seen).
The line is then centred on the conditional median (the median residual is
added back), because the residual spread is right-skewed and the pinball loss
rewards the median, not the mean.
The spread is the honest residual spread around that line (1.4826 * MAD),
floored and capped, turned into the five scored quantiles with normal z-scores.

The reference set is curated to launches shaped like this one -- a console
launch that unlocks at midnight local time, fresh (no early access already
live), whose hour-1 print is already a real audience:
  - skip the Grand Theft Auto VI category itself (pre-release history, not a launch);
  - need at least 20 of the 24 release-day hours, hour 1 included and positive;
  - peak / hour-1 <= 10 (a simultaneous global unlock later in the day leaves
    hour 1 near zero and peaks 100-2000x higher -- a different animal);
  - hour-1 / pre-release median >= 3 when a pre-release median exists (below
    that the game was already live in early access and its release day is flat).
With too few reference launches, or on any error, fall back to the house
persistence baseline so the case still validates.

Deterministic (no randomness, fixed iteration order), stdlib only, no network.
Reads every <id>.in in the input directory and writes one <id>.out per case.
"""

import json
import math
import os
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

# The grader's -P leaves /bot off sys.path: put it back first, so a module
# shipped beside this file would import; this entry is one file, but keep it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

INPUT_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
Z = [-1.6448536269514722, -0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722]

# Reference-set curation (see module docstring).
MIN_DAY_HOURS = 20
PEAK_RATIO_CAP = 10.0
PRE_DAYS = 3
PRE_RATIO_MIN = 3.0
MIN_CURVES = 5
MIN_POINTS_PER_HOUR = 5

# Spread of the forecast, in log units: residual MAD scaled to a sigma.
SIGMA_FLOOR = 0.40
SIGMA_CAP = 1.00

# Persistence fallback (the house baseline's spread).
BASE_SIGMA = 0.15


def parse_time(text):
    """ISO-8601 UTC timestamp, or None when the field is free text."""
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def round2(x):
    """Round to 2 decimals, half up (the starter's convention)."""
    scaled = x * 100
    whole = math.floor(scaled)
    if scaled - whole >= 0.5:
        whole += 1
    value = whole / 100
    return int(value) if value == int(value) else value


def median_or_none(values):
    return statistics.median(values) if values else None


def reference_curves(case):
    """Curated (hour-1 print, {hour: viewers}, pre-release median) per launch."""
    curves = []
    for comp in case.get("comparables") or []:
        name = comp.get("name") or ""
        if "Grand Theft Auto VI" in name:
            continue  # pre-release category history, not a launch
        day_start = parse_time(comp.get("day_start"))
        if day_start is None:
            continue
        hours = {}
        pre = []
        for row in comp.get("hourly") or []:
            at = parse_time(row.get("from"))
            if at is None:
                continue
            viewers = row.get("viewers")
            if not isinstance(viewers, (int, float)) or viewers <= 0:
                continue
            if day_start <= at < day_start + timedelta(days=1):
                hours[int((at - day_start).total_seconds() // 3600) + 1] = float(viewers)
            elif day_start - timedelta(days=PRE_DAYS) <= at < day_start:
                pre.append(float(viewers))
        if len(hours) < MIN_DAY_HOURS or 1 not in hours:
            continue
        hour1 = hours[1]
        peak = max(hours.values())
        if peak / hour1 > PEAK_RATIO_CAP:
            continue
        pre_med = median_or_none(pre)
        if pre_med is not None and pre_med > 0 and hour1 / pre_med < PRE_RATIO_MIN:
            continue  # already live in early access: flat release day
        curves.append((hour1, hours, pre_med))
    return curves


def fit_hour(points, x_target):
    """OLS line of log-ratio on log hour-1 print; returns (median log-ratio, sigma).

    points: [(log hour-1, log ratio)] for this hour across reference launches.
    x_target is clamped to the reference range before it is evaluated.
    """
    xs = [x for x, _ in points]
    ds = [d for _, d in points]
    xbar = statistics.mean(xs)
    dbar = statistics.mean(ds)
    xvar = statistics.pvariance(xs)
    if xvar > 0:
        cov = sum((x - xbar) * (d - dbar) for x, d in points) / len(points)
        beta = cov / xvar
    else:
        beta = 0.0
    alpha = dbar - beta * xbar
    x_eval = min(max(xs), max(min(xs), x_target))
    pred = alpha + beta * x_eval
    residuals = sorted(d - (alpha + beta * x) for x, d in points)
    med_r = statistics.median(residuals)
    # Centre on the conditional MEDIAN, not the OLS mean: the residual spread
    # is right-skewed (a launch can ramp 9x but can only fall so far), so the
    # mean sits above the typical launch; the median is what the pinball loss
    # at tau = 0.5 rewards. Shifting by the median residual does that.
    pred = pred + med_r
    mad = statistics.median([abs(r - med_r) for r in residuals])
    sigma = 1.4826 * mad
    sigma = min(SIGMA_CAP, max(SIGMA_FLOOR, sigma))
    return pred, sigma


def model_forecast(p1, curves):
    """The comparable-regression forecast: {hour: [q05, q25, q50, q75, q95]}."""
    if len(curves) < MIN_CURVES:
        raise ValueError("too few reference launches")
    x_target = math.log(p1)
    forecast = {}
    for hour in range(2, 25):
        points = []
        for hour1, hours, _pre in curves:
            if hour in hours and hours[hour] > 0:
                points.append((math.log(hour1), math.log(hours[hour] / hour1)))
        if len(points) < MIN_POINTS_PER_HOUR:
            raise ValueError(f"too few reference points for hour {hour}")
        pred, sigma = fit_hour(points, x_target)
        forecast[hour] = [p1 * math.exp(pred + z * sigma) for z in Z]
    return forecast


def persistence_forecast(p1):
    """House baseline: every hour stays at hour 1, spread widening like sqrt(h)."""
    out = {}
    for hour in range(2, 25):
        out[hour] = [p1 * math.exp(z * BASE_SIGMA * math.sqrt(hour - 1)) for z in Z]
    return out


def clean_row(quantiles):
    """Round, clamp to (0, 1e9], and force non-decreasing order."""
    cleaned = []
    prev = 0.0
    for q in quantiles:
        value = round2(min(1e9, max(0.01, float(q))))
        if value < prev:
            value = prev
        cleaned.append(value)
        prev = value
    return cleaned


def forecast_case(case, name):
    if case.get("levels") != LEVELS:
        raise ValueError(f"{name} asks for levels {case.get('levels')}, not {LEVELS}")
    known = case.get("known") or []
    first = next((k for k in known if k.get("hour") == 1), None)
    if first is None and known:
        first = known[0]
    if first is None:
        raise ValueError(f"{name} has no hour-1 print")
    p1 = max(1.0, float(first["viewers"]))
    try:
        curves = reference_curves(case)
        forecast = model_forecast(p1, curves)
    except Exception:
        forecast = persistence_forecast(p1)
    rows = []
    for row in case["forecast"]:
        hour = row["hour"]
        rows.append({"hour": hour, "q": clean_row(forecast[hour])})
    return {"hours": rows}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INPUT_DIR.glob("*.in")):
        case = json.loads(path.read_text(encoding="utf-8"))
        forecast = forecast_case(case, path.name)
        (OUTPUT_DIR / f"{path.stem}.out").write_text(
            json.dumps(forecast, separators=(",", ":")) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
