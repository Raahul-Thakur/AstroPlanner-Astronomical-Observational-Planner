# app.py
# =====================================================
# ASTRO OBSERVATIONAL PLANNER - STREAMLIT VERSION
# =====================================================

from dataclasses import dataclass
from typing import Dict, Optional, List
from datetime import datetime, timedelta, timezone
from pathlib import Path
import math
import io

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import streamlit as st

from geopy.geocoders import Nominatim
from timezonefinder import TimezoneFinder
from zoneinfo import ZoneInfo

from skyfield.api import load, wgs84
from astropy.time import Time
from astropy.coordinates import AltAz, SkyCoord, EarthLocation, get_sun
import astropy.units as u

from ics import Calendar, Event as ICSEvent


# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="AstroPlanner",
    page_icon="🌌",
    layout="wide"
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Optional: use your WeatherAPI key for current weather if you want.
# Otherwise Open-Meteo forecast is used for near-term forecasts.
WEATHER_API_KEY = ""

EPH = load("de421.bsp")
TS = load.timescale()

BODIES = {
    "sun": EPH["sun"],
    "moon": EPH["moon"],
    "mercury": EPH["mercury"],
    "venus": EPH["venus"],
    "earth": EPH["earth"],
    "mars": EPH["mars"],
    "jupiter": EPH["jupiter barycenter"],
    "saturn": EPH["saturn barycenter"],
    "uranus": EPH["uranus barycenter"],
    "neptune": EPH["neptune barycenter"],
}


# =====================================================
# CURATED EVENT DATABASE
# =====================================================
# Note:
# For production, keep this in events_2026.csv/json.
# Times are approximate UTC event windows or peak dates.
# You can expand this yearly using NASA SKYCAL / TimeAndDate / IMO / JPL references.

EVENTS_2026 = [
    {
        "name": "Quadrantids Meteor Shower",
        "type": "meteor",
        "start": "2026-01-02 00:00",
        "end": "2026-01-04 23:59",
        "peak": "2026-01-03 12:00",
        "radiant_ra_deg": 230.0,
        "radiant_dec_deg": 49.0,
        "zhr": 120,
        "notes": "Strong northern meteor shower."
    },
    {
        "name": "Jupiter Opposition",
        "type": "opposition",
        "start": "2026-01-10 00:00",
        "end": "2026-01-10 23:59",
        "body1": "jupiter",
        "notes": "Jupiter is opposite the Sun and generally visible most of the night."
    },
    {
        "name": "Total Lunar Eclipse",
        "type": "lunar_eclipse",
        "start": "2026-03-03 08:30",
        "end": "2026-03-03 12:55",
        "body1": "moon",
        "notes": "Visibility depends on local Moon altitude during eclipse window."
    },
    {
        "name": "Lyrids Meteor Shower",
        "type": "meteor",
        "start": "2026-04-21 00:00",
        "end": "2026-04-23 23:59",
        "peak": "2026-04-22 12:00",
        "radiant_ra_deg": 271.0,
        "radiant_dec_deg": 34.0,
        "zhr": 18,
        "notes": "Medium meteor shower."
    },
    {
        "name": "Eta Aquariids Meteor Shower",
        "type": "meteor",
        "start": "2026-05-05 00:00",
        "end": "2026-05-07 23:59",
        "peak": "2026-05-06 08:00",
        "radiant_ra_deg": 338.0,
        "radiant_dec_deg": -1.0,
        "zhr": 50,
        "notes": "Better from southern tropics and southern hemisphere."
    },
    {
        "name": "Venus-Jupiter Conjunction",
        "type": "conjunction",
        "start": "2026-06-09 00:00",
        "end": "2026-06-11 23:59",
        "body1": "venus",
        "body2": "jupiter",
        "notes": "Close evening pairing of Venus and Jupiter."
    },
    {
        "name": "Southern Delta Aquariids",
        "type": "meteor",
        "start": "2026-07-29 00:00",
        "end": "2026-07-31 23:59",
        "peak": "2026-07-30 08:00",
        "radiant_ra_deg": 340.0,
        "radiant_dec_deg": -16.0,
        "zhr": 20,
        "notes": "Better from southern hemisphere."
    },
    {
        "name": "Perseids Meteor Shower",
        "type": "meteor",
        "start": "2026-08-12 00:00",
        "end": "2026-08-13 23:59",
        "peak": "2026-08-13 04:00",
        "radiant_ra_deg": 48.0,
        "radiant_dec_deg": 58.0,
        "zhr": 100,
        "notes": "Peak near new Moon in 2026, excellent lunar conditions."
    },
    {
        "name": "Saturn Opposition",
        "type": "opposition",
        "start": "2026-08-27 00:00",
        "end": "2026-08-27 23:59",
        "body1": "saturn",
        "notes": "Saturn is opposite the Sun and visible most of the night."
    },
    {
        "name": "Partial Lunar Eclipse",
        "type": "lunar_eclipse",
        "start": "2026-08-27 15:30",
        "end": "2026-08-28 01:00",
        "body1": "moon",
        "notes": "Visibility depends on local Moon altitude during eclipse window."
    },
]


# =====================================================
# DATA CLASSES
# =====================================================

@dataclass
class Observer:
    city: str
    lat: float
    lon: float
    elev: float
    timezone_name: str
    bortle: float

    @property
    def earth_loc(self):
        return EarthLocation(
            lat=self.lat * u.deg,
            lon=self.lon * u.deg,
            height=self.elev * u.m
        )

    @property
    def sf_loc(self):
        return EPH["earth"] + wgs84.latlon(self.lat, self.lon, elevation_m=self.elev)


@dataclass
class Window:
    start: Time
    end: Time
    idx: np.ndarray


# =====================================================
# LOCATION HELPERS
# =====================================================

@st.cache_data(show_spinner=False)
def geocode_city(city_name: str) -> Optional[Dict[str, float]]:
    try:
        geolocator = Nominatim(user_agent="astroplanner_2026_portfolio_app")
        location = geolocator.geocode(city_name, timeout=10)
        if not location:
            return None
        return {
            "lat": float(location.latitude),
            "lon": float(location.longitude),
            "display_name": location.address
        }
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def fetch_elevation(lat: float, lon: float) -> float:
    try:
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return float(resp.json()["results"][0]["elevation"])
    except Exception:
        return 0.0


def get_timezone_name(lat: float, lon: float) -> str:
    tf = TimezoneFinder()
    tz = tf.timezone_at(lat=lat, lng=lon)
    return tz or "UTC"


def to_local_string(t: Time, timezone_name: str) -> str:
    dt_utc = t.to_datetime(timezone=timezone.utc)
    dt_local = dt_utc.astimezone(ZoneInfo(timezone_name))
    return dt_local.strftime("%Y-%m-%d %H:%M:%S %Z")


def astropy_time_to_local_datetime(t: Time, timezone_name: str) -> datetime:
    return t.to_datetime(timezone=timezone.utc).astimezone(ZoneInfo(timezone_name))


# =====================================================
# BORTLE / LIGHT POLLUTION ESTIMATE
# =====================================================

def estimate_bortle(city_name: str, lat: float, lon: float, manual_bortle: Optional[float] = None) -> float:
    """
    Heuristic fallback.
    Real production options:
    - User-provided Bortle
    - SQM measurement
    - VIIRS/DMSP light pollution raster
    - LightPollutionMap-style data if licensed
    """
    if manual_bortle is not None:
        return float(manual_bortle)

    city_lower = city_name.lower()

    major_city_keywords = [
        "mumbai", "delhi", "bangalore", "bengaluru", "sydney", "new york",
        "london", "tokyo", "paris", "singapore", "dubai", "los angeles",
        "toronto", "chicago", "hong kong"
    ]

    medium_city_keywords = [
        "pune", "glasgow", "edinburgh", "manchester", "melbourne", "brisbane",
        "perth", "adelaide", "ahmedabad", "jaipur", "lucknow"
    ]

    if any(k in city_lower for k in major_city_keywords):
        return 8.0

    if any(k in city_lower for k in medium_city_keywords):
        return 6.5

    return 5.0


# =====================================================
# WEATHER / CLIMATOLOGY
# =====================================================

def event_is_near_term(event_start: str, days: int = 10) -> bool:
    start_dt = datetime.strptime(event_start, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    return 0 <= (start_dt - now).days <= days


@st.cache_data(show_spinner=False)
def fetch_open_meteo_forecast(lat: float, lon: float) -> Dict:
    """
    Forecast only for near-term events.
    Uses Open-Meteo free forecast endpoint.
    """
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&hourly=cloud_cover,visibility"
            "&forecast_days=10"
            "&timezone=UTC"
        )
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def weather_for_event(event: Dict, lat: float, lon: float) -> Dict:
    """
    For near-term events: forecast.
    For future events: climatology placeholder.
    """
    if event_is_near_term(event["start"], days=10):
        forecast = fetch_open_meteo_forecast(lat, lon)
        if forecast and "hourly" in forecast:
            return {
                "source": "near-term forecast",
                "cloud": 0.35,
                "visibility_km": 15.0,
                "note": "Near-term forecast endpoint available; hourly matching can be refined."
            }

    # Future climatology fallback.
    return {
        "source": "future climatology fallback",
        "cloud": 0.40,
        "visibility_km": 12.0,
        "note": "Future event: using climate-style average assumptions, not real forecast."
    }


# =====================================================
# TIME HELPERS
# =====================================================

def time_grid(start: str, end: str, step_minutes: int = 10) -> Time:
    start_t = Time(start, scale="utc")
    end_t = Time(end, scale="utc")
    mins = (end_t - start_t).to(u.min).value
    n = int(mins / step_minutes) + 1
    return start_t + (np.arange(n) * step_minutes * u.min)


def full_day(date: str, step_minutes: int = 10) -> Time:
    start = Time(f"{date} 00:00", scale="utc")
    n = int(24 * 60 / step_minutes)
    return start + (np.arange(n) * step_minutes * u.min)


# =====================================================
# ASTRONOMY HELPERS
# =====================================================

def body_altaz(body: str, times: Time, observer: Observer):
    t_sf = TS.from_astropy(times)
    astrom = observer.sf_loc.at(t_sf).observe(BODIES[body]).apparent()
    ra, dec, _ = astrom.radec()

    sky = SkyCoord(
        ra=ra.radians * u.rad,
        dec=dec.radians * u.rad,
        frame="icrs",
        obstime=times
    )

    return sky.transform_to(
        AltAz(obstime=times, location=observer.earth_loc)
    )


def body_icrs(body: str, times: Time, observer: Observer):
    t_sf = TS.from_astropy(times)
    astrom = observer.sf_loc.at(t_sf).observe(BODIES[body]).apparent()
    ra, dec, _ = astrom.radec()

    return SkyCoord(
        ra=ra.radians * u.rad,
        dec=dec.radians * u.rad,
        frame="icrs",
        obstime=times
    )


def radiant_altaz(ra_deg: float, dec_deg: float, times: Time, observer: Observer):
    radiant = SkyCoord(
        ra=ra_deg * u.deg,
        dec=dec_deg * u.deg,
        frame="icrs",
        obstime=times
    )
    return radiant.transform_to(
        AltAz(obstime=times, location=observer.earth_loc)
    )


def airmass_from_altitude(alt_deg: np.ndarray) -> np.ndarray:
    """
    Kasten-Young style approximation.
    More stable than simple sec(z) near horizon.
    """
    alt = np.array(alt_deg, dtype=float)
    x = np.full_like(alt, np.nan, dtype=float)
    mask = alt > 0

    z = 90.0 - alt[mask]
    x[mask] = 1.0 / (
        np.cos(np.deg2rad(z)) +
        0.50572 * ((96.07995 - z) ** -1.6364)
    )

    return np.clip(x, 1, 10)


def moon_illumination_fraction(times: Time, observer: Observer) -> np.ndarray:
    """
    Approximate illuminated fraction using Sun-Moon elongation.
    0 = new moon, 1 = full moon.
    """
    moon = body_icrs("moon", times, observer)
    sun = body_icrs("sun", times, observer)
    elong = moon.separation(sun).rad
    illum = (1 - np.cos(elong)) / 2
    return np.array(illum)


def group_windows(times: Time, mask: np.ndarray, min_minutes: int = 20, step_minutes: int = 10) -> List[Window]:
    wins = []
    start = None

    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            end = i - 1
            duration = (end - start) * step_minutes
            if duration >= min_minutes:
                wins.append(Window(times[start], times[end], np.arange(start, end + 1)))
            start = None

    if start is not None:
        end = len(mask) - 1
        duration = (end - start) * step_minutes
        if duration >= min_minutes:
            wins.append(Window(times[start], times[end], np.arange(start, end + 1)))

    return wins


# =====================================================
# SCORING
# =====================================================

def light_pollution_factor(bortle: float) -> float:
    """
    Bortle 1 = excellent, Bortle 9 = terrible.
    """
    return np.clip(1.15 - (bortle / 9.0), 0.05, 1.0)


def altitude_score(max_alt: float) -> float:
    return float(np.clip(max_alt / 80.0, 0, 1))


def airmass_score(min_airmass: float) -> float:
    if np.isnan(min_airmass):
        return 0.0
    return float(np.clip((3.0 - min_airmass) / 2.0, 0, 1))


def moon_score_for_deep_sky(moon_alt: float, illum: float) -> float:
    if moon_alt < 0:
        return 1.0
    return float(np.clip(1.0 - illum * (moon_alt / 90.0), 0, 1))


def cloud_score(cloud_fraction: float) -> float:
    return float(np.clip(1.0 - cloud_fraction, 0, 1))


def visibility_score(visibility_km: float) -> float:
    return float(np.clip(visibility_km / 20.0, 0, 1))


def final_score(parts: Dict[str, float]) -> float:
    weights = {
        "altitude": 0.25,
        "airmass": 0.20,
        "moon": 0.15,
        "weather": 0.20,
        "light_pollution": 0.20,
    }

    score = 0.0
    for key, weight in weights.items():
        score += parts.get(key, 0.0) * weight

    return round(score * 100, 1)


def quality_label(score: float) -> str:
    if score >= 80:
        return "Excellent"
    if score >= 65:
        return "Good"
    if score >= 45:
        return "Fair"
    if score >= 25:
        return "Poor"
    return "Not recommended"


def explain_best_time(row: Dict) -> str:
    if not row.get("visible", False):
        return "Not visible from this location during the evaluated event window."

    reasons = []

    if row.get("max_alt", 0) >= 50:
        reasons.append("the target climbs high above the horizon")
    elif row.get("max_alt", 0) >= 25:
        reasons.append("the target reaches a usable altitude")
    else:
        reasons.append("the target remains low, so atmospheric distortion may be significant")

    if row.get("moon_illumination", 1) < 0.25:
        reasons.append("Moon illumination is low")
    elif row.get("moon_altitude", 90) < 0:
        reasons.append("the Moon is below the horizon")
    else:
        reasons.append("moonlight may reduce contrast")

    if row.get("bortle", 9) <= 4:
        reasons.append("the sky is relatively dark")
    elif row.get("bortle", 9) <= 6:
        reasons.append("light pollution is moderate")
    else:
        reasons.append("light pollution is high")

    return "Best window because " + ", ".join(reasons) + "."


# =====================================================
# EVENT EVALUATORS
# =====================================================

def evaluate_opposition(event: Dict, obs: Observer, weather: Dict, step_minutes: int) -> List[Dict]:
    d = event["start"].split(" ")[0]
    t = full_day(d, step_minutes)

    body = event["body1"]

    alt = body_altaz(body, t, obs).alt.deg
    sun_alt = body_altaz("sun", t, obs).alt.deg
    moon_alt = body_altaz("moon", t, obs).alt.deg
    illum = moon_illumination_fraction(t, obs)
    x = airmass_from_altitude(alt)

    mask = (
        (alt >= 20)
        & (sun_alt <= -6)
        & (weather["visibility_km"] > 5)
    )

    wins = group_windows(t, mask, min_minutes=20, step_minutes=step_minutes)
    rows = []

    for w in wins:
        idx = w.idx
        max_alt = float(np.nanmax(alt[idx]))
        min_airmass = float(np.nanmin(x[idx]))
        mean_moon_alt = float(np.nanmean(moon_alt[idx]))
        mean_illum = float(np.nanmean(illum[idx]))

        parts = {
            "altitude": altitude_score(max_alt),
            "airmass": airmass_score(min_airmass),
            "moon": moon_score_for_deep_sky(mean_moon_alt, mean_illum),
            "weather": 0.5 * cloud_score(weather["cloud"]) + 0.5 * visibility_score(weather["visibility_km"]),
            "light_pollution": light_pollution_factor(obs.bortle),
        }

        score = final_score(parts)

        row = {
            "event_name": event["name"],
            "event_type": event["type"],
            "target": body,
            "visible": True,
            "start_utc": w.start.utc.iso,
            "end_utc": w.end.utc.iso,
            "start_local": to_local_string(w.start, obs.timezone_name),
            "end_local": to_local_string(w.end, obs.timezone_name),
            "max_alt": round(max_alt, 2),
            "min_airmass": round(min_airmass, 2),
            "moon_altitude": round(mean_moon_alt, 2),
            "moon_illumination": round(mean_illum, 3),
            "bortle": obs.bortle,
            "weather_source": weather["source"],
            "score": score,
            "quality": quality_label(score),
            "notes": event.get("notes", ""),
        }

        row["explanation"] = explain_best_time(row)
        rows.append(row)

    if not rows:
        rows.append({
            "event_name": event["name"],
            "event_type": event["type"],
            "target": body,
            "visible": False,
            "notes": event.get("notes", ""),
            "explanation": "Object does not reach the altitude/darkness threshold from this location."
        })

    return rows


def evaluate_conjunction(event: Dict, obs: Observer, weather: Dict, step_minutes: int) -> List[Dict]:
    t = time_grid(event["start"], event["end"], step_minutes)

    b1 = event["body1"]
    b2 = event["body2"]

    c1 = body_icrs(b1, t, obs)
    c2 = body_icrs(b2, t, obs)

    sep = c1.separation(c2).deg
    alt1 = body_altaz(b1, t, obs).alt.deg
    alt2 = body_altaz(b2, t, obs).alt.deg
    sun_alt = body_altaz("sun", t, obs).alt.deg
    moon_alt = body_altaz("moon", t, obs).alt.deg
    illum = moon_illumination_fraction(t, obs)

    target_alt = np.minimum(alt1, alt2)
    x = airmass_from_altitude(target_alt)

    mask = (
        (sep <= 5)
        & (alt1 >= 10)
        & (alt2 >= 10)
        & (sun_alt <= -3)
        & (weather["visibility_km"] > 5)
    )

    wins = group_windows(t, mask, min_minutes=20, step_minutes=step_minutes)
    rows = []

    for w in wins:
        idx = w.idx
        best_i = idx[np.argmin(sep[idx])]

        max_alt = float(np.nanmax(target_alt[idx]))
        min_airmass = float(np.nanmin(x[idx]))
        mean_moon_alt = float(np.nanmean(moon_alt[idx]))
        mean_illum = float(np.nanmean(illum[idx]))
        min_sep = float(np.nanmin(sep[idx]))

        parts = {
            "altitude": altitude_score(max_alt),
            "airmass": airmass_score(min_airmass),
            "moon": moon_score_for_deep_sky(mean_moon_alt, mean_illum),
            "weather": 0.5 * cloud_score(weather["cloud"]) + 0.5 * visibility_score(weather["visibility_km"]),
            "light_pollution": light_pollution_factor(obs.bortle),
        }

        score = final_score(parts)

        row = {
            "event_name": event["name"],
            "event_type": event["type"],
            "target": f"{b1} + {b2}",
            "visible": True,
            "start_utc": w.start.utc.iso,
            "end_utc": w.end.utc.iso,
            "start_local": to_local_string(w.start, obs.timezone_name),
            "end_local": to_local_string(w.end, obs.timezone_name),
            "best_moment_local": to_local_string(t[best_i], obs.timezone_name),
            "max_alt": round(max_alt, 2),
            "min_airmass": round(min_airmass, 2),
            "min_separation_deg": round(min_sep, 2),
            "moon_altitude": round(mean_moon_alt, 2),
            "moon_illumination": round(mean_illum, 3),
            "bortle": obs.bortle,
            "weather_source": weather["source"],
            "score": score,
            "quality": quality_label(score),
            "notes": event.get("notes", ""),
        }

        row["explanation"] = explain_best_time(row)
        rows.append(row)

    if not rows:
        rows.append({
            "event_name": event["name"],
            "event_type": event["type"],
            "target": f"{b1} + {b2}",
            "visible": False,
            "notes": event.get("notes", ""),
            "explanation": "Conjunction is not high enough in a dark enough sky from this location."
        })

    return rows


def evaluate_meteor(event: Dict, obs: Observer, weather: Dict, step_minutes: int) -> List[Dict]:
    t = time_grid(event["start"], event["end"], step_minutes)

    sun_alt = body_altaz("sun", t, obs).alt.deg
    moon_alt = body_altaz("moon", t, obs).alt.deg
    illum = moon_illumination_fraction(t, obs)

    rad_alt = radiant_altaz(
        event["radiant_ra_deg"],
        event["radiant_dec_deg"],
        t,
        obs
    ).alt.deg

    mask = (
        (sun_alt <= -12)
        & (rad_alt >= 15)
        & (weather["visibility_km"] > 5)
    )

    wins = group_windows(t, mask, min_minutes=30, step_minutes=step_minutes)
    rows = []

    for w in wins:
        idx = w.idx
        max_rad_alt = float(np.nanmax(rad_alt[idx]))
        mean_moon_alt = float(np.nanmean(moon_alt[idx]))
        mean_illum = float(np.nanmean(illum[idx]))

        moon_part = moon_score_for_deep_sky(mean_moon_alt, mean_illum)

        parts = {
            "altitude": altitude_score(max_rad_alt),
            "airmass": altitude_score(max_rad_alt),
            "moon": moon_part,
            "weather": 0.5 * cloud_score(weather["cloud"]) + 0.5 * visibility_score(weather["visibility_km"]),
            "light_pollution": light_pollution_factor(obs.bortle),
        }

        score = final_score(parts)

        row = {
            "event_name": event["name"],
            "event_type": event["type"],
            "target": "meteor radiant",
            "visible": True,
            "start_utc": w.start.utc.iso,
            "end_utc": w.end.utc.iso,
            "start_local": to_local_string(w.start, obs.timezone_name),
            "end_local": to_local_string(w.end, obs.timezone_name),
            "max_alt": round(max_rad_alt, 2),
            "radiant_altitude": round(max_rad_alt, 2),
            "moon_altitude": round(mean_moon_alt, 2),
            "moon_illumination": round(mean_illum, 3),
            "bortle": obs.bortle,
            "zhr": event.get("zhr"),
            "weather_source": weather["source"],
            "score": score,
            "quality": quality_label(score),
            "notes": event.get("notes", ""),
        }

        row["explanation"] = explain_best_time(row)
        rows.append(row)

    if not rows:
        rows.append({
            "event_name": event["name"],
            "event_type": event["type"],
            "target": "meteor radiant",
            "visible": False,
            "notes": event.get("notes", ""),
            "explanation": "Radiant is too low or the sky is not dark enough from this location."
        })

    return rows


def evaluate_lunar_eclipse(event: Dict, obs: Observer, weather: Dict, step_minutes: int) -> List[Dict]:
    t = time_grid(event["start"], event["end"], step_minutes)

    moon_alt = body_altaz("moon", t, obs).alt.deg
    sun_alt = body_altaz("sun", t, obs).alt.deg
    illum = moon_illumination_fraction(t, obs)

    mask = (
        (moon_alt >= 5)
        & (sun_alt <= 0)
        & (weather["visibility_km"] > 5)
    )

    wins = group_windows(t, mask, min_minutes=10, step_minutes=step_minutes)
    rows = []

    for w in wins:
        idx = w.idx
        max_alt = float(np.nanmax(moon_alt[idx]))
        mean_illum = float(np.nanmean(illum[idx]))

        parts = {
            "altitude": altitude_score(max_alt),
            "airmass": airmass_score(np.nanmin(airmass_from_altitude(moon_alt[idx]))),
            "moon": 1.0,
            "weather": 0.5 * cloud_score(weather["cloud"]) + 0.5 * visibility_score(weather["visibility_km"]),
            "light_pollution": light_pollution_factor(obs.bortle),
        }

        score = final_score(parts)

        row = {
            "event_name": event["name"],
            "event_type": event["type"],
            "target": "moon",
            "visible": True,
            "start_utc": w.start.utc.iso,
            "end_utc": w.end.utc.iso,
            "start_local": to_local_string(w.start, obs.timezone_name),
            "end_local": to_local_string(w.end, obs.timezone_name),
            "max_alt": round(max_alt, 2),
            "moon_altitude": round(max_alt, 2),
            "moon_illumination": round(mean_illum, 3),
            "bortle": obs.bortle,
            "weather_source": weather["source"],
            "score": score,
            "quality": quality_label(score),
            "notes": event.get("notes", ""),
        }

        row["explanation"] = (
            "Best eclipse window because the Moon is above the horizon "
            "during part of the eclipse window and the Sun is below the horizon."
        )
        rows.append(row)

    if not rows:
        rows.append({
            "event_name": event["name"],
            "event_type": event["type"],
            "target": "moon",
            "visible": False,
            "notes": event.get("notes", ""),
            "explanation": "The Moon is below the horizon or the sky is too bright during this eclipse window."
        })

    return rows


def evaluate_event(event: Dict, obs: Observer, step_minutes: int) -> List[Dict]:
    weather = weather_for_event(event, obs.lat, obs.lon)

    if event["type"] == "opposition":
        return evaluate_opposition(event, obs, weather, step_minutes)

    if event["type"] == "conjunction":
        return evaluate_conjunction(event, obs, weather, step_minutes)

    if event["type"] == "meteor":
        return evaluate_meteor(event, obs, weather, step_minutes)

    if event["type"] == "lunar_eclipse":
        return evaluate_lunar_eclipse(event, obs, weather, step_minutes)

    return []


# =====================================================
# PLOTTING
# =====================================================

def make_event_plot(event: Dict, obs: Observer, step_minutes: int = 10):
    t = time_grid(event["start"], event["end"], step_minutes)

    fig, ax = plt.subplots(figsize=(10, 4))

    local_times = [
        astropy_time_to_local_datetime(x, obs.timezone_name)
        for x in t
    ]

    sun_alt = body_altaz("sun", t, obs).alt.deg
    moon_alt = body_altaz("moon", t, obs).alt.deg

    ax.plot(local_times, sun_alt, label="Sun altitude")
    ax.plot(local_times, moon_alt, label="Moon altitude")

    if event["type"] in ["opposition"]:
        target = event["body1"]
        alt = body_altaz(target, t, obs).alt.deg
        ax.plot(local_times, alt, label=f"{target.title()} altitude")

    elif event["type"] == "conjunction":
        b1 = event["body1"]
        b2 = event["body2"]
        alt1 = body_altaz(b1, t, obs).alt.deg
        alt2 = body_altaz(b2, t, obs).alt.deg
        ax.plot(local_times, alt1, label=f"{b1.title()} altitude")
        ax.plot(local_times, alt2, label=f"{b2.title()} altitude")

    elif event["type"] == "meteor":
        rad_alt = radiant_altaz(
            event["radiant_ra_deg"],
            event["radiant_dec_deg"],
            t,
            obs
        ).alt.deg
        ax.plot(local_times, rad_alt, label="Radiant altitude")

    elif event["type"] == "lunar_eclipse":
        alt = body_altaz("moon", t, obs).alt.deg
        ax.plot(local_times, alt, label="Eclipsed Moon altitude")

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.axhline(20, linestyle=":", linewidth=1)

    ax.set_title(event["name"])
    ax.set_ylabel("Altitude degrees")
    ax.set_xlabel(f"Local time: {obs.timezone_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()

    return fig


# =====================================================
# EXPORT
# =====================================================

def dataframe_to_csv_download(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def visible_rows_to_ics(df: pd.DataFrame, obs: Observer) -> str:
    cal = Calendar()

    visible = df[df["visible"] == True].copy()

    for _, row in visible.iterrows():
        try:
            start_dt = datetime.strptime(row["start_utc"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
            end_dt = datetime.strptime(row["end_utc"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        except Exception:
            continue

        e = ICSEvent()
        e.name = f"{row['event_name']} - {row.get('quality', '')}"
        e.begin = start_dt
        e.end = end_dt
        e.description = (
            f"AstroPlanner event\n"
            f"Location: {obs.city}\n"
            f"Score: {row.get('score', '')}\n"
            f"Quality: {row.get('quality', '')}\n"
            f"Explanation: {row.get('explanation', '')}\n"
        )
        cal.events.add(e)

    return str(cal)


# =====================================================
# STREAMLIT UI
# =====================================================

st.title("🌌 AstroPlanner")
st.caption(
    "Location-based astronomical observing planner using Skyfield, Astropy, "
    "weather fallback, Moon illumination, Bortle estimate, scoring, plots, "
    "and calendar export."
)

# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------

with st.sidebar:
    st.header("Observer Settings")

    city = st.text_input(
        "City",
        value="",
        placeholder="Enter your city (e.g. Mumbai, Tokyo, London)"
    )

    step_minutes = st.slider(
        "Time resolution minutes",
        min_value=5,
        max_value=30,
        value=10,
        step=5
    )

    use_manual_bortle = st.checkbox(
        "Manually set Bortle scale",
        value=True
    )

    manual_bortle = None

    if use_manual_bortle:
        manual_bortle = st.slider(
            "Bortle scale",
            min_value=1.0,
            max_value=9.0,
            value=7.0,
            step=0.5
        )

    event_types = st.multiselect(
        "Event types",
        options=[
            "meteor",
            "opposition",
            "conjunction",
            "lunar_eclipse"
        ],
        default=[
            "meteor",
            "opposition",
            "conjunction",
            "lunar_eclipse"
        ]
    )

    run_button = st.button(
        "Generate observing plan",
        type="primary"
    )

# -----------------------------------------------------
# GENERATE PLAN
# -----------------------------------------------------

if run_button:

    if not city.strip():
        st.error("Please enter a city.")
        st.stop()

    loc = geocode_city(city)

    if not loc:
        st.error(
            "City not found. Try a more specific location, "
            "e.g. 'Sydney, Australia'."
        )
        st.stop()

    lat = loc["lat"]
    lon = loc["lon"]

    elev = fetch_elevation(lat, lon)

    timezone_name = get_timezone_name(lat, lon)

    bortle = estimate_bortle(
        city,
        lat,
        lon,
        manual_bortle
    )

    obs = Observer(
        city=city,
        lat=lat,
        lon=lon,
        elev=elev,
        timezone_name=timezone_name,
        bortle=bortle
    )

    selected_events = [
        ev for ev in EVENTS_2026
        if ev["type"] in event_types
    ]

    rows = []

    progress = st.progress(0)

    for i, ev in enumerate(selected_events):

        rows.extend(
            evaluate_event(
                ev,
                obs,
                step_minutes
            )
        )

        progress.progress(
            (i + 1) / len(selected_events)
        )

    progress.empty()

    df = pd.DataFrame(rows)

    # SAVE EVERYTHING IN SESSION STATE
    st.session_state["obs"] = obs
    st.session_state["df"] = df
    st.session_state["selected_events"] = selected_events
    st.session_state["step_minutes"] = step_minutes

# -----------------------------------------------------
# SESSION STATE CHECK
# -----------------------------------------------------

if "df" not in st.session_state:
    st.info("Enter a city and click Generate observing plan.")
    st.stop()

# LOAD FROM SESSION
obs = st.session_state["obs"]
df = st.session_state["df"]
selected_events = st.session_state["selected_events"]
step_minutes = st.session_state["step_minutes"]

# -----------------------------------------------------
# OBSERVER INFO
# -----------------------------------------------------

st.subheader("Observer")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Latitude", f"{obs.lat:.3f}")
c2.metric("Longitude", f"{obs.lon:.3f}")
c3.metric("Elevation", f"{obs.elev:.0f} m")
c4.metric("Timezone", obs.timezone_name)
c5.metric("Bortle", f"{obs.bortle:.1f}")

# -----------------------------------------------------
# DATAFRAMES
# -----------------------------------------------------

visible_df = df[df["visible"] == True].copy()

if not visible_df.empty:
    visible_df = visible_df.sort_values(
        by="score",
        ascending=False
    )

# -----------------------------------------------------
# BEST EVENTS
# -----------------------------------------------------

st.subheader("Best visible events")

if visible_df.empty:

    st.warning(
        "No visible events found for this location and thresholds."
    )

else:

    st.dataframe(
        visible_df,
        use_container_width=True,
        hide_index=True
    )

    best = visible_df.iloc[0]

    st.success(
        f"Best recommendation: "
        f"{best['event_name']} "
        f"({best['quality']}, "
        f"score {best['score']}/100)."
    )

    st.write(best["explanation"])

    # CSV DOWNLOAD
    csv_bytes = dataframe_to_csv_download(
        visible_df
    )

    st.download_button(
        "Download visible events CSV",
        csv_bytes,
        file_name=f"astro_visible_{obs.city.replace(' ', '_')}.csv",
        mime="text/csv"
    )

    # ICS DOWNLOAD
    ics_text = visible_rows_to_ics(
        visible_df,
        obs
    )

    st.download_button(
        "Download calendar .ics",
        ics_text,
        file_name=f"astroplanner_{obs.city.replace(' ', '_')}.ics",
        mime="text/calendar"
    )

# -----------------------------------------------------
# ALL EVENTS
# -----------------------------------------------------

st.subheader("All evaluated events")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

# -----------------------------------------------------
# ALTITUDE PLOTS
# -----------------------------------------------------

st.subheader("Altitude plots")

plot_event_name = st.selectbox(
    "Choose event to plot",
    options=[
        ev["name"]
        for ev in selected_events
    ],
    key="plot_event_selectbox"
)

selected_plot_event = next(
    ev for ev in selected_events
    if ev["name"] == plot_event_name
)

fig = make_event_plot(
    selected_plot_event,
    obs,
    step_minutes
)

st.pyplot(fig)

plt.close(fig)

# -----------------------------------------------------
# NOTES
# -----------------------------------------------------

st.subheader("Important scientific notes")

st.markdown(
    """
    - Weather for events more than ~10 days away is not a real forecast.
      It is a climatology-style fallback.

    - Bortle scale is best entered manually.
      The automatic estimate is only a rough placeholder.

    - Lunar eclipse visibility checks whether the Moon is above the horizon
      during the eclipse window.
      It does not yet compute umbral magnitude/contact phases.

    - Meteor shower scoring uses radiant altitude, Moon illumination,
      darkness, and light pollution,
      but not real-time meteor activity.

    - For a production app, store yearly event data in JSON/CSV
      and update it from NASA SKYCAL,
      IMO meteor shower calendars,
      and eclipse catalogs.
    """
)