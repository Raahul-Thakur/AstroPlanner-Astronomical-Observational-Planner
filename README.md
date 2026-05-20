# AstroPlanner - Astronomical Observational Planner

A Streamlit-based web application for planning astronomical observations. It evaluates celestial events (meteor showers, planetary oppositions, conjunctions, lunar eclipses) based on your location, weather conditions, light pollution, and moon phase to help you find the best observation windows.

## Features

- **Event Database**: Curated list of astronomical events for 2026 including:
  - Meteor showers with radiant coordinates and ZHR (Zenithal Hourly Rate)
  - Planetary oppositions
  - Planetary conjunctions
  - Lunar eclipses

- **Location-Based Calculations**:
  - Geocoding support for any city worldwide
  - Automatic timezone detection
  - Elevation data from Open-Elevation API
  - Light pollution estimation (Bortle scale)

- **Weather Integration**:
  - Near-term forecasts using Open-Meteo API (up to 10 days)
  - Climatology fallback for future events
  - Cloud cover and visibility considerations

- **Astronomical Calculations**:
  - Accurate positions using Skyfield (JPL DE421 ephemeris)
  - Altitude/azimuth coordinates
  - Airmass calculations (Kasten-Young approximation)
  - Moon illumination and phase
  - Radiant altitude for meteor showers

- **Observation Quality Scoring**:
  - Multi-factor scoring system considering:
    - Target altitude
    - Airmass
    - Moon interference
    - Weather conditions
    - Light pollution
  - Quality labels: Excellent, Good, Fair, Poor, Not recommended

- **Export Options**:
  - Download results as CSV
  - Export visible events to ICS calendar format

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Add a WeatherAPI key for current weather data:
   - Edit `app.py` and set `WEATHER_API_KEY` to your API key
   - Without this, the app uses Open-Meteo for forecasts

## Usage

Run the application:

```bash
streamlit run app.py
```

The application will open in your web browser at `http://localhost:8501`

### How to Use

1. **Enter Location**: Type your city name (e.g., "London", "New York", "Tokyo")
2. **Select Bortle Scale**: Choose your light pollution level (optional - auto-estimated based on city)
3. **Choose Events**: Select which events to evaluate from the 2026 event database
4. **View Results**: See observation windows with:
   - Local start/end times
   - Quality scores and explanations
   - Altitude plots
   - Moon conditions
5. **Export**: Download results as CSV or add to your calendar

## Dependencies

- `streamlit` - Web application framework
- `skyfield` - Astronomical calculations and ephemeris
- `astropy` - Astronomical coordinate systems
- `geopy` - Geocoding services
- `pandas` - Data manipulation
- `numpy` - Numerical computations
- `matplotlib` - Plotting
- `requests` - HTTP requests for APIs
- `timezonefinder` - Timezone detection
- `ics` - Calendar file generation

## Event Database

The application includes a curated database of events for 2026. Events can be expanded by modifying the `EVENTS_2026` list in `app.py`. Each event includes:

- **Meteor Showers**: Name, date range, peak time, radiant coordinates (RA/Dec), ZHR
- **Oppositions**: Planet name, opposition date
- **Conjunctions**: Two bodies, date range
- **Lunar Eclipses**: Date range, visibility notes

Data sources for expanding the database:
- NASA SKYCAL
- TimeAndDate
- IMO (International Meteor Organization)
- JPL Horizons

## Scoring System

The observation quality score (0-100) is calculated using weighted factors:

- **Altitude** (25%): Higher is better (target: >80°)
- **Airmass** (20%): Lower is better (target: <1.5)
- **Moon** (15%): Lower illumination and altitude is better
- **Weather** (20%): Clear skies and good visibility
- **Light Pollution** (20%): Darker skies (lower Bortle) is better

## Configuration

### Weather API

For current weather data, add your WeatherAPI key to `app.py`:

```python
WEATHER_API_KEY = "your_api_key_here"
```

Without this, the app uses Open-Meteo for forecasts and climatology averages for future events.

### Light Pollution

The app estimates Bortle scale based on city size. For accurate results:
- Use manual Bortle selection in the UI
- Or integrate SQM measurements
- Or add VIIRS/DMSP light pollution raster data

## Data Directory

The `data/` directory is created automatically for:
- Cached geocoding results
- Downloaded ephemeris files
- Any exported data

## Technical Details

- **Ephemeris**: Uses JPL DE421 (high-precision planetary positions)
- **Time Scale**: UTC with automatic local timezone conversion
- **Coordinate Systems**: ICRS for calculations, AltAz for observations
- **Airmass**: Kasten-Young approximation for stability near horizon

## License

This project is provided as-is for educational and personal use.

## Contributing

To add more events:
1. Edit the `EVENTS_2026` list in `app.py`
2. Follow the existing event structure
3. Include accurate UTC times and coordinates
4. Add notes about visibility conditions

## Acknowledgments

- JPL for DE421 ephemeris data
- Skyfield and Astropy libraries for astronomical calculations
- Open-Meteo for weather forecasts
- Open-Elevation for elevation data
- Nominatim (OpenStreetMap) for geocoding
