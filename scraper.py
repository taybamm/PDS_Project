"""
Web scraper component for the Phase 2 data pipeline.
Done by : Tayba, Student ID: 202411237

Collects typical climate data from climate-data.org and builds tables per air
quality station, ready to merge with the pollution data:
  - monthly table  -> merge on (station, month_num)
  - daily table    -> merge on (station, month_num, day)

Data licence: CC BY-NC 4.0 (non-commercial student use, cite the URL).
Ethics: robots.txt checked, identified User-Agent, delay between requests,
only the pages we need, scraper kept sequential.
"""
import os
import re
import time
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://en.climate-data.org"
USER_AGENT = "UniversityProjectBot/1.0 (student project)"
HEADERS = {"User-Agent": USER_AGENT}
DELAY_SECONDS = 1.5
MAX_RETRIES = 2


MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
COLUMNS = ["avg_temp_c", "min_temp_c", "max_temp_c", "rainfall_mm",
           "humidity_pct", "rainy_days", "sun_hours"]
DAILY_COLS = ["avg_temp_c", "max_temp_c", "min_temp_c", "rainfall_mm"]
NUM = re.compile(r"-?\d+(?:\.\d+)?")

CITY_URLS = {
    "Amman": f"{BASE}/asia/jordan/amman/amman-6326/",
    "Aqaba": f"{BASE}/asia/jordan/aqaba/aqaba-5591/",
}
# Station name (must match the Phase 1 'station' column) -> city used for climate
STATION_TO_CLIMATE_CITY = {
    "greater_amman municipality": "Amman",
    "Aqaba_city_station": "Aqaba",
    "al-zmeileh": "Amman",   # proxy: no climate page exists for this town
}
PROXY_STATIONS = {"al-zmeileh"}
SOURCE = "climate-data.org (CC BY-NC 4.0)"



def check_robots(paths):
    """Check robots.txt rules for our bot.
        Author: Tayba, ID: 202411237"""
    r = requests.get(f"{BASE}/robots.txt", headers=HEADERS, timeout=15)
    r.raise_for_status()
    rp = RobotFileParser()
    rp.parse(r.text.splitlines())
    return {p: rp.can_fetch("UniversityProjectBot", f"{BASE}{p}") for p in paths}


def fetch_page(url):
    """Download a page politely (delay, identified User-Agent, retries) and
    return a BeautifulSoup object.
     Author: Tayba, ID: 202411237"""
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=15)
            response.raise_for_status()
            time.sleep(DELAY_SECONDS)
            return BeautifulSoup(response.text, "html.parser")
        except requests.RequestException as error:
            last_error = error
            time.sleep(DELAY_SECONDS * (attempt + 1))
    raise RuntimeError(f"Could not fetch {url}: {last_error}")


def get_month_links(soup, city_url):
    """Find the month-page links on a city page (pagination links).
     Author: Tayba, ID: 202411237"""
    links = set()
    for a in soup.select('a[href*="/t/"]'):
        full = urljoin(city_url, a["href"])
        if full.startswith(city_url + "t/"):
            links.add(full)
    return sorted(links)


def parse_climate_table(soup, city):
    """Parse the monthly climate table (CSS selectors) into a DataFrame.
     Author: Tayba, ID: 202411237"""
    rows = []
    for table in soup.select("table"):
        for tr in table.select("tr"):
            cells = tr.select("th, td")
            if len(cells) != 8:
                continue
            month = cells[0].get_text(strip=True)
            if month not in MONTHS:
                continue
            # first string in each cell = the metric (e.g. "7.4" from "7.4 (45.4)")
            values = [next(c.stripped_strings, None) for c in cells[1:]]
            rows.append([city, month] + values)
        if rows:   # stop after the first table that has month rows
            break
    df = pd.DataFrame(rows, columns=["city", "month"] + COLUMNS)
    df[COLUMNS] = df[COLUMNS].apply(
        lambda s: pd.to_numeric(s.astype(str).str.rstrip("%"), errors="coerce"))
    df["month_num"] = df["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["source"] = SOURCE
    return df


def scrape_all_cities():
    """Monthly climate per station (each city is fetched once).
     Author: Tayba, ID: 202411237"""
    climate = {city: parse_climate_table(fetch_page(url), city)
               for city, url in CITY_URLS.items()}
    frames = []
    for station, city in STATION_TO_CLIMATE_CITY.items():
        df = climate[city].copy().rename(columns={"city": "climate_city"})
        df.insert(0, "Station", station)
        df["is_proxy"] = station in PROXY_STATIONS
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _first_number(text):
    """Return the first number found in a text, or None.
    Author: Tayba, ID: 202411237"""
    match = NUM.search(text)
    return float(match.group()) if match else None


def _column_map(header_cells):
    """Find which column holds which metric from the header text, so an extra
    column (e.g. sea temperature) does not shift the values.
    Author: Tayba, ID: 202411237"""
    texts = [c.get_text(" ", strip=True).lower() for c in header_cells]
    mapping = {}
    for i, text in enumerate(texts):
        if "max" in text:
            mapping.setdefault("max_temp_c", i)
        elif "min" in text:
            mapping.setdefault("min_temp_c", i)
        elif "precip" in text or "rain" in text:
            mapping.setdefault("rainfall_mm", i)
        elif "temperature" in text and "water" not in text and "sea" not in text:
            mapping.setdefault("avg_temp_c", i)
    return mapping


def parse_daily_table(soup, city):
    """Parse the daily table of a month page (day, avg/max/min temp, rainfall).
    Note: the daily rainfall column is inconsistent with the monthly total on
    the same site, so prefer the monthly rainfall for analysis.
    Author: Tayba, ID: 202411237"""
    rows = []
    for table in soup.select("table"):
        trs = table.select("tr")
        if not trs:
            continue
        cmap = _column_map(trs[0].select("th, td"))
        if set(cmap) != set(DAILY_COLS):                 # header not recognised
            cmap = dict(zip(DAILY_COLS, [1, 2, 3, 4]))   # default layout
        for tr in trs:
            cells = tr.select("th, td")
            if not cells:
                continue
            label = re.match(r"^(\d{1,2})\.\s*([A-Za-z]+)$",
                             cells[0].get_text(strip=True))
            if not label or label.group(2) not in MONTHS:
                continue
            try:
                values = [_first_number(cells[cmap[c]].get_text(" ", strip=True))
                          for c in DAILY_COLS]
            except IndexError:
                continue
            rows.append([city, MONTHS.index(label.group(2)) + 1,
                         int(label.group(1))] + values)
    return pd.DataFrame(rows, columns=["climate_city", "month_num", "day"] + DAILY_COLS)


def scrape_daily_city(city, city_url):
    """Follow the 12 month-page links of one city (pagination) and collect
    the daily rows. Fails loudly if a page gives no data.
    Author: Tayba, ID: 202411237"""
    month_links = get_month_links(fetch_page(city_url), city_url)
    if len(month_links) != 12:
        raise RuntimeError(f"{city}: expected 12 month links, found {len(month_links)}")
    frames = []
    for link in month_links:
        df = parse_daily_table(fetch_page(link), city)
        if df.empty:
            raise RuntimeError(f"{city}: no daily rows parsed from {link}")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["month_num", "day"]).reset_index(drop=True)


def scrape_daily_all():
    """Daily climate per station (Al-Zmeileh reuses Amman: no extra requests).
    Author: Tayba, ID: 202411237"""
    climate = {city: scrape_daily_city(city, url) for city, url in CITY_URLS.items()}
    frames = []
    for station, city in STATION_TO_CLIMATE_CITY.items():
        df = climate[city].copy()
        df.insert(0, "Station", station)
        df["is_proxy"] = station in PROXY_STATIONS
        df["source"] = SOURCE
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def run_tests(df):
    """Checks on the monthly table.
    Author: Tayba, ID: 202411237"""
    assert set(df["Station"]) == set(STATION_TO_CLIMATE_CITY), "missing stations"
    assert (df.groupby("Station").size() == 12).all(), "each station needs 12 months"
    assert df[COLUMNS].notna().all().all(), "missing values in numeric columns"
    assert df["humidity_pct"].between(0, 100).all(), "humidity out of range"
    assert (df["min_temp_c"] <= df["max_temp_c"]).all(), "min temp above max temp"
    assert sorted(df["month_num"].unique()) == list(range(1, 13)), "bad month numbers"
    print("Monthly tests passed.")


def run_daily_tests(df):
    """Checks on the daily table.
    Author: Tayba, ID: 202411237"""
    assert set(df["Station"]) == set(STATION_TO_CLIMATE_CITY), \
        f"missing stations: {set(STATION_TO_CLIMATE_CITY) - set(df['station'])}"
    counts = df.groupby("Station").size()
    assert counts.between(360, 366).all(), f"unexpected day counts: {counts.to_dict()}"
    assert df[DAILY_COLS].notna().all().all(), "missing values in daily columns"
    assert (df["min_temp_c"] <= df["max_temp_c"]).all(), "min temp above max temp"
    assert (df["rainfall_mm"] >= 0).all(), "negative rainfall"
    print("Daily tests passed.")


if __name__ == "__main__":
    print(check_robots(["/asia/jordan/amman/amman-6326/",
                        "/asia/jordan/aqaba/aqaba-5591/"]))
    os.makedirs("Data", exist_ok=True)

    monthly = scrape_all_cities()
    run_tests(monthly)
    monthly.to_csv("Data/scraped_climate.csv", index=False)
    print(monthly.shape)

    daily = scrape_daily_all()
    run_daily_tests(daily)
    daily.to_csv("Data/scraped_climate_daily.csv", index=False)
    print(daily.shape)
    print(daily.groupby("Station").size())