"""
Parallel processing component for the Phase 2 data pipeline.
name:suzanna abdellatif 
id:202310105

Two real tasks on the project data:

1. I/O-bound  -> download Open-Meteo weather JSON for all stations in many
                 small chunks (station x year) with ThreadPoolExecutor and
                 compare it with a sequential version.
2. CPU-bound  -> bootstrap confidence intervals of PM10 per station and year
                 with NumPy, compared sequentially vs ThreadPoolExecutor vs
                 ProcessPoolExecutor (shows the effect of the GIL).

Shared data is protected with queue.Queue (thread-safe) and threading.Lock.
No API key is needed (Open-Meteo is free); nothing secret is in this file.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from queue import Queue
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import requests

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Same stations / variables / names as weather_pipeline.py (so results match)
STATIONS = [
    ("Aqaba_city_station", 29.5320, 35.0060),
    ("greater_amman municipality", 31.9539, 35.9106),
    ("al-zmeileh", 31.9490, 35.8690),
]
DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "relative_humidity_2m_mean", "precipitation_sum",
    "wind_speed_10m_max", "wind_direction_10m_dominant",
]
RENAME = {
    "time": "date",
    "temperature_2m_max": "temp_max_c",
    "temperature_2m_min": "temp_min_c",
    "temperature_2m_mean": "temp_mean_c",
    "relative_humidity_2m_mean": "humidity_mean_pct",
    "precipitation_sum": "precip_mm",
    "wind_speed_10m_max": "wind_max_kmh",
    "wind_direction_10m_dominant": "wind_dir_deg",
}


class APIFetchError(Exception):
    """Raised when one chunk cannot be downloaded after all retries."""


@dataclass(frozen=True)
class FetchTask:
    """One small unit of work: one station, one date range."""
    station: str
    lat: float
    lon: float
    start: str
    end: str


@dataclass
class RunResult:
    """What a run returns: the data, the time and the failed tasks."""
    data: pd.DataFrame
    seconds: float
    failed: list[tuple[FetchTask, str]]


# --------------------------------------------------------------------------
# Part 1: I/O-bound work (API downloads)
# --------------------------------------------------------------------------
def make_tasks(stations: Iterable[tuple[str, float, float]],
               start: str, end: str) -> list[FetchTask]:
    """Split [start, end] into one chunk per calendar year for every station."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    tasks = []
    for name, lat, lon in stations:
        for year in range(s.year, e.year + 1):
            lo = max(s, pd.Timestamp(year=year, month=1, day=1))
            hi = min(e, pd.Timestamp(year=year, month=12, day=31))
            tasks.append(FetchTask(name, lat, lon,
                                   lo.strftime("%Y-%m-%d"),
                                   hi.strftime("%Y-%m-%d")))
    return tasks


def normalize_daily_block(payload: dict, station: str) -> pd.DataFrame:
    """Nested JSON ('daily' dict of lists) -> flat DataFrame."""
    if "daily" not in payload:
        raise ValueError(f"Payload for {station} has no 'daily' block")
    df = pd.DataFrame(payload["daily"])
    df = df[["time"] + [v for v in DAILY_VARS if v in df.columns]]
    df = df.rename(columns=RENAME)
    df["Station"] = station
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    num_cols = [c for c in df.columns if c not in ("date", "Station")]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    return df


def fetch_chunk(task: FetchTask, base_url: str = OPEN_METEO_ARCHIVE,
                timeout: float = 30, retries: int = 3,
                backoff: float = 1.0) -> pd.DataFrame:
    """Download one chunk with retries. Raises APIFetchError on failure."""
    params = {
        "latitude": task.lat, "longitude": task.lon,
        "start_date": task.start, "end_date": task.end,
        "daily": ",".join(DAILY_VARS), "timezone": "auto",
    }
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(base_url, params=params, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}")  # retry
            resp.raise_for_status()                                   # 4xx: stop
            return normalize_daily_block(resp.json(), task.station)
        except (requests.RequestException, ValueError) as err:
            last_error = err
            if isinstance(err, requests.HTTPError) and err.response is not None \
                    and err.response.status_code < 500 and err.response.status_code != 429:
                break                                  # bad request: no retry
            time.sleep(backoff * (attempt + 1))
    raise APIFetchError(f"{task.station} {task.start}..{task.end}: {last_error}")


def _combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concat chunks, drop duplicate days, sort. Order of arrival is irrelevant."""
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["Station", "date"])
    return out.sort_values(["Station", "date"]).reset_index(drop=True)


def run_sequential(tasks: list[FetchTask], **fetch_kw) -> RunResult:
    """Baseline: one request after another."""
    frames, failed = [], []
    t0 = time.perf_counter()
    for task in tasks:
        try:
            frames.append(fetch_chunk(task, **fetch_kw))
        except APIFetchError as err:
            failed.append((task, str(err)))
    return RunResult(_combine(frames), time.perf_counter() - t0, failed)


def run_threaded(tasks: list[FetchTask], max_workers: int = 5,
                 **fetch_kw) -> RunResult:
    """
    Parallel version with a thread pool.

    - results / errors travel through queue.Queue (thread-safe),
    - the progress counters are updated under a threading.Lock.
    """
    results: Queue[pd.DataFrame] = Queue()
    errors: Queue[tuple[FetchTask, str]] = Queue()
    stats = {"done": 0, "failed": 0}
    lock = threading.Lock()

    def worker(task: FetchTask) -> None:
        try:
            results.put(fetch_chunk(task, **fetch_kw))
            key = "done"
        except APIFetchError as err:
            errors.put((task, str(err)))
            key = "failed"
        with lock:                       # `+=` is not atomic -> protect it
            stats[key] += 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(worker, tasks))    # list() waits and re-raises bugs
    seconds = time.perf_counter() - t0

    frames = [results.get() for _ in range(results.qsize())]
    failed = [errors.get() for _ in range(errors.qsize())]
    assert stats["done"] + stats["failed"] == len(tasks), "lost a task"
    return RunResult(_combine(frames), seconds, failed)


def benchmark_fetch(tasks: list[FetchTask], workers: Iterable[int] = (2, 4, 8),
                    repeats: int = 1, **fetch_kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time sequential vs threaded runs. Returns (timing table, last data)."""
    rows, data = [], pd.DataFrame()
    for _ in range(repeats):
        r = run_sequential(tasks, **fetch_kw)
        rows.append(("sequential", 1, r.seconds, len(r.failed)))
        data = r.data
        for w in workers:
            r = run_threaded(tasks, max_workers=w, **fetch_kw)
            rows.append((f"threads={w}", w, r.seconds, len(r.failed)))
    t = pd.DataFrame(rows, columns=["method", "workers", "seconds", "failed"])
    t = t.groupby(["method", "workers"], as_index=False).agg(
        seconds=("seconds", "min"), failed=("failed", "sum"))
    t = t.sort_values("workers").reset_index(drop=True)
    base = t.loc[t["method"] == "sequential", "seconds"].iloc[0]
    t["speedup"] = (base / t["seconds"]).round(2)
    t["seconds"] = t["seconds"].round(2)
    return t, data


# --------------------------------------------------------------------------
# Part 2: CPU-bound work (bootstrap confidence intervals with NumPy)
# --------------------------------------------------------------------------
def bootstrap_mean_ci(job: tuple[tuple, np.ndarray, int, int]
                      ) -> tuple[tuple, float, float, float, int]:
    """
    95% bootstrap confidence interval of the mean for one group.
    Module-level (picklable) so ProcessPoolExecutor can use it.
    job = (key, values, n_boot, seed)
    """
    key, values, n_boot, seed = job
    rng = np.random.default_rng(seed)
    batch = 2_000                                   # keeps memory small
    means = np.concatenate([
        values[rng.integers(0, len(values), size=(min(batch, n_boot - done), len(values)))].mean(axis=1)
        for done in range(0, n_boot, batch)
    ])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return key, float(values.mean()), float(lo), float(hi), len(values)


def make_bootstrap_jobs(df: pd.DataFrame, column: str = "pm10",
                        n_boot: int = 100_000, min_days: int = 30) -> list:
    """One job per (Station, year) that has at least `min_days` valid days."""
    jobs = []
    for i, (key, g) in enumerate(df.dropna(subset=[column]).groupby(["Station", "year"])):
        vals = g[column].to_numpy(dtype=float)
        if len(vals) >= min_days:
            jobs.append((key, vals, n_boot, i))     # seed = i -> reproducible
    return jobs


def _timed(fn: Callable[[], list]) -> tuple[list, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def benchmark_cpu(jobs: list, workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sequential vs threads vs processes on the same CPU-bound jobs."""
    seq, t_seq = _timed(lambda: [bootstrap_mean_ci(j) for j in jobs])

    def with_pool(pool_cls):
        def run():
            with pool_cls(max_workers=workers) as pool:
                return list(pool.map(bootstrap_mean_ci, jobs))
        return run

    thr, t_thr = _timed(with_pool(ThreadPoolExecutor))
    proc, t_proc = _timed(with_pool(ProcessPoolExecutor))
    assert seq == thr == proc, "parallel results differ from sequential"

    table = pd.DataFrame({
        "method": ["sequential", f"threads={workers}", f"processes={workers}"],
        "seconds": [t_seq, t_thr, t_proc],
    })
    table["speedup"] = (t_seq / table["seconds"]).round(2)
    table["seconds"] = table["seconds"].round(2)
    result = pd.DataFrame(seq, columns=["key", "mean", "ci_low", "ci_high", "days"])
    result[["Station", "year"]] = pd.DataFrame(result["key"].tolist())
    result = result.drop(columns="key")[["Station", "year", "days", "mean", "ci_low", "ci_high"]]
    return table, result


if __name__ == "__main__":
    air = pd.read_csv("Data/cleaned_air_quality_final.csv", parse_dates=["date"])
    tasks = make_tasks(STATIONS, air["date"].min().strftime("%Y-%m-%d"),
                       air["date"].max().strftime("%Y-%m-%d"))
    print(len(tasks), "download tasks")
    table, _ = benchmark_fetch(tasks)
    print(table)
