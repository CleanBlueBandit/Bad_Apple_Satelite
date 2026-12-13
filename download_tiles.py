"""
Download true-colour satellite previews from several free STAC APIs at
once, until you stop it with Ctrl+C. Safe to stop and restart at any time:
everything already in the manifest is skipped.

    python download_tiles.py                          all sources
    python download_tiles.py copernicus earthsearch   only some
    python download_tiles.py --max-gb 25              a different size limit

Sources (no login needed for any of them):
  copernicus         Copernicus Data Space, Sentinel-2, 343 px thumbnails.
                     Limits: STAC ~5 requests/s, 4 concurrent downloads.
  earthsearch        Element 84 Earth Search on AWS, Sentinel-2, 343 px thumbnails.
                     Same scenes as Copernicus but ~7x faster. No published limit.
  planetary-s2       Microsoft Planetary Computer, Sentinel-2, 1024 px previews.
  planetary-landsat  Microsoft Planetary Computer, Landsat 8/9, 1024 px previews.
                     Planetary Computer publishes no limit; previews are rendered
                     on demand, so keep its download workers low.

Every source backs off when the server answers 429/502/503.

Stops by itself once satellite_tiles/ holds MAX_TOTAL_GB (30 GB; change with
--max-gb N). Images with too little contrast to give usable crops are not
kept (see MIN_CONTRAST); they are listed in satellite_tiles/pruned.jsonl so
they aren't downloaded again.

The same Sentinel-2 scene (tile + date) is downloaded only once, whichever
source finds it first. Each place is kept at most MAX_PER_TILE times per
resolution group, so the 343 px and 1024 px sources don't starve each other.
"""
import io
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import requests
from PIL import Image
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO

# Next to this script, whichever folder it is started from.
OUTPUT = Path(__file__).resolve().parent / "satellite_tiles"
MANIFEST = OUTPUT / "manifest.jsonl"
PRUNED = OUTPUT / "pruned.jsonl"      # low-contrast images that were not kept

# Stop once the tile folder holds this much (images only).
MAX_TOTAL_GB = 30

# An image is kept only if at least this fraction of its crop-sized areas has
# enough contrast for the matcher (grey std >= 25 at 32x24, the indexer's
# ContrastFloor). On 600 sample tiles, 5% skips ~40% of images (~37% of the
# bytes) while losing ~1% of the usable crops.
MIN_CONTRAST = 0.05
CONTRAST_FLOOR = 25

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 1, tzinfo=timezone.utc)
WINDOW = timedelta(minutes=30)

# Per-scene limits, in percent.
MAX_CLOUD = 20
MAX_NODATA = 5
MAX_WATER = 50
MAX_SNOW = 20

# The same place on different dates looks nearly identical; cap how many
# times one location is kept (per resolution group).
MAX_PER_TILE = 2

STATUS_EVERY = 10  # seconds between progress lines

SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": ".png",
    b"\xff\xd8\xff": ".jpg",
    b"\x00\x00\x00\x0cjP  \r\n\x87\n": ".jp2",  # some older Earth Search thumbnails
}


def image_extension(data: bytes):
    for magic, ext in SIGNATURES.items():
        if data.startswith(magic):
            return ext
    return None


def contrast_fraction(data: bytes) -> float:
    """Fraction of crop-sized windows (the smallest crop size the indexer cuts)
    whose 32x24 grey version has std >= CONTRAST_FLOOR, i.e. that the indexer
    would keep. Returns 1.0 if the image can't be decoded (keep it then)."""
    try:
        im = Image.open(io.BytesIO(data)).convert("L")
    except Exception:
        return 1.0
    w, h = im.size
    win = round((0.2 if min(w, h) >= 600 else 0.58) * min(w, h))
    f = 32 / win
    g = np.asarray(im.resize((max(32, round(w * f)), max(24, round(h * f))), Image.BOX), dtype=np.float64)
    H, W = g.shape
    ii = np.pad(g, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    i2 = np.pad(g * g, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    Y, X = np.meshgrid(np.arange(0, H - 24 + 1, 6), np.arange(0, W - 32 + 1, 8), indexing="ij")

    def box(a):
        return a[Y + 24, X + 32] - a[Y, X + 32] - a[Y + 24, X] + a[Y, X]

    n = 32 * 24
    mean = box(ii) / n
    std = np.sqrt(np.maximum(box(i2) / n - mean * mean, 0))
    return float((std >= CONTRAST_FLOOR).mean())


class Item:
    """The bits of a STAC item we use, from its plain dict. (pystac Item objects
    kept ~85 KB each in memory forever, which grew the downloader to 15 GB.)"""

    def __init__(self, d: dict):
        self.id = d["id"]
        self.properties = d.get("properties") or {}
        self.assets = {k: Asset(v.get("href", "")) for k, v in (d.get("assets") or {}).items()}
        self.bbox = d.get("bbox")
        dt = self.properties.get("datetime") or self.properties.get("start_datetime")
        self.datetime = datetime.fromisoformat(dt.replace("Z", "+00:00")) if dt else START


@dataclass
class Asset:
    href: str


# ---------------------------------------------------------------- sources

@dataclass
class Scene:
    tile: str       # place: MGRS-56LRP or WRS-091091
    scene: str      # place + date, used to skip the same scene from another source
    cloud: float
    nodata: float   # -1 when the source doesn't report it
    water: float
    snow: float


def s2_cdse(item) -> Scene:
    p = item.properties
    st = p.get("statistics") or {}
    tile = p.get("grid:code", "")
    return Scene(tile, f"{tile}_{item.datetime:%Y%m%d}", p.get("eo:cloud_cover", 100),
                 st.get("nodata", 100), st.get("water", 100), p.get("eo:snow_cover", 100))


def s2_standard(item) -> Scene:
    """Earth Search and Planetary Computer use the s2:* property names."""
    p = item.properties
    tile = p.get("grid:code") or f"MGRS-{p.get('s2:mgrs_tile', '')}"
    return Scene(tile, f"{tile}_{item.datetime:%Y%m%d}", p.get("eo:cloud_cover", 100),
                 p.get("s2:nodata_pixel_percentage", 100), p.get("s2:water_percentage", 100),
                 p.get("s2:snow_ice_percentage", 100))


def landsat(item) -> Scene:
    p = item.properties
    tile = f"WRS-{p.get('landsat:wrs_path', '')}{p.get('landsat:wrs_row', '')}"
    # Landsat reports no water/nodata/snow; the indexer drops empty corners per crop.
    return Scene(tile, f"{tile}_{item.datetime:%Y%m%d}", p.get("eo:cloud_cover", 100), -1, 0, 0)


@dataclass
class Source:
    name: str
    url: str
    collection: str
    asset: str
    parse: Callable
    group: str                  # resolution group for MAX_PER_TILE
    workers: int                # parallel downloads
    search_interval: float      # minimum seconds between STAC requests
    accept: Callable = lambda item: True


SOURCES = {
    s.name: s for s in [
        Source("copernicus", "https://stac.dataspace.copernicus.eu/v1/", "sentinel-2-l2a",
               "thumbnail", s2_cdse, "s2-343", workers=4, search_interval=0.5),
        Source("earthsearch", "https://earth-search.aws.element84.com/v1", "sentinel-2-l2a",
               "thumbnail", s2_standard, "s2-343", workers=12, search_interval=0.25),
        Source("planetary-s2", "https://planetarycomputer.microsoft.com/api/stac/v1", "sentinel-2-l2a",
               "rendered_preview", s2_standard, "s2-1024", workers=4, search_interval=1.0),
        Source("planetary-landsat", "https://planetarycomputer.microsoft.com/api/stac/v1", "landsat-c2-l2",
               "rendered_preview", landsat, "landsat-1024", workers=3, search_interval=1.0,
               # Landsat 7's previews have missing stripes; older ones are out of range anyway.
               accept=lambda it: it.properties.get("platform") in ("landsat-8", "landsat-9")),
    ]
}


def good(sc: Scene) -> bool:
    return (sc.cloud <= MAX_CLOUD and sc.nodata <= MAX_NODATA
            and sc.water <= MAX_WATER and sc.snow <= MAX_SNOW)


# ---------------------------------------------------------------- shared state

class State:
    """Everything shared between the source threads, behind one lock."""

    def __init__(self, max_bytes: int, stop: threading.Event):
        self.lock = threading.Lock()
        self.ids, self.scenes, self.per_tile = set(), set(), {}
        self.total = 0
        self.pruned = 0
        self.stats = {}  # source -> [saved, failed, bytes, pruned]
        self.max_bytes, self.stop = max_bytes, stop
        # Size on disk of the images already there (manifest and lists excluded).
        self.bytes = sum(p.stat().st_size for p in OUTPUT.iterdir()
                         if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jp2"))
        for listing in (MANIFEST, PRUNED):
            if not listing.exists():
                continue
            with open(listing, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if listing == PRUNED:
                        # Not downloaded again; still counts towards the place's cap,
                        # so a dull place isn't retried date after date.
                        self.ids.add(rec["id"])
                        self.scenes.add(rec.get("scene", ""))
                        key = (rec.get("group"), rec.get("tile"))
                        self.per_tile[key] = self.per_tile.get(key, 0) + 1
                        self.pruned += 1
                        continue
                    self.ids.add(rec["id"])
                    group = rec.get("group", "s2-343")  # older lines are all Copernicus
                    tile = rec.get("tile")
                    if rec.get("scene"):
                        self.scenes.add(rec["scene"])
                    elif tile and rec.get("datetime"):
                        self.scenes.add(f"{tile}_{rec['datetime'][:10].replace('-', '')}")
                    key = (group, tile)
                    self.per_tile[key] = self.per_tile.get(key, 0) + 1
                    self.total += 1

    def claim(self, src: Source, item, sc: Scene) -> bool:
        """Reserve a scene for download if nobody has it yet."""
        key = (src.group, sc.tile)
        with self.lock:
            if (item.id in self.ids or sc.scene in self.scenes
                    or self.per_tile.get(key, 0) >= MAX_PER_TILE):
                return False
            self.ids.add(item.id)
            self.scenes.add(sc.scene)
            self.per_tile[key] = self.per_tile.get(key, 0) + 1
            return True

    def release(self, src: Source, item, sc: Scene):
        """Undo a claim after a failed download, so another source may try."""
        with self.lock:
            self.ids.discard(item.id)
            self.scenes.discard(sc.scene)
            self.per_tile[(src.group, sc.tile)] -= 1

    def saved(self, src: Source, rec: dict, size: int):
        with self.lock:
            with open(MANIFEST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            s = self.stats.setdefault(src.name, [0, 0, 0, 0])
            s[0] += 1
            s[2] += size
            self.total += 1
            self.bytes += size
            if self.bytes >= self.max_bytes and not self.stop.is_set():
                print(f"\nReached the {self.max_bytes / 1e9:g} GB limit "
                      f"({self.bytes / 1e9:.2f} GB in {OUTPUT.name}); stopping.")
                self.stop.set()

    def pruned_one(self, src: Source, rec: dict):
        with self.lock:
            with open(PRUNED, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.stats.setdefault(src.name, [0, 0, 0, 0])[3] += 1
            self.pruned += 1

    def failed(self, src: Source):
        with self.lock:
            self.stats.setdefault(src.name, [0, 0, 0, 0])[1] += 1


class ThrottledIO(StacApiIO):
    """Spaces out every STAC request (including pagination) and retries 429s."""

    def __init__(self, interval, stop, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.interval, self.stop, self._last = interval, stop, 0.0

    def request(self, *args, **kwargs):
        for attempt in range(8):
            wait_for = self._last + self.interval - time.monotonic()
            if wait_for > 0:
                time.sleep(wait_for)
            self._last = time.monotonic()
            try:
                return super().request(*args, **kwargs)
            except Exception as e:
                if any(code in str(e) for code in ("429", "502", "503")) and not self.stop.is_set():
                    delay = min(300, 10 * 2 ** attempt)
                    print(f"  search throttled, waiting {delay}s")
                    self.stop.wait(delay)
                    continue
                raise
        raise RuntimeError("STAC search kept failing")


# ---------------------------------------------------------------- per-source loop

def fetch(session, href, stop):
    for attempt in range(6):
        try:
            r = session.get(href, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as e:
            # Servers sometimes drop a connection; retry a few times.
            if attempt == 5 or stop.wait(2 * (attempt + 1)):
                raise
            continue
        if r.status_code in (429, 502, 503):
            retry = r.headers.get("Retry-After")
            delay = int(retry) if retry and retry.isdigit() else min(300, 5 * 2 ** attempt)
            print(f"  download throttled ({r.status_code}), waiting {delay}s")
            if stop.wait(delay):
                break
            continue
        r.raise_for_status()
        return r.content
    raise requests.HTTPError("still throttled after retries")


def download(src, state, session, item, sc, stop):
    href = item.assets[src.asset].href
    try:
        data = fetch(session, href, stop)
    except requests.RequestException as e:
        state.release(src, item, sc)
        state.failed(src)
        print(f"  [{src.name}] failed {item.id}: {e}")
        return
    ext = image_extension(data)
    if ext is None:
        state.release(src, item, sc)
        state.failed(src)
        print(f"  [{src.name}] not an image: {item.id} {data[:40]!r}")
        return
    if stop.is_set():   # size limit reached while this one was downloading
        state.release(src, item, sc)
        return
    frac = contrast_fraction(data)
    if frac < MIN_CONTRAST:
        state.pruned_one(src, {"id": item.id, "source": src.name, "group": src.group,
                               "tile": sc.tile, "scene": sc.scene, "contrast": round(frac, 4)})
        return
    path = OUTPUT / f"{item.id}{ext}"
    path.write_bytes(data)
    state.saved(src, {
        "id": item.id,
        "source": src.name,
        "group": src.group,
        "tile": sc.tile,
        "scene": sc.scene,
        "datetime": item.datetime.isoformat(),
        "bbox": item.bbox,
        "cloud_cover": sc.cloud,
        "water": sc.water,
        "snow": sc.snow,
        "preview": href,
        "file": str(path.relative_to(OUTPUT.parent)),
    }, len(data))


def run_source(src: Source, state: State, stop: threading.Event):
    session = requests.Session()
    session.headers["User-Agent"] = "BadApple-Satellite-Experiment/1.0"
    pool = ThreadPoolExecutor(max_workers=src.workers, thread_name_prefix=src.name)
    pending = set()
    span = int((END - START - WINDOW).total_seconds() // 60)
    try:
        catalog = Client.open(src.url, stac_io=ThrottledIO(src.search_interval, stop, max_retries=2))
        while not stop.is_set():
            # Random 30-minute slice of the archive = one stretch of orbit
            # somewhere on Earth; over many slices this covers the globe.
            t0 = START + timedelta(minutes=random.randrange(span))
            t1 = t0 + WINDOW
            try:
                items = [Item(d) for d in catalog.search(
                    collections=[src.collection],
                    datetime=f"{t0:%Y-%m-%dT%H:%M:%SZ}/{t1:%Y-%m-%dT%H:%M:%SZ}",
                    query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
                    limit=100,
                ).items_as_dicts()]
            except Exception as e:
                print(f"  [{src.name}] search error: {e}; waiting 30s")
                stop.wait(30)
                continue

            for item in items:
                if stop.is_set():
                    break
                if src.asset not in item.assets or not src.accept(item):
                    continue
                sc = src.parse(item)
                if not good(sc) or not state.claim(src, item, sc):
                    continue
                # Keep the queue short so Ctrl+C stops quickly.
                while len(pending) >= src.workers * 2:
                    _, pending = wait(pending, return_when=FIRST_COMPLETED)
                pending.add(pool.submit(download, src, state, session, item, sc, stop))
    except Exception as e:
        print(f"  [{src.name}] stopped: {e}")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def main():
    args = sys.argv[1:]
    max_gb = MAX_TOTAL_GB
    if "--max-gb" in args:
        i = args.index("--max-gb")
        try:
            max_gb = float(args[i + 1])
        except (IndexError, ValueError):
            sys.exit("--max-gb needs a number, e.g. --max-gb 25")
        del args[i:i + 2]
    names = args or list(SOURCES)
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        sys.exit(f"Unknown source(s) {unknown}. Choose from: {', '.join(SOURCES)}")

    OUTPUT.mkdir(exist_ok=True)
    stop = threading.Event()
    state = State(int(max_gb * 1e9), stop)
    already = state.total
    if state.bytes >= state.max_bytes:
        sys.exit(f"{OUTPUT.name} already holds {state.bytes / 1e9:.2f} GB, at or over the "
                 f"{max_gb:g} GB limit. Nothing to do (raise it with --max-gb).")
    print(f"Already have {already} tiles ({state.bytes / 1e9:.2f} GB of {max_gb:g} GB). "
          f"Sources: {', '.join(names)}. Press Ctrl+C to stop.\n")

    threads = [threading.Thread(target=run_source, args=(SOURCES[n], state, stop), daemon=True)
               for n in names]
    for t in threads:
        t.start()

    started = time.monotonic()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(STATUS_EVERY)
            mins = (time.monotonic() - started) / 60
            with state.lock:
                parts = [f"{n} {state.stats.get(n, [0])[0]}" for n in names]
                run = state.total - already
                fails = sum(s[1] for s in state.stats.values())
                pruned = sum(s[3] for s in state.stats.values())
                gb = state.bytes / 1e9
            print(f"[{mins:6.1f} min] TOTAL {state.total} files, {gb:.2f}/{max_gb:g} GB | this run {run} "
                  f"({run / max(mins, 1e-9):.0f}/min), {pruned} low-contrast skipped | "
                  f"{', '.join(parts)} | failed {fails}")
    except KeyboardInterrupt:
        print("\nStopping: finishing downloads in progress...")
        stop.set()
        for t in threads:
            t.join(timeout=150)
    print(f"Saved {state.total - already} this run. Total downloaded: {state.total} files, "
          f"{state.bytes / 1e9:.2f} GB. Low-contrast images skipped so far: {state.pruned}.")


if __name__ == "__main__":
    main()
