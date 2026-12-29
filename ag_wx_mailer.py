import json
import os
import re
import random
import shutil
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
import yaml
import smtplib
import argparse
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

import cfgrib
import requests
import gcsfs
import numpy as np
import xarray as xr
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, Normalize, TwoSlopeNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from herbie import Herbie

# ---------------------------------------------------------------------------
# Quick Seasonal Toggles
# ---------------------------------------------------------------------------
ENABLE_US_REGION = False
ENABLE_ABSOLUTE_MAPS = True
ENABLE_ANOMALY_MAPS = True

WB2_ERA5_CLIMO_URI = (
    "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr"
)

# ---------------------------------------------------------------------------
# Thread Lock, Sticky Mirror State, Scratch Caches & Soybean Weights
# ---------------------------------------------------------------------------
_CFGRIB_LOCK = threading.Lock()
_PREFERRED_IFS_MIRROR: list[str] = ["aws", "google"]

HERBIE_SCRATCH = os.path.join(tempfile.gettempdir(), "agwx_herbie_cache")
os.makedirs(HERBIE_SCRATCH, exist_ok=True)

CLIMO_CACHE_DIR = Path.home() / ".cache" / "agwx_climo"
CLIMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_META = {
    "gfs": {"label": "GFS Det (0.25°)", "short": "GFS", "is_ens": False},
    "gefs": {"label": "GEFS 31-Member Mean", "short": "GEFS", "is_ens": True},
    "ecmwf": {"label": "ECMWF AIFS Single (0.25°)", "short": "AIFS", "is_ens": False},
    "ecmwf_ens": {"label": "ECMWF AIFS ENS 51-Member Mean (0.25°)", "short": "AIFS-ENS", "is_ens": True},
    "aifs": {"label": "ECMWF AIFS Single (0.25°)", "short": "AIFS", "is_ens": False},
    "aifs_ens": {"label": "ECMWF AIFS ENS 51-Member Mean (0.25°)", "short": "AIFS-ENS", "is_ens": True},
}

ECMWF_MIRROR_ROOTS = {
    "aws": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "google": "https://storage.googleapis.com/ecmwf-open-data",
}

REGIONS = {
    "US_Corn_Soy": {
        "title": "U.S. Soybean Belt",
        "extent": [-104.0, -80.0, 33.0, 49.0],
        "temp_abs_range_f": (35.0, 95.0),
        "temp_abs_range_c": (2.0, 35.0),
        "rollup_label": "U.S. 5-State Core",
        "country_rollups": [],
        "jurisdictions": [
            {"code": "IL", "name": "Illinois", "iso_a2": "US", "soy": 0.286},
            {"code": "IA", "name": "Iowa", "iso_a2": "US", "soy": 0.255},
            {"code": "MN", "name": "Minnesota", "iso_a2": "US", "soy": 0.163},
            {"code": "IN", "name": "Indiana", "iso_a2": "US", "soy": 0.153},
            {"code": "NE", "name": "Nebraska", "iso_a2": "US", "soy": 0.143},
        ],
    },
    "SA_Corn_Soy": {
        "title": "South America Soybean Belt (Brazil & Argentina — Major Producing States)",
        "extent": [-68.0, -41.0, -39.5, -8.0],
        "temp_abs_range_f": (50.0, 100.0),
        "temp_abs_range_c": (10.0, 38.0),
        "rollup_label": "SA 12-State/Prov Combined",
        "country_rollups": [
            ("BR", "Brazil 7-State Core"),
            ("AR", "Argentina 5-Province Core"),
        ],
        "jurisdictions": [
            {"code": "MT (BR)", "name": "Mato Grosso", "iso_a2": "BR", "soy": 0.256},
            {"code": "PR (BR)", "name": "Parana", "iso_a2": "BR", "soy": 0.128},
            {"code": "RS (BR)", "name": "Rio Grande do Sul", "iso_a2": "BR", "soy": 0.119},
            {"code": "GO (BR)", "name": "Goias", "iso_a2": "BR", "soy": 0.101},
            {"code": "MS (BR)", "name": "Mato Grosso do Sul", "iso_a2": "BR", "soy": 0.082},
            {"code": "MG (BR)", "name": "Minas Gerais", "iso_a2": "BR", "soy": 0.046},
            {"code": "BA (BR)", "name": "Bahia", "iso_a2": "BR", "soy": 0.046},
            {"code": "BA (AR)", "name": "Buenos Aires", "iso_a2": "AR", "soy": 0.073},
            {"code": "CBA (AR)", "name": "Cordoba", "iso_a2": "AR", "soy": 0.066},
            {"code": "SF (AR)", "name": "Santa Fe", "iso_a2": "AR", "soy": 0.056},
            {"code": "SDE (AR)", "name": "Santiago del Estero", "iso_a2": "AR", "soy": 0.016},
            {"code": "ER (AR)", "name": "Entre Rios", "iso_a2": "AR", "soy": 0.011},
        ],
    },
}

CMAP_PRECIP_DIV = LinearSegmentedColormap.from_list(
    "precip_div",
    ["#7f0000", "#d73027", "#fdae61", "#ffffff", "#a6d96a", "#1a9850", "#00441b"],
    N=256,
)
CMAP_TEMP_DIV = LinearSegmentedColormap.from_list(
    "temp_div",
    ["#053061", "#2166ac", "#67a9cf", "#ffffff", "#ef8a62", "#b2182b", "#67001f"],
    N=256,
)
# Smooth non-linear 5-day QPF anchor knots: stretches 0.05"-1.00" across rich greens -> cyan-blue
QPF_KNOTS_IN = [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00]
QPF_TICKS_IN = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
QPF_KNOTS_MM = [0.0, 1.0, 2.5, 6.0, 12.5, 19.0, 25.0, 38.0, 50.0, 65.0, 80.0, 100.0, 125.0, 150.0]
QPF_TICKS_MM = [0, 2.5, 6, 12.5, 25, 38, 50, 80, 100, 125, 150]
QPF_NORM_POS = np.linspace(0.0, 1.0, len(QPF_KNOTS_IN))
QPF_COLORS = [
    "#ffffff",  # 0.00": Dry white
    "#eef8d8",  # 0.05": Trace / soft tint
    "#cdebb0",  # 0.10": Light lime
    "#8fd175",  # 0.25": Distinct light-medium green
    "#3ca852",  # 0.50": Rich green
    "#0b773c",  # 0.75": Deep emerald green
    "#1a8ec1",  # 1.00": Strong cyan-blue
    "#205da8",  # 1.50": Cobalt blue
    "#112f85",  # 2.00": Deep navy
    "#6a51a3",  # 2.50": Royal purple
    "#a11b9e",  # 3.00": Vivid magenta
    "#cb181d",  # 4.00": Crimson red
    "#e6550d",  # 5.00": Deep orange-red
    "#fd8d3c",  # 6.00": Bright amber-orange
]

CMAP_PRECIP_ABS = LinearSegmentedColormap.from_list(
    "precip_abs_smooth_qpf",
    list(zip(QPF_NORM_POS, QPF_COLORS)),
    N=512,
)
CMAP_PRECIP_ABS.set_over("#feb24c")


def _make_smooth_qpf_norm(knots: list[float]) -> FuncNorm:
    k_arr = np.asarray(knots, dtype=float)
    u_arr = np.linspace(0.0, 1.0, len(k_arr))

    def _forward(x):
        return np.interp(x, k_arr, u_arr)

    def _inverse(u):
        return np.interp(u, u_arr, k_arr)

    return FuncNorm((_forward, _inverse), vmin=float(k_arr[0]), vmax=float(k_arr[-1]))
CMAP_TEMP_ABS = LinearSegmentedColormap.from_list(
    "temp_abs",
    ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c", "#7f0000"],
    N=256,
)

_ADMIN1_GEOMS: dict[tuple[str, str], object] = {}
_GRID_MASK_CACHE: dict[tuple, np.ndarray] = {}
_REMOTE_CLIMO_DS: xr.Dataset | None = None
_REGION_CLIMO_MEM: dict[str, xr.Dataset] = {}


def get_active_region_keys(cfg: dict) -> list[str]:
    us_on = cfg.get("settings", {}).get("enable_us_region", ENABLE_US_REGION)
    keys = []
    if us_on:
        keys.append("US_Corn_Soy")
    keys.append("SA_Corn_Soy")
    return keys


def normalize_grid(ds: xr.Dataset) -> xr.Dataset:
    if isinstance(ds, list):
        ds = ds[0]
    if float(ds.longitude.max()) > 180.0:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180.0) % 360.0) - 180.0))
    return ds.sortby(["latitude", "longitude"])


# ---------------------------------------------------------------------------
# Natural Earth Admin-1 Polygon Loader & Cosine-Weighted Spatial Averaging
# ---------------------------------------------------------------------------
def _strip_accents(text: str) -> str:
    if not text:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    ).strip().lower()


def load_admin1_geometries() -> dict[tuple[str, str], object]:
    if _ADMIN1_GEOMS:
        return _ADMIN1_GEOMS

    shp_path = shpreader.natural_earth(
        resolution="10m", category="cultural", name="admin_1_states_provinces"
    )
    reader = shpreader.Reader(shp_path)
    for rec in reader.records():
        iso = (rec.attributes.get("iso_a2") or "").strip().upper()
        if iso not in ("US", "BR", "AR"):
            continue
        iso_sub = (rec.attributes.get("iso_3166_2") or "").strip().upper()
        if iso_sub == "AR-C":
            continue
        geom = rec.geometry
        for field in ("name", "name_en", "gn_name"):
            raw = rec.attributes.get(field)
            if raw:
                key = (iso, _strip_accents(str(raw)))
                if key not in _ADMIN1_GEOMS or geom.area > _ADMIN1_GEOMS[key].area:
                    _ADMIN1_GEOMS[key] = geom
    return _ADMIN1_GEOMS


def get_jurisdiction_weights_2d(da: xr.DataArray, iso_a2: str, name: str) -> np.ndarray:
    lats = da.latitude.values
    lons = da.longitude.values
    grid_sig = (
        iso_a2,
        _strip_accents(name),
        len(lats),
        len(lons),
        round(float(lats[0]), 3),
        round(float(lons[0]), 3),
    )
    if grid_sig in _GRID_MASK_CACHE:
        return _GRID_MASK_CACHE[grid_sig]

    geoms = load_admin1_geometries()
    geom = geoms.get((iso_a2, _strip_accents(name)))
    if geom is None:
        raise KeyError(f"Admin-1 polygon not found in Natural Earth 10m for {name} ({iso_a2})")

    lon2d, lat2d = np.meshgrid(lons, lats)
    shapely.prepare(geom)
    inside = shapely.contains_xy(geom, lon2d, lat2d)

    if not np.any(inside):
        c = geom.centroid
        i_lat = int(np.argmin(np.abs(lats - c.y)))
        i_lon = int(np.argmin(np.abs(lons - c.x)))
        inside[i_lat, i_lon] = True

    cos_weights = np.where(inside, np.cos(np.deg2rad(lat2d)), 0.0)
    norm_weights = cos_weights / np.sum(cos_weights)
    _GRID_MASK_CACHE[grid_sig] = norm_weights
    return norm_weights


# ---------------------------------------------------------------------------
# ERA5 30-Year (1990-2019) Per-DOY Climatology Loader & Pre-Warmer
# ---------------------------------------------------------------------------
def _open_remote_wb2_climo() -> xr.Dataset:
    global _REMOTE_CLIMO_DS
    if _REMOTE_CLIMO_DS is None:
        fs = gcsfs.GCSFileSystem(token="anon")
        store = fs.get_mapper(WB2_ERA5_CLIMO_URI)
        _REMOTE_CLIMO_DS = xr.open_zarr(store, consolidated=True)
    return _REMOTE_CLIMO_DS


def _warm_window_climo_cache(
    active_regions: list[str], run_dt: datetime, start_hr: int, end_hr: int
) -> None:
    steps = list(range(start_hr + 6, end_hr + 1, 6))
    valid_dts = [run_dt + timedelta(hours=fxx) for fxx in steps]

    for reg_key in active_regions:
        annual_nc = CLIMO_CACHE_DIR / f"era5_1990_2019_climo_v1_{reg_key}.nc"
        if annual_nc.exists():
            if reg_key not in _REGION_CLIMO_MEM:
                _REGION_CLIMO_MEM[reg_key] = xr.open_dataset(annual_nc).load()
            continue

        needed_doys = sorted({min(v.timetuple().tm_yday, 366) for v in valid_dts})
        missing_doys = [
            doy
            for doy in needed_doys
            if not (CLIMO_CACHE_DIR / f"era5_climo_{reg_key}_doy{doy:03d}.nc").exists()
        ]
        if not missing_doys:
            continue

        lon_w, lon_e, lat_s, lat_n = REGIONS[reg_key]["extent"]
        lon_w_360 = (lon_w - 1.0) % 360.0
        lon_e_360 = (lon_e + 1.0) % 360.0
        lat_pad_s, lat_pad_n = lat_s - 1.0, lat_n + 1.0

        print(
            f"  [Climo] Streaming {len(missing_doys)} ERA5 DOY slices for {reg_key}...",
            flush=True,
        )
        ds_rem = _open_remote_wb2_climo()[["2m_temperature", "total_precipitation_6hr"]]
        max_doy = int(ds_rem.dayofyear.max())
        clipped_doys = sorted({min(d, max_doy) for d in missing_doys})
        lat_vals = ds_rem.latitude.values
        lat_slice = (
            slice(lat_pad_n, lat_pad_s)
            if lat_vals[0] > lat_vals[-1]
            else slice(lat_pad_s, lat_pad_n)
        )
        sub = ds_rem.sel(
            dayofyear=clipped_doys,
            latitude=lat_slice,
            longitude=slice(lon_w_360, lon_e_360),
        ).load()
        sub = normalize_grid(sub)
        for doy in clipped_doys:
            s_doy = sub.sel(dayofyear=doy, drop=True)
            ds_one = xr.Dataset(
                {
                    "tp_6hr_mm": (
                        s_doy["total_precipitation_6hr"].clip(min=0.0) * 1000.0
                    ).astype("float32"),
                    "t2m_k": s_doy["2m_temperature"].astype("float32"),
                }
            )
            doy_nc = CLIMO_CACHE_DIR / f"era5_climo_{reg_key}_doy{doy:03d}.nc"
            tmp_nc = doy_nc.with_suffix(".tmp.nc")
            ds_one.to_netcdf(tmp_nc)
            tmp_nc.replace(doy_nc)


def compute_window_climatology_for_region(
    reg_key: str,
    run_dt: datetime,
    start_hr: int,
    end_hr: int,
    target_grid_sub: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    _warm_window_climo_cache([reg_key], run_dt, start_hr, end_hr)
    steps = list(range(start_hr + 6, end_hr + 1, 6))
    valid_dts = [run_dt + timedelta(hours=fxx) for fxx in steps]

    annual_nc = CLIMO_CACHE_DIR / f"era5_1990_2019_climo_v1_{reg_key}.nc"
    p_slices, t_slices = [], []

    if annual_nc.exists():
        climo = _REGION_CLIMO_MEM[reg_key]
        max_doy = int(climo.dayofyear.max())
        avail_hours = [int(h) for h in climo.hour.values]
        for v_dt in valid_dts:
            doy = min(v_dt.timetuple().tm_yday, max_doy)
            hr = min(avail_hours, key=lambda h: abs(h - v_dt.hour))
            p_slices.append(climo["tp_6hr_mm"].sel(dayofyear=doy, hour=hr, drop=True))
            t_slices.append(climo["t2m_k"].sel(dayofyear=doy, hour=hr, drop=True))
    else:
        needed_doys = sorted({min(v.timetuple().tm_yday, 366) for v in valid_dts})
        doy_cache = {
            doy: xr.open_dataset(CLIMO_CACHE_DIR / f"era5_climo_{reg_key}_doy{doy:03d}.nc").load()
            for doy in needed_doys
        }
        sample_ds = next(iter(doy_cache.values()))
        avail_hours = [int(h) for h in sample_ds.hour.values]
        for v_dt in valid_dts:
            doy = min(v_dt.timetuple().tm_yday, 366)
            hr = min(avail_hours, key=lambda h: abs(h - v_dt.hour))
            p_slices.append(doy_cache[doy]["tp_6hr_mm"].sel(hour=hr, drop=True))
            t_slices.append(doy_cache[doy]["t2m_k"].sel(hour=hr, drop=True))

    climo_p_mm = sum(p_slices)
    climo_t_k = xr.concat(t_slices, dim="step", coords="minimal", compat="override").mean(dim="step")

    climo_p_aligned = climo_p_mm.interp(
        latitude=target_grid_sub.latitude, longitude=target_grid_sub.longitude, method="linear"
    )
    climo_t_aligned = climo_t_k.interp(
        latitude=target_grid_sub.latitude, longitude=target_grid_sub.longitude, method="linear"
    )
    return climo_p_aligned, climo_t_aligned


def subset_region(da: xr.DataArray, reg_key: str) -> xr.DataArray:
    lon_w, lon_e, lat_s, lat_n = REGIONS[reg_key]["extent"]
    return da.sel(longitude=slice(lon_w, lon_e), latitude=slice(lat_s, lat_n))


def compute_region_table_stats(
    reg_key: str,
    new_p_sub: xr.DataArray,
    anom_p_sub: xr.DataArray | None,
    delta_p_sub: xr.DataArray,
    new_t_sub: xr.DataArray,
    anom_t_sub: xr.DataArray | None,
    delta_t_sub: xr.DataArray,
    cfg: dict,
) -> dict:
    reg = REGIONS[reg_key]
    cfg_overrides = cfg.get("crop_weights", {}).get(reg_key, {})
    norm_overrides = {_strip_accents(k): v for k, v in cfg_overrides.items()}

    rows = []
    for jur in reg["jurisdictions"]:
        norm_name = _strip_accents(jur["name"])
        ov = norm_overrides.get(norm_name, {})
        s_w = float(ov.get("soy", jur["soy"]))
        w2d = get_jurisdiction_weights_2d(new_p_sub, jur["iso_a2"], jur["name"])

        def _wmean(arr: xr.DataArray | None) -> float:
            if arr is None:
                return 0.0
            vals = np.nan_to_num(arr.values, nan=0.0)
            return float(np.sum(vals * w2d))

        rows.append(
            {
                "code": jur["code"],
                "iso_a2": jur["iso_a2"],
                "display_name": jur["name"],
                "soy_raw": s_w,
                "new_p": _wmean(new_p_sub),
                "anom_p": _wmean(anom_p_sub),
                "delta_p": _wmean(delta_p_sub),
                "new_t": _wmean(new_t_sub),
                "anom_t": _wmean(anom_t_sub),
                "delta_t": _wmean(delta_t_sub),
            }
        )

    soy_tot = sum(r["soy_raw"] for r in rows) or 1.0
    for r in rows:
        r["soy_w"] = r["soy_raw"] / soy_tot

    def _subset_rollup(subset_rows: list[dict]) -> dict:
        sub_tot = sum(r["soy_w"] for r in subset_rows) or 1.0
        return {
            "share": sub_tot,
            "new_p": sum(r["new_p"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "anom_p": sum(r["anom_p"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "delta_p": sum(r["delta_p"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "new_t": sum(r["new_t"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "anom_t": sum(r["anom_t"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "delta_t": sum(r["delta_t"] * (r["soy_w"] / sub_tot) for r in subset_rows),
        }

    country_summaries = []
    for iso_code, c_label in reg.get("country_rollups", []):
        c_rows = [r for r in rows if r["iso_a2"] == iso_code]
        if c_rows:
            country_summaries.append((c_label, _subset_rollup(c_rows)))

    return {
        "rollup_label": reg["rollup_label"],
        "has_anom": anom_p_sub is not None,
        "rows": rows,
        "country_summaries": country_summaries,
        "soy_weighted": _subset_rollup(rows),
    }


# ---------------------------------------------------------------------------
# Herbie Factory, Sticky Single-Mirror Retry Reader & Batch Poller
# ---------------------------------------------------------------------------
def make_herbie(
    run_dt: datetime,
    model: str,
    fxx: int,
    gefs_product: str = "atmos.5",
    ec_stream: str = "enfo",
    priority: list[str] | None = None,
) -> Herbie:
    naive_dt = run_dt.replace(tzinfo=None)
    if model == "gfs":
        return Herbie(
            naive_dt,
            model="gfs",
            product="pgrb2.0p25",
            fxx=fxx,
            save_dir=HERBIE_SCRATCH,
            priority=priority or ["aws", "nomads", "google"],
            verbose=False,
        )
    elif model == "gefs":
        return Herbie(
            naive_dt,
            model="gefs",
            product=gefs_product,
            member="mean",
            fxx=fxx,
            save_dir=HERBIE_SCRATCH,
            priority=priority or ["aws", "nomads", "google"],
            verbose=False,
        )
    elif model == "ecmwf":
        return Herbie(
            naive_dt,
            model="ifs",
            product="oper",
            resolution="0p25",
            fxx=fxx,
            save_dir=HERBIE_SCRATCH,
            priority=priority or list(_PREFERRED_IFS_MIRROR),
            verbose=False,
        )
    elif model == "ecmwf_ens":
        return Herbie(
            naive_dt,
            model="ifs",
            product=ec_stream,
            resolution="0p25",
            fxx=fxx,
            save_dir=HERBIE_SCRATCH,
            priority=priority or list(_PREFERRED_IFS_MIRROR),
            verbose=False,
        )
    raise ValueError(f"Unsupported model: {model}")


def _download_coalesced_grib_subset(h_curr: Herbie, search: str, out_path: Path) -> Path:
    """
    Download matching GRIB messages by merging adjacent byte ranges into 1-2 HTTP range requests
    instead of 51 rapid-fire S3 GET requests (prevents AWS S3 503 Slow Down on ifs:enfo).
    """
    inv = h_curr.inventory(search)
    if inv is None or len(inv) == 0:
        raise RuntimeError(f"Empty inventory for '{search}' on {h_curr.grib_source}")

    grib_url = h_curr.grib
    if not grib_url:
        raise RuntimeError(f"No GRIB URL resolved for {h_curr}")

    # Build (start_byte, end_byte_inclusive_or_None) spans and coalesce contiguous/nearby ranges (<64 KB gap)
    spans: list[list[int | None]] = []
    for _, row in inv.sort_values("start_byte").iterrows():
        sb = int(row["start_byte"])
        eb_val = row.get("end_byte", None)
        eb = None if (eb_val is None or str(eb_val) in ("", "nan", "<NA>")) else int(eb_val)
        if spans and spans[-1][1] is not None and eb is not None and sb <= (spans[-1][1] + 65536):
            spans[-1][1] = max(spans[-1][1], eb)
        else:
            spans.append([sb, eb])

    headers_base = {"User-Agent": "agwx-mailer/1.0"}
    with requests.Session() as sess, open(out_path, "wb") as fout:
        for sb, eb in spans:
            rng = f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"
            resp = sess.get(
                grib_url,
                headers={**headers_base, "Range": rng},
                timeout=(10, 60),
            )
            if resp.status_code not in (200, 206):
                resp.raise_for_status()
            fout.write(resp.content)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Coalesced download produced empty file for '{search}'")
    return out_path


def download_and_read_var(
    H: Herbie, search: str, var_name: str, average_ens: bool = False
) -> xr.DataArray:
    """Download GRIB2 slice with coalesced multi-member range requests & 8-min mirror failover."""
    global _PREFERRED_IFS_MIRROR

    ifs_mirrors = ["aws", "azure", "google"]
    ec_candidates = list(_PREFERRED_IFS_MIRROR) + [
        m for m in ifs_mirrors if m not in _PREFERRED_IFS_MIRROR
    ]
    ncep_candidates = ["aws", "google", "nomads"]
    max_attempts = 11 if H.model == "ifs" else 7
    last_err = None

    for attempt in range(max_attempts):
        h_curr = None
        try:
            if attempt == 0:
                h_curr = H
            else:
                if H.model == "ifs":
                    # Cycle cleanly through aws -> azure -> google so live mirror lag clears
                    prio = [ec_candidates[attempt % len(ec_candidates)]]
                else:
                    prio = [ncep_candidates[attempt % len(ncep_candidates)]]
                extra = {"resolution": "0p25"} if H.model == "ifs" else {}
                if getattr(H, "member", None):
                    extra["member"] = H.member
                h_curr = Herbie(
                    H.date,
                    model=H.model,
                    product=H.product,
                    fxx=H.fxx,
                    save_dir=HERBIE_SCRATCH,
                    priority=prio,
                    verbose=False,
                    **extra,
                )

            if not getattr(h_curr, "grib", None):
                src_hint = prio[0] if attempt > 0 else "default"
                raise FileNotFoundError(f"GRIB not yet mirrored on '{src_hint}'")

            if average_ens and H.model == "ifs":
                safe_tag = re.sub(r"[^a-zA-Z0-9]+", "_", search).strip("_")
                out_file = (
                    Path(HERBIE_SCRATCH)
                    / f"coal_{H.model}_{H.product}_{H.date:%Y%m%d%H}_f{H.fxx:03d}_{safe_tag}_{threading.get_ident()}.grib2"
                )
                local_file = _download_coalesced_grib_subset(h_curr, search, out_file)
            else:
                local_file = h_curr.download(search, verbose=False, overwrite=(attempt > 0))
                if local_file is None or not Path(local_file).exists():
                    raise RuntimeError(f"Herbie download returned no file for '{search}' ({h_curr})")

            good_src = getattr(h_curr, "grib_source", None)
            if H.model == "ifs" and good_src in ifs_mirrors and _PREFERRED_IFS_MIRROR[0] != good_src:
                _PREFERRED_IFS_MIRROR = [good_src] + [m for m in ifs_mirrors if m != good_src]
                print(f"    [Mirror] Locked onto healthy IFS mirror: '{good_src}'", flush=True)

            with _CFGRIB_LOCK:
                datasets = cfgrib.open_datasets(str(local_file), backend_kwargs={"indexpath": ""})
                if average_ens:
                    member_sum = None
                    member_count = 0
                    for d in datasets:
                        if var_name in d:
                            ds = normalize_grid(d)
                            da = ds[var_name].load()
                            if "number" in da.dims:
                                member_count += int(da.sizes["number"])
                                part = da.sum(dim="number")
                            else:
                                member_count += 1
                                part = da
                            member_sum = part if member_sum is None else (member_sum + part)
                        d.close()
                    if member_sum is not None and member_count > 0:
                        return member_sum / float(member_count)
                else:
                    for d in datasets:
                        if var_name in d:
                            ds = normalize_grid(d)
                            da = ds[var_name].load()
                            d.close()
                            return da
                        d.close()
                avail = [list(d.data_vars) for d in datasets]
                raise KeyError(f"Variable '{var_name}' not found in {local_file}; found {avail}")

        except Exception as exc:
            last_err = exc
            # Give live ifs:enfo mirror sync up to ~7-8 mins across 11 attempts before failing
            wait_s = min(4 * (2 ** min(attempt, 3)), 40) + random.uniform(1.0, 5.0)
            src_tag = (
                getattr(h_curr, "grib_source", None)
                or (prio[0] if attempt > 0 else "primary")
            )
            print(
                f"    [Retry {attempt + 1}/{max_attempts}] {H.model}:{H.product} f{H.fxx:03d} via '{src_tag}' "
                f"({exc.__class__.__name__}: {exc}) — next mirror in {wait_s:.1f}s...",
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(
        f"Failed after {max_attempts} retries on {H.model}:{H.product} f{H.fxx:03d} ({search})"
    ) from last_err


def _is_aifs_model(model: str) -> bool:
    return model in ("ecmwf", "ecmwf_ens", "aifs", "aifs_ens")


def _is_aifs_ens(model: str) -> bool:
    return model in ("ecmwf_ens", "aifs_ens")


def _aifs_rel_paths(run_dt: datetime, model: str, fxx: int) -> list[str]:
    ymd = run_dt.strftime("%Y%m%d")
    cyc = f"{run_dt.hour:02d}z"
    stamp = run_dt.strftime("%Y%m%d%H0000")
    if _is_aifs_ens(model):
        base = f"{ymd}/{cyc}/aifs-ens/0p25/enfo/{stamp}-{fxx}h-enfo"
        return [f"{base}-cf", f"{base}-pf"]
    base = f"{ymd}/{cyc}/aifs-single/0p25/oper/{stamp}-{fxx}h-oper-fc"
    return [base]


def _parse_aifs_index_spans(idx_text: str, param: str) -> list[tuple[int, int | None]]:
    spans: list[list[int | None]] = []
    rows = []
    for line in idx_text.splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("param") == param:
            sb = int(rec["_offset"])
            ln = rec.get("_length")
            eb = (sb + int(ln) - 1) if ln is not None else None
            rows.append((sb, eb))
    for sb, eb in sorted(rows, key=lambda x: x[0]):
        if spans and spans[-1][1] is not None and eb is not None and sb <= (spans[-1][1] + 65536):
            spans[-1][1] = max(spans[-1][1], eb)
        else:
            spans.append([sb, eb])
    return [(s[0], s[1]) for s in spans]


def _aifs_step_is_ready(run_dt: datetime, model: str, fxx: int) -> bool:
    rel_list = _aifs_rel_paths(run_dt, model, fxx)
    mirrors = list(_PREFERRED_IFS_MIRROR) + [
        m for m in ("aws", "google") if m not in _PREFERRED_IFS_MIRROR
    ]
    for mir in mirrors:
        root = ECMWF_MIRROR_ROOTS[mir]
        ok_all = True
        for rel in rel_list:
            try:
                r = requests.get(f"{root}/{rel}.index", timeout=(6, 15))
                if r.status_code != 200 or '"param": "tp"' not in r.text and '"param":"tp"' not in r.text:
                    ok_all = False
                    break
            except Exception:
                ok_all = False
                break
        if ok_all:
            return True
    return False


def fetch_aifs_var(
    run_dt: datetime, model: str, fxx: int, param: str, var_name: str
) -> xr.DataArray:
    """
    Download AIFS Single (oper-fc) or AIFS ENS 51-member mean (enfo-cf + enfo-pf)
    via coalesced HTTP Range requests across AWS S3 and Google Cloud mirrors.
    """
    global _PREFERRED_IFS_MIRROR
    rel_list = _aifs_rel_paths(run_dt, model, fxx)
    is_ens = _is_aifs_ens(model)
    mirrors = list(_PREFERRED_IFS_MIRROR) + [
        m for m in ("aws", "google") if m not in _PREFERRED_IFS_MIRROR
    ]
    max_attempts = 10
    last_err = None

    for attempt in range(max_attempts):
        mir = mirrors[attempt % len(mirrors)]
        root = ECMWF_MIRROR_ROOTS[mir]
        out_file = (
            Path(HERBIE_SCRATCH)
            / f"aifs_{model}_{run_dt:%Y%m%d%H}_f{fxx:03d}_{param}_{threading.get_ident()}.grib2"
        )
        try:
            with requests.Session() as sess, open(out_file, "wb") as fout:
                for rel in rel_list:
                    idx_resp = sess.get(
                        f"{root}/{rel}.index",
                        headers={"User-Agent": "agwx-mailer/1.0"},
                        timeout=(8, 25),
                    )
                    if idx_resp.status_code != 200:
                        idx_resp.raise_for_status()
                    spans = _parse_aifs_index_spans(idx_resp.text, param)
                    if not spans:
                        raise KeyError(f"Param '{param}' not in {rel}.index on {mir}")
                    for sb, eb in spans:
                        rng = f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"
                        g_resp = sess.get(
                            f"{root}/{rel}.grib2",
                            headers={"User-Agent": "agwx-mailer/1.0", "Range": rng},
                            timeout=(10, 60),
                        )
                        if g_resp.status_code not in (200, 206):
                            g_resp.raise_for_status()
                        fout.write(g_resp.content)

            if _PREFERRED_IFS_MIRROR[0] != mir:
                _PREFERRED_IFS_MIRROR = [mir] + [m for m in ("aws", "google") if m != mir]
                print(f"    [Mirror] Locked onto healthy AIFS mirror: '{mir}'", flush=True)

            with _CFGRIB_LOCK:
                datasets = cfgrib.open_datasets(str(out_file), backend_kwargs={"indexpath": ""})
                if is_ens:
                    member_sum = None
                    member_count = 0
                    units_attr = ""
                    for d in datasets:
                        if var_name in d:
                            ds = normalize_grid(d)
                            da = ds[var_name].load()
                            units_attr = units_attr or str(da.attrs.get("units", ""))
                            if "number" in da.dims:
                                member_count += int(da.sizes["number"])
                                part = da.sum(dim="number")
                            else:
                                member_count += 1
                                part = da
                            member_sum = part if member_sum is None else (member_sum + part)
                        d.close()
                    if member_sum is not None and member_count > 0:
                        res = member_sum / float(member_count)
                        res.attrs["units"] = units_attr
                        return res
                else:
                    for d in datasets:
                        if var_name in d:
                            ds = normalize_grid(d)
                            da = ds[var_name].load()
                            d.close()
                            return da
                        d.close()
                avail = [list(d.data_vars) for d in datasets]
                raise KeyError(f"Variable '{var_name}' not decoded in {out_file}; found {avail}")

        except Exception as exc:
            last_err = exc
            wait_s = min(4 * (2 ** min(attempt, 3)), 35) + random.uniform(0.8, 3.5)
            print(
                f"    [Retry {attempt + 1}/{max_attempts}] AIFS({model}) f{fxx:03d} '{param}' via '{mir}' "
                f"({exc.__class__.__name__}: {exc}) — switching mirror in {wait_s:.1f}s...",
                flush=True,
            )
            time.sleep(wait_s)
        finally:
            try:
                out_file.unlink(missing_ok=True)
            except Exception:
                pass

    raise RuntimeError(
        f"Failed after {max_attempts} retries on AIFS({model}) f{fxx:03d} ({param})"
    ) from last_err


def _tp_to_mm(da: xr.DataArray) -> xr.DataArray:
    """Convert GRIB total precipitation to mm (handles both 'm' in IFS and 'kg m**-2' in AIFS)."""
    u = str(da.attrs.get("units", "")).strip().lower()
    if u in ("m", "meter", "meters", "metre", "metres"):
        return da * 1000.0
    return da


def step_is_ready(run_dt: datetime, model: str, fxx: int, gefs_product: str = "atmos.5") -> bool:
    try:
        if _is_aifs_model(model):
            return _aifs_step_is_ready(run_dt, model, fxx)
        h = make_herbie(run_dt, model, fxx, gefs_product=gefs_product)
        return bool(h.idx) and len(h.inventory()) > 0
    except Exception:
        return False


def wait_for_batch(
    run_dt: datetime,
    model: str,
    steps: list[int],
    poll_sec: int,
    max_wait_min: int,
    gefs_product: str = "atmos.5",
) -> None:
    deadline = time.time() + max_wait_min * 60
    gate_step = max(steps)
    tag = MODEL_META[model]["label"]
    print(f"[{tag}] Polling for f{gate_step:03d} ({run_dt:%Y-%m-%d %Hz})...", flush=True)

    while time.time() < deadline:
        if step_is_ready(run_dt, model, gate_step, gefs_product=gefs_product):
            if all(step_is_ready(run_dt, model, s, gefs_product=gefs_product) for s in steps):
                print(f"[{tag}] Batch ready through f{gate_step:03d} — generating maps now!", flush=True)
                return
        time.sleep(poll_sec)
    raise TimeoutError(f"Timed out waiting for {tag} f{gate_step:03d}")


# ---------------------------------------------------------------------------
# Precipitation & 2m Temperature Extraction (NCEP + ECMWF AIFS Single/ENS)
# ---------------------------------------------------------------------------
def fetch_ncep_6h_precip(
    run_dt: datetime, model: str, fxx: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    H = make_herbie(run_dt, model, fxx, gefs_product=gefs_product)
    search = rf":APCP:surface:{fxx - 6}-{fxx} hour acc"
    return download_and_read_var(H, search, "tp")


def fetch_aifs_cum_tp_mm(run_dt: datetime, model: str, fxx: int) -> xr.DataArray:
    if fxx == 0:
        t0 = fetch_aifs_var(run_dt, model, 0, "2t", "t2m")
        return xr.zeros_like(t0)
    da = fetch_aifs_var(run_dt, model, fxx, "tp", "tp")
    return _tp_to_mm(da).clip(min=0.0)


def get_window_precip_mm(
    run_dt: datetime, model: str, start_hr: int, end_hr: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    if _is_aifs_model(model):
        tp_end = fetch_aifs_cum_tp_mm(run_dt, model, end_hr)
        if start_hr == 0:
            return tp_end
        tp_start = fetch_aifs_cum_tp_mm(run_dt, model, start_hr)
        return (tp_end - tp_start).clip(min=0.0)

    steps = list(range(start_hr + 6, end_hr + 1, 6))
    with ThreadPoolExecutor(max_workers=4) as pool:
        arrays = list(
            pool.map(lambda h: fetch_ncep_6h_precip(run_dt, model, h, gefs_product), steps)
        )
    return sum(arrays)


def fetch_single_t2m_k(
    run_dt: datetime, model: str, fxx: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    if model in ("gfs", "gefs"):
        H = make_herbie(run_dt, model, fxx, gefs_product=gefs_product)
        return download_and_read_var(H, ":TMP:2 m above ground:", "t2m")
    elif _is_aifs_model(model):
        return fetch_aifs_var(run_dt, model, fxx, "2t", "t2m")
    raise ValueError(f"Unsupported model: {model}")


def get_window_mean_t2m_k(
    run_dt: datetime, model: str, start_hr: int, end_hr: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    stride = 12 if _is_aifs_ens(model) else 6
    steps = list(range(start_hr + stride, end_hr + 1, stride))
    with ThreadPoolExecutor(max_workers=4) as pool:
        arrays = list(pool.map(lambda h: fetch_single_t2m_k(run_dt, model, h, gefs_product), steps))
    return xr.concat(arrays, dim="step", coords="minimal", compat="override").mean(dim="step")


# ---------------------------------------------------------------------------
# Unified Map Renderer & HTML Table Builder
# ---------------------------------------------------------------------------
def render_weather_map(
    sub_da: xr.DataArray,
    region_key: str,
    header_line1: str,
    header_line2: str,
    cmap,
    vmin: float,
    vmax: float,
    cbar_label: str,
    diverging: bool = True,
    cbar_extend: str = "both",
) -> bytes:
    reg = REGIONS[region_key]
    lon_w, lon_e, lat_s, lat_n = reg["extent"]

    figsize = (10.0, 7.2) if region_key == "US_Corn_Soy" else (9.2, 9.2)
    fig = plt.figure(figsize=figsize, dpi=155)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_w, lon_e, lat_s, lat_n], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef3f7")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#ffffff")

    qpf_ticks = None
    if not diverging and cmap is CMAP_PRECIP_ABS:
        knots = QPF_KNOTS_MM if vmax > 25.0 else QPF_KNOTS_IN
        qpf_ticks = QPF_TICKS_MM if vmax > 25.0 else QPF_TICKS_IN
        norm = _make_smooth_qpf_norm(knots)
    elif diverging:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    mesh = ax.pcolormesh(
        sub_da.longitude,
        sub_da.latitude,
        sub_da.values,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
    )

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef3f7", zorder=2)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#333333", zorder=3
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"), linewidth=0.9, edgecolor="#222222", zorder=3
    )
    states = cfeature.NaturalEarthFeature(
        category="cultural",
        name="admin_1_states_provinces_lines",
        scale="50m",
        facecolor="none",
    )
    ax.add_feature(states, linewidth=0.55, edgecolor="#555555", zorder=3)

    cbar = plt.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        pad=0.035,
        fraction=0.046,
        extend=cbar_extend,
        ticks=qpf_ticks,
    )
    if qpf_ticks is not None and vmax <= 25.0:
        cbar.ax.set_xticklabels([f"{t:g}" for t in qpf_ticks])
    cbar.set_label(cbar_label, fontsize=9.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5 if qpf_ticks is not None else 9)

    ax.text(
        0.0,
        1.065,
        header_line1,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#111111",
        va="bottom",
        ha="left",
    )
    ax.text(
        0.0,
        1.018,
        header_line2,
        transform=ax.transAxes,
        fontsize=9.3,
        color="#4a5568",
        va="bottom",
        ha="left",
    )

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _precip_cell_style(val: float, p_unit: str, heavy_in: float = 0.35) -> str:
    thresh = 0.05 if p_unit == "in" else 1.25
    heavy = heavy_in if p_unit == "in" else heavy_in * 25.4
    if val >= heavy:
        return "background:#d9f2e1;color:#0b5d2a;font-weight:bold;"
    if val >= thresh:
        return "background:#eef9f1;color:#146c36;font-weight:bold;"
    if val <= -heavy:
        return "background:#fadbd8;color:#922b21;font-weight:bold;"
    if val <= -thresh:
        return "background:#fdf0ef;color:#a93226;font-weight:bold;"
    return "color:#555555;"


def _temp_cell_style(val: float, t_unit: str, heavy_f: float = 2.0) -> str:
    thresh = 0.4 if t_unit == "F" else 0.22
    heavy = heavy_f if t_unit == "F" else heavy_f / 1.8
    if val >= heavy:
        return "background:#fadbd8;color:#922b21;font-weight:bold;"
    if val >= thresh:
        return "background:#fdf0ef;color:#a93226;font-weight:bold;"
    if val <= -heavy:
        return "background:#d6eaf8;color:#1b4f72;font-weight:bold;"
    if val <= -thresh:
        return "background:#ebf5fb;color:#21618c;font-weight:bold;"
    return "color:#555555;"


def build_region_table_html(stats: dict, p_unit: str, t_unit: str) -> str:
    p_fmt = ".2f" if p_unit == "in" else ".1f"
    t_sym = "°F" if t_unit == "F" else "°C"
    has_anom = stats.get("has_anom", False)

    th_style = (
        "padding:6px 7px;border:1px solid #cfd8dc;background:#263238;color:#ffffff;"
        "font-size:11.5px;text-align:right;"
    )
    td_base = "padding:6px 7px;border:1px solid #dfe4e8;font-size:12px;text-align:right;"

    parts = [
        "<table style='border-collapse:collapse;width:100%;font-family:Arial,sans-serif;margin:6px 0 14px;'>",
        "<thead><tr>",
        f"<th style='{th_style}text-align:left;'>State / Province</th>",
        f"<th style='{th_style}'>Soy Wt</th>",
        f"<th style='{th_style}'>Fcst Precip ({p_unit})</th>",
    ]
    if has_anom:
        parts.append(f"<th style='{th_style}'>Precip Anom ({p_unit})</th>")
    parts.extend(
        [
            f"<th style='{th_style}'>Precip 12h &Delta; ({p_unit})</th>",
            f"<th style='{th_style}'>Mean 2m Temp ({t_sym})</th>",
        ]
    )
    if has_anom:
        parts.append(f"<th style='{th_style}'>Temp Anom ({t_sym})</th>")
    parts.append(f"<th style='{th_style}'>Temp 12h &Delta; ({t_sym})</th></tr></thead><tbody>")

    def _emit_row(
        label: str,
        soy_share: float,
        d: dict,
        row_bg: str = "",
        top_bdr: str = "",
        bold_name: bool = True,
    ) -> str:
        pa_sty = _precip_cell_style(d["anom_p"], p_unit, heavy_in=0.60)
        pd_sty = _precip_cell_style(d["delta_p"], p_unit, heavy_in=0.35)
        ta_sty = _temp_cell_style(d["anom_t"], t_unit, heavy_f=3.0)
        td_sty = _temp_cell_style(d["delta_t"], t_unit, heavy_f=2.0)
        name_wt = "font-weight:600;" if bold_name else ""
        cells = [
            f"<tr style='{row_bg}'>",
            f"<td style='{td_base}{row_bg}text-align:left;{name_wt}'>{label}</td>",
            f"<td style='{td_base}{row_bg}color:#555;'>{soy_share*100:.1f}%</td>",
            f"<td style='{td_base}{row_bg}'>{d['new_p']:{p_fmt}}</td>",
        ]
        if has_anom:
            cells.append(f"<td style='{td_base}{top_bdr}{pa_sty}'>{d['anom_p']:+{p_fmt}}</td>")
        cells.extend(
            [
                f"<td style='{td_base}{top_bdr}{pd_sty}'>{d['delta_p']:+{p_fmt}}</td>",
                f"<td style='{td_base}{row_bg}'>{d['new_t']:.1f}</td>",
            ]
        )
        if has_anom:
            cells.append(f"<td style='{td_base}{top_bdr}{ta_sty}'>{d['anom_t']:+.1f}</td>")
        cells.append(f"<td style='{td_base}{top_bdr}{td_sty}'>{d['delta_t']:+.1f}</td></tr>")
        return "".join(cells)

    for r in stats["rows"]:
        parts.append(_emit_row(f"{r['display_name']} ({r['code']})", r["soy_w"], r))

    for c_idx, (c_label, c_agg) in enumerate(stats.get("country_summaries", [])):
        top_bdr = "border-top:2px solid #90a4ae;" if c_idx == 0 else ""
        sub_bg = f"background:#f8fafc;font-weight:600;{top_bdr}"
        parts.append(
            _emit_row(f"{c_label} — Soy-Weighted Avg", c_agg["share"], c_agg, sub_bg, top_bdr)
        )

    agg = stats["soy_weighted"]
    top_bdr = "border-top:2px solid #607d8b;"
    row_bg = f"background:#eef2f6;font-weight:bold;{top_bdr}"
    parts.append(
        _emit_row(f"{stats['rollup_label']} — Soy-Weighted Avg", 1.0, agg, row_bg, top_bdr)
    )

    parts.append("</tbody></table>")
    return "".join(parts)


def send_batch_email(
    cfg: dict,
    subject: str,
    model_label: str,
    batch_label: str,
    valid_str: str,
    active_regions: list[str],
    map_rows_by_region: dict[str, list[tuple[str, str, str]]],
    images: dict[str, bytes],
    table_html_by_region: dict[str, str],
) -> None:
    recipients = cfg["distribution_list"]
    smtp_cfg = cfg["smtp"]
    password = os.environ.get("AGWX_SMTP_PASS", smtp_cfg["password"])

    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = smtp_cfg["sender"]
    msg["To"] = smtp_cfg["sender"]

    html_sections = [
        f"<h2 style='font-family:Arial,sans-serif;margin-bottom:4px;'>{subject}</h2>",
        f"<p style='font-family:Arial,sans-serif;color:#555;margin-top:0;'>"
        f"<strong>Product:</strong> {model_label} &nbsp;|&nbsp; "
        f"<strong>Window:</strong> {batch_label} &nbsp;|&nbsp; "
        f"<strong>Valid:</strong> {valid_str}</p>",
        "<table style='border-collapse:collapse;width:100%;max-width:1100px;'>",
    ]

    for reg_key in active_regions:
        reg_meta = REGIONS[reg_key]
        html_sections.append(
            f"<tr><td colspan='2' style='font-family:Arial,sans-serif;padding:12px 4px 2px;'>"
            f"<h3 style='margin-bottom:4px;'>{reg_meta['title']}</h3></td></tr>"
        )
        for sec_heading, p_cid, t_cid in map_rows_by_region[reg_key]:
            html_sections.append(
                f"<tr><td colspan='2' style='font-family:Arial,sans-serif;padding:8px 6px 2px;"
                f"font-size:13px;font-weight:bold;color:#263238;'>{sec_heading}</td></tr>"
                f"<tr>"
                f"<td style='padding:4px;width:50%;'><img src='cid:{p_cid}' style='width:100%;border:1px solid #ddd;'/></td>"
                f"<td style='padding:4px;width:50%;'><img src='cid:{t_cid}' style='width:100%;border:1px solid #ddd;'/></td>"
                f"</tr>"
            )
        html_sections.append(
            f"<tr><td colspan='2' style='padding:4px;'>{table_html_by_region[reg_key]}</td></tr>"
        )

    html_sections.append(
        "</table>"
        "<p style='font-family:Arial,sans-serif;font-size:11px;color:#777;'>"
        "Note: State/province values are cosine-latitude area-weighted across all grid nodes inside each "
        "Admin-1 boundary. Anomalies are departures from ERA5 30-year (1990–2019) 6-hourly climatology "
        "matched to exact valid timestamps. Rollups reflect normalized soybean production weights.</p>"
    )
    msg.attach(MIMEText("".join(html_sections), "html"))

    for cid_name, png_bytes in images.items():
        img_part = MIMEImage(png_bytes, _subtype="png")
        img_part.add_header("Content-ID", f"<{cid_name}>")
        img_part.add_header("Content-Disposition", "inline", filename=f"{cid_name}.png")
        msg.attach(img_part)

    with smtplib.SMTP(smtp_cfg["host"], smtp_cfg["port"]) as server:
        server.starttls()
        server.login(smtp_cfg["username"], password)
        server.sendmail(smtp_cfg["sender"], recipients, msg.as_string())

    print(f"Sent '{subject}' to {len(recipients)} recipients.", flush=True)


# ---------------------------------------------------------------------------
# Background Prior-Cycle Pre-Fetcher & Main Pipeline Runner
# ---------------------------------------------------------------------------
def prefetch_batch_baseline(
    prev_dt: datetime,
    run_dt: datetime,
    model: str,
    label: str,
    n_start: int,
    n_end: int,
    p_start: int,
    p_end: int,
    gefs_prod: str,
    active_regions: list[str],
    show_anom: bool,
) -> tuple[xr.DataArray, xr.DataArray]:
    print(
        f"  [Pre-fetch] Loading {label} prior-cycle ({prev_dt:%m/%d %Hz}) baseline & climo in background...",
        flush=True,
    )
    load_admin1_geometries()
    if show_anom:
        try:
            _warm_window_climo_cache(active_regions, run_dt, n_start, n_end)
        except Exception as exc:
            print(f"  [Pre-fetch Warning] Climo warm-up skipped ({exc})", flush=True)

    prev_p_mm = get_window_precip_mm(prev_dt, model, p_start, p_end, gefs_product=gefs_prod)
    prev_t_k = get_window_mean_t2m_k(prev_dt, model, p_start, p_end, gefs_product=gefs_prod)
    print(f"  [Pre-fetch] {label} prior-cycle baseline ready in memory!", flush=True)
    return prev_p_mm, prev_t_k


def run_cycle(model: str, run_dt: datetime, cfg: dict) -> None:
    prev_dt = run_dt - timedelta(hours=12)
    st = cfg["settings"]
    p_unit = st.get("precip_units", "in")
    t_unit = st.get("temp_units", "F")
    is_ens = MODEL_META[model]["is_ens"]
    active_regions = get_active_region_keys(cfg)

    show_abs = st.get("enable_absolute_maps", ENABLE_ABSOLUTE_MAPS)
    show_anom = st.get("enable_anomaly_maps", ENABLE_ANOMALY_MAPS)

    if p_unit == "in":
        p_ror_vmax = st.get("ens_precip_vmax", 1.25) if is_ens else st.get("det_precip_vmax", 2.0)
        p_abs_vmax = st.get("abs_precip_vmax", 6.0)
        p_anom_vmax = st.get("anom_precip_vmax", 3.0)
        p_ror_lbl = "Precip Change Run-over-Run (inches | Red = Drier, Green = Wetter)"
        p_abs_lbl = "Forecast Total Precipitation (inches)"
        p_anom_lbl = "Precip Anomaly vs. ERA5 30-Yr Normal (inches | Red = Drier, Green = Wetter)"
    else:
        p_ror_vmax = 30.0 if is_ens else 50.0
        p_abs_vmax = 150.0
        p_anom_vmax = 75.0
        p_ror_lbl = "Precip Change Run-over-Run (mm | Red = Drier, Green = Wetter)"
        p_abs_lbl = "Forecast Total Precipitation (mm)"
        p_anom_lbl = "Precip Anomaly vs. ERA5 30-Yr Normal (mm | Red = Drier, Green = Wetter)"

    if t_unit == "F":
        t_ror_vmax = st.get("ens_temp_vmax", 6.0) if is_ens else st.get("det_temp_vmax", 10.0)
        t_anom_vmax = st.get("ens_anom_temp_vmax", 8.0) if is_ens else st.get("det_anom_temp_vmax", 10.0)
        t_ror_lbl = "Mean 2m Temp Change Run-over-Run (°F | Blue = Colder, Red = Hotter)"
        t_abs_lbl = "Forecast Mean 2m Temperature (°F)"
        t_anom_lbl = "Mean 2m Temp Anomaly vs. ERA5 30-Yr Normal (°F | Blue = Cooler, Red = Hotter)"
    else:
        t_ror_vmax = 3.5 if is_ens else 6.0
        t_anom_vmax = 4.5 if is_ens else 6.0
        t_ror_lbl = "Mean 2m Temp Change Run-over-Run (°C | Blue = Colder, Red = Hotter)"
        t_abs_lbl = "Forecast Mean 2m Temperature (°C)"
        t_anom_lbl = "Mean 2m Temp Anomaly vs. ERA5 30-Yr Normal (°C | Blue = Cooler, Red = Hotter)"

    is_ec = _is_aifs_model(model)
    b3_new_end = 348 if is_ec else 360
    batches = [
        ("Days 1-5", 0, 120, 12, 132),
        ("Days 6-10", 120, 240, 132, 252),
        ("Days 11-14.5" if is_ec else "Days 11-15", 240, b3_new_end, 252, b3_new_end + 12),
    ]

    scope_tag = "US & SA Soy" if "US_Corn_Soy" in active_regions else "SA Soy"
    t_stride = 12 if _is_aifs_ens(model) else 6

    for label, n_start, n_end, p_start, p_end in batches:
        gefs_prod = "atmos.25" if (model == "gefs" and p_end <= 240) else "atmos.5"
        required_new_steps = list(range(n_start + t_stride, n_end + 1, t_stride))

        with ThreadPoolExecutor(max_workers=1) as bg_pool:
            baseline_future = bg_pool.submit(
                prefetch_batch_baseline,
                prev_dt,
                run_dt,
                model,
                label,
                n_start,
                n_end,
                p_start,
                p_end,
                gefs_prod,
                active_regions,
                show_anom,
            )
            wait_for_batch(
                run_dt,
                model,
                required_new_steps,
                st["poll_interval_seconds"],
                st["max_wait_minutes"],
                gefs_product=gefs_prod,
            )
            print(f"  -> Downloading {label} latest run ({run_dt:%Y-%m-%d %Hz}) grids...", flush=True)
            new_p_mm = get_window_precip_mm(run_dt, model, n_start, n_end, gefs_product=gefs_prod)
            new_t_k = get_window_mean_t2m_k(run_dt, model, n_start, n_end, gefs_product=gefs_prod)
            prev_p_mm, prev_t_k = baseline_future.result()

        valid_start = run_dt + timedelta(hours=n_start)
        valid_end = run_dt + timedelta(hours=n_end)
        valid_str = f"{valid_start:%b %d %Hz} to {valid_end:%b %d %Hz}"

        grid_note = f" ({'0.25°' if gefs_prod == 'atmos.25' else '0.50°'})" if model == "gefs" else ""
        model_disp = f"{MODEL_META[model]['label']}{grid_note}"
        sub_abs = f"{model_disp} ({run_dt:%m/%d %Hz} Run)  |  Valid: {valid_str}"
        sub_anom = f"{model_disp} ({run_dt:%m/%d %Hz} vs ERA5 1990–2019 Normal)  |  Valid: {valid_str}"
        sub_ror = f"{model_disp} ({run_dt:%m/%d %Hz} vs {prev_dt:%m/%d %Hz})  |  Valid: {valid_str}"

        images: dict[str, bytes] = {}
        map_rows_by_region: dict[str, list[tuple[str, str, str]]] = {}
        table_html_by_region: dict[str, str] = {}

        for reg_key in active_regions:
            reg_meta = REGIONS[reg_key]
            new_p_sub_mm = subset_region(new_p_mm, reg_key)
            prev_p_sub_mm = subset_region(prev_p_mm, reg_key)
            new_t_sub_k = subset_region(new_t_k, reg_key)
            prev_t_sub_k = subset_region(prev_t_k, reg_key)

            if p_unit == "in":
                new_p_sub = new_p_sub_mm / 25.4
                delta_p_sub = (new_p_sub_mm - prev_p_sub_mm) / 25.4
            else:
                new_p_sub = new_p_sub_mm
                delta_p_sub = new_p_sub_mm - prev_p_sub_mm

            if t_unit == "F":
                new_t_sub = (new_t_sub_k - 273.15) * 1.8 + 32.0
                delta_t_sub = (new_t_sub_k - prev_t_sub_k) * 1.8
                t_abs_min, t_abs_max = reg_meta["temp_abs_range_f"]
            else:
                new_t_sub = new_t_sub_k - 273.15
                delta_t_sub = new_t_sub_k - prev_t_sub_k
                t_abs_min, t_abs_max = reg_meta["temp_abs_range_c"]

            anom_p_sub = None
            anom_t_sub = None
            if show_anom:
                try:
                    climo_p_mm, climo_t_k = compute_window_climatology_for_region(
                        reg_key, run_dt, n_start, n_end, new_p_sub_mm
                    )
                    anom_p_sub = (
                        (new_p_sub_mm - climo_p_mm) / 25.4
                        if p_unit == "in"
                        else (new_p_sub_mm - climo_p_mm)
                    )
                    anom_t_sub = (
                        (new_t_sub_k - climo_t_k) * 1.8
                        if t_unit == "F"
                        else (new_t_sub_k - climo_t_k)
                    )
                except Exception as exc:
                    print(f"  [Warning] Climatology fetch failed ({exc}); skipping anomaly panel.", flush=True)

            reg_rows: list[tuple[str, str, str]] = []

            # 1. Run-over-Run Change (12h Delta) first
            p_ror_cid, t_ror_cid = f"{reg_key}_ror_precip", f"{reg_key}_ror_temp"
            images[p_ror_cid] = render_weather_map(
                delta_p_sub,
                reg_key,
                f"{label} Precipitation Change (Run-over-Run)",
                sub_ror,
                CMAP_PRECIP_DIV,
                -p_ror_vmax,
                p_ror_vmax,
                p_ror_lbl,
                diverging=True,
                cbar_extend="both",
            )
            images[t_ror_cid] = render_weather_map(
                delta_t_sub,
                reg_key,
                f"{label} Mean 2m Temperature Change (Run-over-Run)",
                sub_ror,
                CMAP_TEMP_DIV,
                -t_ror_vmax,
                t_ror_vmax,
                t_ror_lbl,
                diverging=True,
                cbar_extend="both",
            )
            reg_rows.append(
                (f"1. {label} Run-over-Run Change ({run_dt:%Hz} vs. {prev_dt:%Hz})", p_ror_cid, t_ror_cid)
            )

            # 2. Absolute Forecast second
            if show_abs:
                p_abs_cid, t_abs_cid = f"{reg_key}_abs_precip", f"{reg_key}_abs_temp"
                images[p_abs_cid] = render_weather_map(
                    new_p_sub.clip(min=0.0),
                    reg_key,
                    f"{label} Forecast Total Precipitation",
                    sub_abs,
                    CMAP_PRECIP_ABS,
                    0.0,
                    p_abs_vmax,
                    p_abs_lbl,
                    diverging=False,
                    cbar_extend="max",
                )
                images[t_abs_cid] = render_weather_map(
                    new_t_sub,
                    reg_key,
                    f"{label} Forecast Mean 2m Temperature",
                    sub_abs,
                    CMAP_TEMP_ABS,
                    t_abs_min,
                    t_abs_max,
                    t_abs_lbl,
                    diverging=False,
                    cbar_extend="both",
                )
                row_num = len(reg_rows) + 1
                reg_rows.append((f"{row_num}. {label} Absolute Forecast ({run_dt:%Hz} Run)", p_abs_cid, t_abs_cid))

            # 3. Climatological Anomaly third
            if anom_p_sub is not None and anom_t_sub is not None:
                p_anom_cid, t_anom_cid = f"{reg_key}_anom_precip", f"{reg_key}_anom_temp"
                images[p_anom_cid] = render_weather_map(
                    anom_p_sub,
                    reg_key,
                    f"{label} Precipitation Anomaly (vs. 30-Yr Normal)",
                    sub_anom,
                    CMAP_PRECIP_DIV,
                    -p_anom_vmax,
                    p_anom_vmax,
                    p_anom_lbl,
                    diverging=True,
                    cbar_extend="both",
                )
                images[t_anom_cid] = render_weather_map(
                    anom_t_sub,
                    reg_key,
                    f"{label} Mean 2m Temperature Anomaly (vs. 30-Yr Normal)",
                    sub_anom,
                    CMAP_TEMP_DIV,
                    -t_anom_vmax,
                    t_anom_vmax,
                    t_anom_lbl,
                    diverging=True,
                    cbar_extend="both",
                )
                row_num = len(reg_rows) + 1
                reg_rows.append(
                    (f"{row_num}. {label} Climatological Anomaly (vs. ERA5 1990–2019 Normal)", p_anom_cid, t_anom_cid)
                )

            map_rows_by_region[reg_key] = reg_rows

            reg_stats = compute_region_table_stats(
                reg_key,
                new_p_sub,
                anom_p_sub,
                delta_p_sub,
                new_t_sub,
                anom_t_sub,
                delta_t_sub,
                cfg,
            )
            table_html_by_region[reg_key] = build_region_table_html(reg_stats, p_unit, t_unit)

        short_tag = MODEL_META[model]["short"]
        subject = f"[{short_tag} {run_dt:%Hz}] {label} {scope_tag} Δ, Forecast & Anom ({run_dt:%b %d})"
        send_batch_email(
            cfg,
            subject,
            model_disp,
            label,
            valid_str,
            active_regions,
            map_rows_by_region,
            images,
            table_html_by_region,
        )
        shutil.rmtree(HERBIE_SCRATCH, ignore_errors=True)
        os.makedirs(HERBIE_SCRATCH, exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gfs", "gefs", "ecmwf", "ecmwf_ens", "aifs", "aifs_ens"], required=True)
    parser.add_argument("--date", help="YYYY-MM-DD (UTC), defaults to most recent matching cycle")
    parser.add_argument("--cycle", choices=["00", "12"], required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    now_utc = datetime.now(timezone.utc)
    if args.date:
        init_time = datetime.strptime(f"{args.date} {args.cycle}", "%Y-%m-%d %H").replace(
            tzinfo=timezone.utc
        )
    else:
        init_time = datetime.strptime(
            f"{now_utc:%Y-%m-%d} {args.cycle}", "%Y-%m-%d %H"
        ).replace(tzinfo=timezone.utc)
        # If UTC midnight already rolled over (e.g., 7 PM MST = 02z next UTC day) and --cycle 12
        # is requested without --date, step back 1 day instead of targeting a future 12z run
        if init_time > now_utc:
            init_time -= timedelta(days=1)

    print(f"Resolved target model cycle: {args.model.upper()} {init_time:%Y-%m-%d %Hz}", flush=True)
    run_cycle(args.model, init_time, config)