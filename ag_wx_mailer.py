import os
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
import numpy as np
import xarray as xr
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from herbie import Herbie

# ---------------------------------------------------------------------------
# Quick Seasonal Toggle (Flip to True in spring for U.S. planting/growing season)
# ---------------------------------------------------------------------------
ENABLE_US_REGION = False

# ---------------------------------------------------------------------------
# Thread Lock, Scratch Cache, Metadata & Soybean Production Weights
# ---------------------------------------------------------------------------
_CFGRIB_LOCK = threading.Lock()
HERBIE_SCRATCH = os.path.join(tempfile.gettempdir(), "agwx_herbie_cache")
os.makedirs(HERBIE_SCRATCH, exist_ok=True)

MODEL_META = {
    "gfs": {"label": "GFS Det (0.25°)", "is_ens": False},
    "gefs": {"label": "GEFS 31-Member Mean", "is_ens": True},
    "ecmwf": {"label": "ECMWF IFS Det (0.25°)", "is_ens": False},
    "ecmwf_ens": {"label": "ECMWF ENS 51-Member Mean (0.25°)", "is_ens": True},
}

# South America weights represent combined BR+AR soybean production shares
# (~78% Brazil / ~22% Argentina baseline, covering ~85% of BR and ~94% of AR output)
REGIONS = {
    "US_Corn_Soy": {
        "title": "U.S. Soybean Belt",
        "extent": [-104.0, -80.0, 33.0, 49.0],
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
        "title": "South America Soybean Belt (Brazil & Argentina — >85% National Coverage)",
        "extent": [-68.0, -41.0, -39.5, -8.0],
        "rollup_label": "SA 12-State/Prov Combined",
        "country_rollups": [
            ("BR", "Brazil 7-State (~85% of BR Soy)"),
            ("AR", "Argentina 5-Prov (~94% of AR Soy)"),
        ],
        "jurisdictions": [
            # Brazil top 7 soybean states (~85% of CONAB national output)
            {"code": "MT (BR)", "name": "Mato Grosso", "iso_a2": "BR", "soy": 0.256},
            {"code": "PR (BR)", "name": "Parana", "iso_a2": "BR", "soy": 0.128},
            {"code": "RS (BR)", "name": "Rio Grande do Sul", "iso_a2": "BR", "soy": 0.119},
            {"code": "GO (BR)", "name": "Goias", "iso_a2": "BR", "soy": 0.101},
            {"code": "MS (BR)", "name": "Mato Grosso do Sul", "iso_a2": "BR", "soy": 0.082},
            {"code": "MG (BR)", "name": "Minas Gerais", "iso_a2": "BR", "soy": 0.046},
            {"code": "BA (BR)", "name": "Bahia", "iso_a2": "BR", "soy": 0.046},
            # Argentina top 5 soybean provinces (~94% of national output)
            {"code": "BA (AR)", "name": "Buenos Aires", "iso_a2": "AR", "soy": 0.073},
            {"code": "CBA (AR)", "name": "Cordoba", "iso_a2": "AR", "soy": 0.066},
            {"code": "SF (AR)", "name": "Santa Fe", "iso_a2": "AR", "soy": 0.056},
            {"code": "SDE (AR)", "name": "Santiago del Estero", "iso_a2": "AR", "soy": 0.016},
            {"code": "ER (AR)", "name": "Entre Rios", "iso_a2": "AR", "soy": 0.011},
        ],
    },
}

CMAP_PRECIP = LinearSegmentedColormap.from_list(
    "precip_ror",
    ["#7f0000", "#d73027", "#fdae61", "#ffffff", "#a6d96a", "#1a9850", "#00441b"],
    N=256,
)
CMAP_TEMP = LinearSegmentedColormap.from_list(
    "temp_ror",
    ["#053061", "#2166ac", "#67a9cf", "#ffffff", "#ef8a62", "#b2182b", "#67001f"],
    N=256,
)

_ADMIN1_GEOMS: dict[tuple[str, str], object] = {}
_GRID_MASK_CACHE: dict[tuple, np.ndarray] = {}


def get_active_region_keys(cfg: dict) -> list[str]:
    us_on = cfg.get("settings", {}).get("enable_us_region", ENABLE_US_REGION)
    keys = []
    if us_on:
        keys.append("US_Corn_Soy")
    keys.append("SA_Corn_Soy")
    return keys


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
        # AR-C is Ciudad Autonoma de Buenos Aires; AR-B is Buenos Aires Province
        if iso_sub == "AR-C":
            continue
        geom = rec.geometry
        for field in ("name", "name_en", "gn_name"):
            raw = rec.attributes.get(field)
            if raw:
                key = (iso, _strip_accents(str(raw)))
                # If two records ever share a normalized name, keep the larger province polygon
                if key not in _ADMIN1_GEOMS or geom.area > _ADMIN1_GEOMS[key].area:
                    _ADMIN1_GEOMS[key] = geom
    return _ADMIN1_GEOMS

    shp_path = shpreader.natural_earth(
        resolution="10m", category="cultural", name="admin_1_states_provinces"
    )
    reader = shpreader.Reader(shp_path)
    for rec in reader.records():
        iso = (rec.attributes.get("iso_a2") or "").strip().upper()
        if iso not in ("US", "BR", "AR"):
            continue
        type_en = _strip_accents(str(rec.attributes.get("type_en") or ""))
        for field in ("name", "name_en", "gn_name"):
            raw = rec.attributes.get(field)
            if raw:
                key = (iso, _strip_accents(str(raw)))
                # Skip Autonomous City of Buenos Aires so Province of Buenos Aires is kept
                if key == ("AR", "buenos aires") and (
                    "city" in type_en or "autonomous" in type_en or "federal" in type_en
                ):
                    continue
                _ADMIN1_GEOMS[key] = rec.geometry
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


def compute_region_table_stats(
    reg_key: str,
    new_p: xr.DataArray,
    delta_p: xr.DataArray,
    new_t: xr.DataArray,
    delta_t: xr.DataArray,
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
        w2d = get_jurisdiction_weights_2d(new_p, jur["iso_a2"], jur["name"])

        def _wmean(arr: xr.DataArray) -> float:
            vals = np.nan_to_num(arr.values, nan=0.0)
            return float(np.sum(vals * w2d))

        rows.append(
            {
                "code": jur["code"],
                "iso_a2": jur["iso_a2"],
                "display_name": jur["name"],
                "soy_raw": s_w,
                "new_p": _wmean(new_p),
                "delta_p": _wmean(delta_p),
                "new_t": _wmean(new_t),
                "delta_t": _wmean(delta_t),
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
            "delta_p": sum(r["delta_p"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "new_t": sum(r["new_t"] * (r["soy_w"] / sub_tot) for r in subset_rows),
            "delta_t": sum(r["delta_t"] * (r["soy_w"] / sub_tot) for r in subset_rows),
        }

    country_summaries = []
    for iso_code, c_label in reg.get("country_rollups", []):
        c_rows = [r for r in rows if r["iso_a2"] == iso_code]
        if c_rows:
            country_summaries.append((c_label, _subset_rollup(c_rows)))

    return {
        "rollup_label": reg["rollup_label"],
        "rows": rows,
        "country_summaries": country_summaries,
        "soy_weighted": _subset_rollup(rows),
    }


# ---------------------------------------------------------------------------
# Herbie Factory, Multi-Mirror 503 Retry Reader & Batch Poller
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
            priority=priority or ["google", "aws", "azure"],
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
            priority=priority or ["google", "aws", "azure"],
            verbose=False,
        )
    raise ValueError(f"Unsupported model: {model}")


def normalize_grid(ds: xr.Dataset) -> xr.Dataset:
    if isinstance(ds, list):
        ds = ds[0]
    if float(ds.longitude.max()) > 180.0:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180.0) % 360.0) - 180.0))
    return ds.sortby(["latitude", "longitude"])


def download_and_read_var(H: Herbie, search: str, var_name: str) -> xr.DataArray:
    """Download GRIB2 slice with 5-attempt exponential backoff + cloud mirror rotation."""
    ec_rotations = [
        ["google", "aws", "azure"],
        ["aws", "azure", "google"],
        ["azure", "google", "aws"],
    ]
    ncep_rotations = [
        ["aws", "nomads", "google"],
        ["google", "aws", "nomads"],
        ["nomads", "aws", "google"],
    ]
    last_err = None

    for attempt in range(5):
        try:
            if attempt == 0:
                h_curr = H
            else:
                prio = (
                    ec_rotations[attempt % len(ec_rotations)]
                    if H.model == "ifs"
                    else ncep_rotations[attempt % len(ncep_rotations)]
                )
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

            local_file = h_curr.download(search, verbose=False)
            if local_file is None or not Path(local_file).exists():
                raise RuntimeError(f"Herbie download returned no file for '{search}' ({h_curr})")

            with _CFGRIB_LOCK:
                datasets = cfgrib.open_datasets(str(local_file), backend_kwargs={"indexpath": ""})
                for d in datasets:
                    if var_name in d:
                        ds = normalize_grid(d)
                        da = ds[var_name].load()
                        d.close()
                        return da
                avail = [list(d.data_vars) for d in datasets]
                raise KeyError(f"Variable '{var_name}' not found in {local_file}; found {avail}")

        except Exception as exc:
            last_err = exc
            wait_s = min(8 * (2 ** attempt), 60)
            print(
                f"    [Retry {attempt + 1}/5] {H.model}:{H.product} f{H.fxx:03d} "
                f"({exc.__class__.__name__}: {exc}) — retrying in {wait_s}s..."
            )
            time.sleep(wait_s)

    raise RuntimeError(
        f"Failed after 5 retries on {H.model}:{H.product} f{H.fxx:03d} ({search})"
    ) from last_err


def step_is_ready(run_dt: datetime, model: str, fxx: int, gefs_product: str = "atmos.5") -> bool:
    try:
        if model == "ecmwf_ens":
            h_ens = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="enfo")
            h_ctl = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="oper")
            return bool(h_ens.idx) and bool(h_ctl.idx)
        return bool(make_herbie(run_dt, model, fxx, gefs_product=gefs_product).idx)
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
# Precipitation & 2m Temperature Extraction
# ---------------------------------------------------------------------------
def fetch_ncep_6h_precip(
    run_dt: datetime, model: str, fxx: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    H = make_herbie(run_dt, model, fxx, gefs_product=gefs_product)
    search = rf":APCP:surface:{fxx - 6}-{fxx} hour acc"
    return download_and_read_var(H, search, "tp")


def fetch_ecmwf_51m_cum_tp_mm(run_dt: datetime, fxx: int) -> xr.DataArray:
    if fxx == 0:
        h0 = make_herbie(run_dt, "ecmwf_ens", 0, ec_stream="oper")
        tp0 = download_and_read_var(h0, ":tp:", "tp")
        return xr.zeros_like(tp0)

    h_pf = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="enfo")
    tp_pf = download_and_read_var(h_pf, ":tp:.*:pf:", "tp")
    n_pf = tp_pf.sizes.get("number", 50)
    tp_pf_sum = tp_pf.sum(dim="number")

    h_cf = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="oper")
    tp_cf = download_and_read_var(h_cf, ":tp:", "tp")

    return ((tp_pf_sum + tp_cf) / float(n_pf + 1)) * 1000.0


def get_window_precip_mm(
    run_dt: datetime, model: str, start_hr: int, end_hr: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    if model == "ecmwf":
        tp_end = download_and_read_var(make_herbie(run_dt, "ecmwf", end_hr), ":tp:", "tp") * 1000.0
        if start_hr == 0:
            return tp_end
        tp_start = (
            download_and_read_var(make_herbie(run_dt, "ecmwf", start_hr), ":tp:", "tp") * 1000.0
        )
        return tp_end - tp_start

    elif model == "ecmwf_ens":
        tp_end = fetch_ecmwf_51m_cum_tp_mm(run_dt, end_hr)
        if start_hr == 0:
            return tp_end
        tp_start = fetch_ecmwf_51m_cum_tp_mm(run_dt, start_hr)
        return tp_end - tp_start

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
    elif model == "ecmwf":
        H = make_herbie(run_dt, "ecmwf", fxx)
        return download_and_read_var(H, ":2t:", "t2m")
    elif model == "ecmwf_ens":
        h_pf = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="enfo")
        t_pf = download_and_read_var(h_pf, ":2t:.*:pf:", "t2m")
        n_pf = t_pf.sizes.get("number", 50)
        t_pf_sum = t_pf.sum(dim="number")

        h_cf = make_herbie(run_dt, "ecmwf_ens", fxx, ec_stream="oper")
        t_cf = download_and_read_var(h_cf, ":2t:", "t2m")
        return (t_pf_sum + t_cf) / float(n_pf + 1)
    raise ValueError(f"Unsupported model: {model}")


def get_window_mean_t2m_k(
    run_dt: datetime, model: str, start_hr: int, end_hr: int, gefs_product: str = "atmos.5"
) -> xr.DataArray:
    workers = 3 if model == "ecmwf_ens" else 4
    steps = list(range(start_hr + 6, end_hr + 1, 6))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        arrays = list(pool.map(lambda h: fetch_single_t2m_k(run_dt, model, h, gefs_product), steps))
    return xr.concat(arrays, dim="step").mean(dim="step")


# ---------------------------------------------------------------------------
# Map Rendering & Soybean-Only HTML Summary Table
# ---------------------------------------------------------------------------
def render_delta_map(
    delta: xr.DataArray,
    region_key: str,
    header_line1: str,
    header_line2: str,
    cmap,
    vmax: float,
    cbar_label: str,
) -> bytes:
    reg = REGIONS[region_key]
    lon_w, lon_e, lat_s, lat_n = reg["extent"]
    sub = delta.sel(longitude=slice(lon_w, lon_e), latitude=slice(lat_s, lat_n))

    figsize = (10.0, 7.2) if region_key == "US_Corn_Soy" else (9.2, 9.2)
    fig = plt.figure(figsize=figsize, dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_w, lon_e, lat_s, lat_n], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef3f7")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#ffffff")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.9, edgecolor="#222222")
    states = cfeature.NaturalEarthFeature(
        category="cultural",
        name="admin_1_states_provinces_lines",
        scale="50m",
        facecolor="none",
    )
    ax.add_feature(states, linewidth=0.55, edgecolor="#555555")

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    mesh = ax.pcolormesh(
        sub.longitude,
        sub.latitude,
        sub.values,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
    )

    cbar = plt.colorbar(
        mesh, ax=ax, orientation="horizontal", pad=0.035, fraction=0.046, extend="both"
    )
    cbar.set_label(cbar_label, fontsize=9.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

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
        fontsize=9.5,
        color="#4a5568",
        va="bottom",
        ha="left",
    )

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _precip_cell_style(val: float, p_unit: str) -> str:
    thresh = 0.05 if p_unit == "in" else 1.25
    heavy = 0.35 if p_unit == "in" else 9.0
    if val >= heavy:
        return "background:#d9f2e1;color:#0b5d2a;font-weight:bold;"
    if val >= thresh:
        return "background:#eef9f1;color:#146c36;font-weight:bold;"
    if val <= -heavy:
        return "background:#fadbd8;color:#922b21;font-weight:bold;"
    if val <= -thresh:
        return "background:#fdf0ef;color:#a93226;font-weight:bold;"
    return "color:#555555;"


def _temp_cell_style(val: float, t_unit: str) -> str:
    thresh = 0.4 if t_unit == "F" else 0.22
    heavy = 2.0 if t_unit == "F" else 1.1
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

    th_style = (
        "padding:6px 8px;border:1px solid #cfd8dc;background:#263238;color:#ffffff;"
        "font-size:12px;text-align:right;"
    )
    td_base = "padding:6px 8px;border:1px solid #dfe4e8;font-size:12.5px;text-align:right;"

    parts = [
        "<table style='border-collapse:collapse;width:100%;font-family:Arial,sans-serif;margin:4px 0 14px;'>",
        "<thead><tr>",
        f"<th style='{th_style}text-align:left;'>State / Province</th>",
        f"<th style='{th_style}'>Soy Wt</th>",
        f"<th style='{th_style}'>Forecast Precip ({p_unit})</th>",
        f"<th style='{th_style}'>Precip &Delta; ({p_unit})</th>",
        f"<th style='{th_style}'>Mean 2m Temp ({t_sym})</th>",
        f"<th style='{th_style}'>Temp &Delta; ({t_sym})</th>",
        "</tr></thead><tbody>",
    ]

    for r in stats["rows"]:
        p_sty = _precip_cell_style(r["delta_p"], p_unit)
        t_sty = _temp_cell_style(r["delta_t"], t_unit)
        parts.append(
            "<tr>"
            f"<td style='{td_base}text-align:left;font-weight:600;'>{r['display_name']} ({r['code']})</td>"
            f"<td style='{td_base}color:#666;'>{r['soy_w']*100:.1f}%</td>"
            f"<td style='{td_base}'>{r['new_p']:{p_fmt}}</td>"
            f"<td style='{td_base}{p_sty}'>{r['delta_p']:+{p_fmt}}</td>"
            f"<td style='{td_base}'>{r['new_t']:.1f}</td>"
            f"<td style='{td_base}{t_sty}'>{r['delta_t']:+.1f}</td>"
            "</tr>"
        )

    # Optional sub-regional country rollups (Brazil 7-State & Argentina 5-Province)
    for c_idx, (c_label, c_agg) in enumerate(stats.get("country_summaries", [])):
        p_sty = _precip_cell_style(c_agg["delta_p"], p_unit)
        t_sty = _temp_cell_style(c_agg["delta_t"], t_unit)
        top_bdr = "border-top:2px solid #90a4ae;" if c_idx == 0 else ""
        sub_bg = f"background:#f8fafc;font-weight:600;{top_bdr}"
        parts.append(
            f"<tr style='{sub_bg}'>"
            f"<td style='{td_base}{sub_bg}text-align:left;'>{c_label} — Soy-Weighted Avg</td>"
            f"<td style='{td_base}{sub_bg}color:#555;'>{c_agg['share']*100:.1f}%</td>"
            f"<td style='{td_base}{sub_bg}'>{c_agg['new_p']:{p_fmt}}</td>"
            f"<td style='{td_base}{top_bdr}{p_sty}'>{c_agg['delta_p']:+{p_fmt}}</td>"
            f"<td style='{td_base}{sub_bg}'>{c_agg['new_t']:.1f}</td>"
            f"<td style='{td_base}{top_bdr}{t_sty}'>{c_agg['delta_t']:+.1f}</td>"
            "</tr>"
        )

    # Combined regional soybean-weighted rollup
    agg = stats["soy_weighted"]
    p_sty = _precip_cell_style(agg["delta_p"], p_unit)
    t_sty = _temp_cell_style(agg["delta_t"], t_unit)
    row_bg = "background:#eef2f6;font-weight:bold;border-top:2px solid #607d8b;"
    parts.append(
        f"<tr style='{row_bg}'>"
        f"<td style='{td_base}{row_bg}text-align:left;'>{stats['rollup_label']} — Soy-Weighted Avg</td>"
        f"<td style='{td_base}{row_bg}color:#333;'>100.0%</td>"
        f"<td style='{td_base}{row_bg}'>{agg['new_p']:{p_fmt}}</td>"
        f"<td style='{td_base}border-top:2px solid #607d8b;{p_sty}'>{agg['delta_p']:+{p_fmt}}</td>"
        f"<td style='{td_base}{row_bg}'>{agg['new_t']:.1f}</td>"
        f"<td style='{td_base}border-top:2px solid #607d8b;{t_sty}'>{agg['delta_t']:+.1f}</td>"
        "</tr>"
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
        p_cid, t_cid = f"{reg_key}_precip", f"{reg_key}_temp"
        html_sections.append(
            f"<tr><td colspan='2' style='font-family:Arial,sans-serif;padding:12px 4px 4px;'>"
            f"<h3 style='margin-bottom:4px;'>{reg_meta['title']}</h3></td></tr>"
            f"<tr>"
            f"<td style='padding:4px;width:50%;'><img src='cid:{p_cid}' style='width:100%;border:1px solid #ddd;'/></td>"
            f"<td style='padding:4px;width:50%;'><img src='cid:{t_cid}' style='width:100%;border:1px solid #ddd;'/></td>"
            f"</tr>"
            f"<tr><td colspan='2' style='padding:4px;'>{table_html_by_region[reg_key]}</td></tr>"
        )

    html_sections.append(
        "</table>"
        "<p style='font-family:Arial,sans-serif;font-size:11px;color:#777;'>"
        "Note: State/province values are cosine-latitude area-weighted across all grid nodes inside each "
        "Admin-1 boundary. Rollups reflect normalized soybean production weights across covered states/provinces.</p>"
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
# Main Pipeline Runner (Streams Each 5-Day Batch Immediately Upon Completion)
# ---------------------------------------------------------------------------
def run_cycle(model: str, run_dt: datetime, cfg: dict) -> None:
    prev_dt = run_dt - timedelta(hours=12)
    st = cfg["settings"]
    p_unit = st.get("precip_units", "in")
    t_unit = st.get("temp_units", "F")
    is_ens = MODEL_META[model]["is_ens"]
    active_regions = get_active_region_keys(cfg)

    if p_unit == "in":
        p_vmax = st.get("ens_precip_vmax", 1.25) if is_ens else st.get("det_precip_vmax", 2.0)
        p_label = "Precip Change Run-over-Run (inches | Red = Drier, Green = Wetter)"
    else:
        p_vmax = 30.0 if is_ens else 50.0
        p_label = "Precip Change Run-over-Run (mm | Red = Drier, Green = Wetter)"

    if t_unit == "F":
        t_vmax = st.get("ens_temp_vmax", 6.0) if is_ens else st.get("det_temp_vmax", 10.0)
        t_label = "Mean 2m Temp Change Run-over-Run (°F | Blue = Colder, Red = Hotter)"
    else:
        t_vmax = 3.5 if is_ens else 6.0
        t_label = "Mean 2m Temp Change Run-over-Run (°C | Blue = Colder, Red = Hotter)"

    is_ec = model in ("ecmwf", "ecmwf_ens")
    b3_new_end = 348 if is_ec else 360
    batches = [
        ("Days 1-5", 0, 120, 12, 132),
        ("Days 6-10", 120, 240, 132, 252),
        ("Days 11-14.5" if is_ec else "Days 11-15", 240, b3_new_end, 252, b3_new_end + 12),
    ]

    scope_tag = "US & SA Soy" if "US_Corn_Soy" in active_regions else "SA Soy"

    for label, n_start, n_end, p_start, p_end in batches:
        gefs_prod = "atmos.25" if (model == "gefs" and p_end <= 240) else "atmos.5"

        required_new_steps = list(range(n_start + 6, n_end + 1, 6))
        wait_for_batch(
            run_dt,
            model,
            required_new_steps,
            st["poll_interval_seconds"],
            st["max_wait_minutes"],
            gefs_product=gefs_prod,
        )

        print(f"  -> Downloading & computing {label} precipitation and 2m temperature deltas...", flush=True)
        new_p_mm = get_window_precip_mm(run_dt, model, n_start, n_end, gefs_product=gefs_prod)
        prev_p_mm = get_window_precip_mm(prev_dt, model, p_start, p_end, gefs_product=gefs_prod)
        if p_unit == "in":
            new_p_disp = new_p_mm / 25.4
            delta_p = (new_p_mm - prev_p_mm) / 25.4
        else:
            new_p_disp = new_p_mm
            delta_p = new_p_mm - prev_p_mm

        new_t_k = get_window_mean_t2m_k(run_dt, model, n_start, n_end, gefs_product=gefs_prod)
        prev_t_k = get_window_mean_t2m_k(prev_dt, model, p_start, p_end, gefs_product=gefs_prod)
        if t_unit == "F":
            new_t_disp = (new_t_k - 273.15) * 1.8 + 32.0
            delta_t = (new_t_k - prev_t_k) * 1.8
        else:
            new_t_disp = new_t_k - 273.15
            delta_t = new_t_k - prev_t_k

        valid_start = run_dt + timedelta(hours=n_start)
        valid_end = run_dt + timedelta(hours=n_end)
        valid_str = f"{valid_start:%b %d %Hz} to {valid_end:%b %d %Hz}"

        grid_note = f" ({'0.25°' if gefs_prod == 'atmos.25' else '0.50°'})" if model == "gefs" else ""
        model_disp = f"{MODEL_META[model]['label']}{grid_note}"
        sub_header = f"{model_disp} ({run_dt:%m/%d %Hz} vs {prev_dt:%m/%d %Hz})  |  Valid: {valid_str}"

        images = {}
        table_html_by_region = {}
        for reg_key in active_regions:
            images[f"{reg_key}_precip"] = render_delta_map(
                delta_p,
                reg_key,
                f"{label} Precipitation Change (Run-over-Run)",
                sub_header,
                CMAP_PRECIP,
                p_vmax,
                p_label,
            )
            images[f"{reg_key}_temp"] = render_delta_map(
                delta_t,
                reg_key,
                f"{label} Mean 2m Temperature Change (Run-over-Run)",
                sub_header,
                CMAP_TEMP,
                t_vmax,
                t_label,
            )
            reg_stats = compute_region_table_stats(
                reg_key, new_p_disp, delta_p, new_t_disp, delta_t, cfg
            )
            table_html_by_region[reg_key] = build_region_table_html(reg_stats, p_unit, t_unit)

        short_tag = model.upper().replace("_", "-")
        subject = f"[{short_tag} {run_dt:%Hz} Δ] {label} {scope_tag} Weather ({run_dt:%b %d})"
        send_batch_email(
            cfg,
            subject,
            model_disp,
            label,
            valid_str,
            active_regions,
            images,
            table_html_by_region,
        )
        shutil.rmtree(HERBIE_SCRATCH, ignore_errors=True)
        os.makedirs(HERBIE_SCRATCH, exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gfs", "gefs", "ecmwf", "ecmwf_ens"], required=True)
    parser.add_argument("--date", help="YYYY-MM-DD (UTC), defaults to current UTC date")
    parser.add_argument("--cycle", choices=["00", "12"], required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    date_str = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    init_time = datetime.strptime(f"{date_str} {args.cycle}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
    run_cycle(args.model, init_time, config)