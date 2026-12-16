"""
Sources and Sinks: Modeling Coral Larval Connectivity in a Novel Ecosystem

"""

import argparse
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import Transformer
from shapely.geometry import LineString

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from parcels import (AdvectionRK4, DiffusionUniformKh, StatusCode, FieldSet,  # noqa: E402
                     JITParticle, ParcelsRandom, ParticleSet, Variable)

# ---- 1. Your drawn layers 
EXISTING_REEFS_FILE = "data/haapiti_existing_reefs.gpkg"
NEW_REEFS_FILE = "data/haapiti_new_reefs_check.gpkg"
COVER_COL = "cover"                     # live coral cover per polygon 
COVER_IS_PERCENT = False                
EXISTING_DEFAULT_COVER = 0.30           # used where an existing polygon has no cover value (fraction)
NEW_DEFAULT_COVER = 0.20                # used where a new-reef polygon has no cover value (fraction); note not used
EXISTING_COVER_MULTIPLIER = 1.0         # scenario knob: 0.5 = existing reef loses half its coral; note not used

# ---- 2. Release grid
RELEASE_SPACING_M = 20                  # spacing of release points inside polygons
METRIC_CRS = "EPSG:32707"               # metric 
DROP_EXISTING_INSIDE_NEW = True         # new-reef polygons override existing polygons 

# ---- 3. Study domain: larvae leaving this box are removed to reduce compute needed
DOMAIN_BUFFER_KM = 30                   

# ---- 4. Spawning, biology and run settings
SPAWN_DATES = [datetime(2019, 6, 20), datetime(2019, 7, 19)]   # spawning dates
N_PER_POINT = 50                        # larvae per release point per spawning event
PRECOMPETENCY_DAYS = 3.0                # earliest settlement age 
PLD_DAYS = 14                           # latest settlement age 
DT = timedelta(minutes=5)               # integration time step 
OUTPUT_DT = timedelta(hours=1)          # output interval 
KH = 1.0                                # horizontal diffusivity, m^2/s
EXISTING_DEPTH_M = 5.0                  
NEW_DEPTH_M = 5.0                       
MAX_PARTICLES_PER_RUN = 500_000
BATCH = 20_000
SEED = 1234

# ---- 5. Ocean currents
FIELDSET_MODE = "idealized"             
CURRENT_FILES = "data/currents/*.nc"    
U_NAME, V_NAME = "uo", "vo"
LON_NAME, LAT_NAME, TIME_NAME = "longitude", "latitude", "time"
DEPTH_NAME = None                       # no depth
MITGCM_DIR = "data/mitgcm"
MITGCM_VARS = {"U": "UVEL", "V": "VVEL"}
MITGCM_DIMS = {"lon": "XG", "lat": "YG", "time": "time"}

# ---- 5b. Currents (idealized)
ISLAND_CENTER = (-149.83, -17.54)       # (lon, lat) of the island centre
ISLAND_RADIUS_KM = 7.0                  # no flow inside the island
                                        # below are optimizing fields for currents, but not used since currents are idealized; this information wasn't available. rather than guess, I chose not to include them at all
RAMP_KM = 2.0                           
DECAY_KM = 25.0                         
V_TANGENTIAL = 0.10                     
V_RADIAL = 0.0                          
TIDE_FRACTION = 0.0                     
TIDE_PERIOD_H = 12.42                   
IDEAL_RES_DEG = 0.005                   

OUTPUT_ROOT = Path("output_haapiti")

# =============================================================================
RUN_DIR = OUTPUT_ROOT / "full"
DOMAIN = None                           
ParcelsRandom.seed(SEED)


# -----------------------------------------------------------------------------
# Particle class and kernels
# -----------------------------------------------------------------------------
class Larva(JITParticle):
    src = Variable("src", dtype=np.int32, initial=0)          
    age = Variable("age", dtype=np.float32, initial=0.0)      


def AgeLarva(particle, fieldset, time):
    particle.age += particle.dt / 86400.0


def DeleteOutsideDomain(particle, fieldset, time):
    """Delete particles that leave the user-defined study domain."""
    if (
        particle.lon < fieldset.dom_lon_min
        or particle.lon > fieldset.dom_lon_max
        or particle.lat < fieldset.dom_lat_min
        or particle.lat > fieldset.dom_lat_max
    ):
        particle.delete()    
# -----------------------------------------------------------------------------
# Ocean currents
# -----------------------------------------------------------------------------
def build_idealized_fieldset():
    """
    custom currents: flow circulating around the island (counterclockwise when
    V_TANGENTIAL > 0) Zero inside
    ISLAND_RADIUS_KM so larvae are not pushed through the island.
    """
    lon0, lat0 = ISLAND_CENTER
    if DOMAIN:
        lon_lo, lon_hi = DOMAIN["lon"]
        lat_lo, lat_hi = DOMAIN["lat"]
    else:
        lon_lo, lon_hi, lat_lo, lat_hi = lon0 - 0.7, lon0 + 0.7, lat0 - 0.7, lat0 + 0.7
    pad = 0.05
    lon = np.arange(lon_lo - pad, lon_hi + pad, IDEAL_RES_DEG)
    lat = np.arange(lat_lo - pad, lat_hi + pad, IDEAL_RES_DEG)
    LON, LAT = np.meshgrid(lon, lat)

    dx = (LON - lon0) * 111_320.0 * np.cos(np.radians(lat0))       # metres east of centre
    dy = (LAT - lat0) * 110_574.0                                  # metres north of centre
    rm = np.maximum(np.hypot(dx, dy), 1.0)                         
    r_km = rm / 1000.0

    ramp = np.clip((r_km - ISLAND_RADIUS_KM) / RAMP_KM, 0.0, 1.0)
    if DECAY_KM is None:
        decay = 1.0
    else:
        decay = np.exp(-np.maximum(r_km - ISLAND_RADIUS_KM - RAMP_KM, 0.0) / DECAY_KM)
    shape = ramp * decay

    # counterclockwise = (-dy, dx) / r  (east, north )
    u = shape * (-V_TANGENTIAL * dy / rm + V_RADIAL * dx / rm)
    v = shape * (V_TANGENTIAL * dx / rm + V_RADIAL * dy / rm)

    t0 = np.datetime64(min(SPAWN_DATES)).astype("datetime64[s]") - np.timedelta64(1, "D")
    t1 = np.datetime64(max(SPAWN_DATES)).astype("datetime64[s]") + np.timedelta64(int(PLD_DAYS) + 2, "D")
    if TIDE_FRACTION > 0:
        times = np.arange(t0, t1, np.timedelta64(1, "h"))
        hours = (times - t0) / np.timedelta64(1, "h")
        mod = 1.0 + TIDE_FRACTION * np.sin(2 * np.pi * hours / TIDE_PERIOD_H)
    else:
        times = np.array([t0, t1])
        mod = np.ones(2)
    U = (mod[:, None, None] * u[None]).astype(np.float32)
    V = (mod[:, None, None] * v[None]).astype(np.float32)
    print(f"Idealised currents: {len(lon)}x{len(lat)} grid, {len(times)} time steps, "
          f"tangential {V_TANGENTIAL} m/s ({'counterclockwise' if V_TANGENTIAL > 0 else 'clockwise'}), "
          f"radial {V_RADIAL} m/s")
    return FieldSet.from_data({"U": U, "V": V}, {"lon": lon, "lat": lat, "time": times}, mesh="spherical")


def build_fieldset():
    if FIELDSET_MODE == "idealized":
        fs = build_idealized_fieldset()
    elif FIELDSET_MODE == "mitgcm":
        d = Path(MITGCM_DIR)
        grid = str(d / "grid.nc")
        filenames = {
            "U": {"lon": grid, "lat": grid, "data": sorted(str(p) for p in d.glob("U_*.nc"))},
            "V": {"lon": grid, "lat": grid, "data": sorted(str(p) for p in d.glob("V_*.nc"))},
        }
        fs = FieldSet.from_mitgcm(filenames, MITGCM_VARS, {"U": MITGCM_DIMS, "V": MITGCM_DIMS},
                                  mesh="spherical")
    else:
        dims = {"lon": LON_NAME, "lat": LAT_NAME, "time": TIME_NAME}
        if DEPTH_NAME:
            dims["depth"] = DEPTH_NAME
        fs = FieldSet.from_netcdf({"U": CURRENT_FILES, "V": CURRENT_FILES},
                                  {"U": U_NAME, "V": V_NAME}, dims, mesh="spherical")
    fs.add_constant_field("Kh_zonal", KH, mesh="spherical")
    fs.add_constant_field("Kh_meridional", KH, mesh="spherical")
    lo, hi = (DOMAIN["lon"], DOMAIN["lat"]) if DOMAIN else ((-180.0, 180.0), (-90.0, 90.0))
    fs.add_constant("dom_lon_min", float(lo[0])); fs.add_constant("dom_lon_max", float(lo[1]))
    fs.add_constant("dom_lat_min", float(hi[0])); fs.add_constant("dom_lat_max", float(hi[1]))
    return fs


# -----------------------------------------------------------------------------
# polygons -> release points
# -----------------------------------------------------------------------------
def load_layer(path, group):
    g = gpd.read_file(path)
    if "zone_id" not in g.columns:
        raise ValueError(f"{path} needs a text field called 'zone_id'")
    if g["zone_id"].isna().any():
        raise ValueError(f"{path}: some polygons have an empty zone_id; name every polygon")
    keep = ["zone_id", COVER_COL] if COVER_COL in g.columns else ["zone_id"]
    return g[keep + ["geometry"]].assign(group=group)


def polygon_points(gdf, default_cover, multiplier=1.0, exclude=None):
    """Regular grid of release points inside each polygon, weighted by cover x area."""
    g = gdf.to_crs(METRIC_CRS)
    g["geometry"] = g.geometry.make_valid()
    to_ll = Transformer.from_crs(METRIC_CRS, "EPSG:4326", always_xy=True)
    sp, frames = RELEASE_SPACING_M, []
    for _, row in g.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        cover = default_cover
        if COVER_COL in g.columns and pd.notna(row[COVER_COL]):
            cover = float(row[COVER_COL]) / (100.0 if COVER_IS_PERCENT else 1.0)
        cover = float(np.clip(cover * multiplier, 0.0, 1.0))

        minx, miny, maxx, maxy = geom.bounds
        xx, yy = np.meshgrid(np.arange(minx + sp / 2, maxx, sp), np.arange(miny + sp / 2, maxy, sp))
        x, y = xx.ravel(), yy.ravel()
        inside = shapely.contains_xy(geom, x, y)
        x, y = x[inside], y[inside]
        n0 = len(x)
        if n0 == 0:                                        
            p = geom.representative_point()
            x, y, n0 = np.array([p.x]), np.array([p.y]), 1
        if exclude is not None:
            keep = ~shapely.contains_xy(exclude, x, y)
            x, y = x[keep], y[keep]
        if len(x) == 0:
            continue
        eff_area = geom.area * len(x) / n0                 
        lon, lat = to_ll.transform(x, y)
        frames.append(pd.DataFrame({"lon": lon, "lat": lat, "weight": cover * eff_area / len(x),
                                    "source_zone": row["zone_id"]}))
    return pd.concat(frames, ignore_index=True)


def build_inputs():
    ex = load_layer(EXISTING_REEFS_FILE, "existing").to_crs("EPSG:4326")
    nw = load_layer(NEW_REEFS_FILE, "new").to_crs("EPSG:4326")
    clash = set(ex.zone_id) & set(nw.zone_id)
    if clash:
        raise ValueError(f"These zone names appear in both layers, make them unique: {sorted(clash)}")

    exclude = None
    if DROP_EXISTING_INSIDE_NEW:
        exclude = shapely.union_all(np.asarray(nw.to_crs(METRIC_CRS).geometry.make_valid().values))

    pe = polygon_points(ex, EXISTING_DEFAULT_COVER, EXISTING_COVER_MULTIPLIER, exclude)
    pe["group"], pe["depth"] = "existing", EXISTING_DEPTH_M
    pn = polygon_points(nw, NEW_DEFAULT_COVER)
    pn["group"], pn["depth"] = "new", NEW_DEPTH_M
    points = pd.concat([pe, pn], ignore_index=True)
    points["pid"] = np.arange(len(points), dtype=np.int32)

    sinks = gpd.GeoDataFrame(pd.concat([ex[["zone_id", "group", "geometry"]],
                                        nw[["zone_id", "group", "geometry"]]], ignore_index=True),
                             crs="EPSG:4326")
    print(points.groupby("group").agg(points=("pid", "size"), production=("weight", "sum")))

    global DOMAIN
    if DOMAIN_BUFFER_KM is not None:
        x0, y0, x1, y1 = sinks.total_bounds
        dlat = DOMAIN_BUFFER_KM / 111.0
        dlon = DOMAIN_BUFFER_KM / (111.0 * np.cos(np.radians((y0 + y1) / 2)))
        DOMAIN = {"lon": (x0 - dlon, x1 + dlon), "lat": (y0 - dlat, y1 + dlat)}
    return points, sinks


# -----------------------------------------------------------------------------
# Parcels run
# -----------------------------------------------------------------------------
def run_all(fieldset, points):
    lon = np.repeat(points.lon.values, N_PER_POINT)
    lat = np.repeat(points.lat.values, N_PER_POINT)
    dep = np.repeat(points.depth.values, N_PER_POINT)
    pid = np.repeat(points.pid.values, N_PER_POINT).astype(np.int32)
    outputs = []
    for date in SPAWN_DATES:
        for i, s in enumerate(range(0, len(lon), MAX_PARTICLES_PER_RUN)):
            sl = slice(s, s + MAX_PARTICLES_PER_RUN)
            tag = f"{date:%Y%m%d}_part{i}"
            print("Running", tag)
            out = RUN_DIR / f"run_{tag}.zarr"
            if out.exists():
                shutil.rmtree(out)
            pset = ParticleSet(
                fieldset=fieldset, pclass=Larva, lon=lon[sl], lat=lat[sl], depth=dep[sl],
                time=np.full(len(lon[sl]), np.datetime64(date)), src=pid[sl])
        pset.execute(
    [
        AgeLarva,
        AdvectionRK4,
        DiffusionUniformKh,
        DeleteOutsideDomain,
    ],
            runtime=timedelta(days=PLD_DAYS),
            dt=DT,
            output_file=pset.ParticleFile(name=str(out), outputdt=OUTPUT_DT),
        )

        outputs.append(out)

    return outputs

# -----------------------------------------------------------------------------
# Which larvae reached which zone while competent?
# -----------------------------------------------------------------------------
def count_hits(zarr_files, sinks):
    parts = []
    for f in zarr_files:
        ds = xr.open_zarr(f)
        for i in range(0, ds.sizes["trajectory"], BATCH):
            sub = ds.isel(trajectory=slice(i, i + BATCH))
            lon, lat, age = sub["lon"].values, sub["lat"].values, sub["age"].values
            src = np.nanmax(sub["src"].values, axis=1).astype(np.int64)
            ok = np.isfinite(lon) & np.isfinite(lat) & (age >= PRECOMPETENCY_DAYS) & (age <= PLD_DAYS)
            ti, oi = np.nonzero(ok)
            if len(ti) == 0:
                continue
            pts = gpd.GeoDataFrame({"traj": ti}, geometry=gpd.points_from_xy(lon[ti, oi], lat[ti, oi]),
                                   crs="EPSG:4326")
            hit = gpd.sjoin(pts, sinks[["zone_id", "geometry"]], how="inner", predicate="within")
            hit = hit[["traj", "zone_id"]].drop_duplicates()        # each larva counts once per zone
            hit["pid"] = src[hit["traj"].values]
            parts.append(hit.groupby(["pid", "zone_id"]).size().rename("n_hits").reset_index())
    if not parts:
        raise RuntimeError("No larvae reached any zone. Check polygons, CRS, depths, currents and PLD.")
    return pd.concat(parts).groupby(["pid", "zone_id"], as_index=False)["n_hits"].sum()


# -----------------------------------------------------------------------------
# Outflow, inflow, impact
# -----------------------------------------------------------------------------
def analyse(points, hits):
    n_total = N_PER_POINT * len(SPAWN_DATES)
    h = hits.merge(points[["pid", "weight", "source_zone"]], on="pid")
    h["delivered"] = h["weight"] * h["n_hits"] / n_total       # larvae delivered, in production units

    new_zones = sorted(points.loc[points.group == "new", "source_zone"].unique())
    flow = h.pivot_table(index="source_zone", columns="zone_id", values="delivered",
                         aggfunc="sum", fill_value=0.0)
    flow = flow.reindex(index=sorted(set(flow.index) | set(new_zones)),
                        columns=sorted(set(flow.columns) | set(new_zones)), fill_value=0.0)
    production = points.groupby("source_zone")["weight"].sum()
    existing_sources = [z for z in flow.index if z not in new_zones]

    outflow = flow.loc[new_zones].div(production.loc[new_zones], axis=0)          # 1. OUTFLOW
    outflow["not_intercepted"] = 1.0 - outflow.sum(axis=1)

    inflow = flow[new_zones]                                                       # 2. INFLOW
    inflow_share = inflow.div(inflow.sum(axis=0), axis=1)

    sink_existing = [z for z in flow.columns if z not in new_zones]                # 3. IMPACT
    base_prod = points.loc[points.group == "existing", "weight"].sum()
    base = flow.loc[existing_sources, sink_existing].sum(axis=0)
    with_new = flow[sink_existing].sum(axis=0)
    impact = pd.DataFrame({"supply_without_new": base, "supply_with_new": with_new})
    impact["added_by_new_reefs"] = impact.supply_with_new - impact.supply_without_new
    impact["pct_change"] = 100 * impact.added_by_new_reefs / impact.supply_without_new.replace(0, np.nan)
    impact["import_index_without_new"] = impact.supply_without_new / base_prod
    impact["import_index_with_new"] = impact.supply_with_new / base_prod

    flow.to_csv(RUN_DIR / "flow_matrix_source_x_sink.csv")
    outflow.to_csv(RUN_DIR / "1_outflow_from_new_reefs.csv")
    inflow_share.to_csv(RUN_DIR / "2_inflow_sources_to_new_reefs.csv")
    impact.sort_values("pct_change", ascending=False).to_csv(RUN_DIR / "3_impact_on_existing_zones.csv")
    print("\nOUTFLOW: fraction of each new reef's larvae reaching each zone\n", outflow.round(3))
    print("\nINFLOW: share of each new reef's larval supply by source zone\n", inflow_share.round(3))
    print("\nIMPACT on existing zones\n", impact.sort_values("pct_change", ascending=False).round(4))
    return flow, outflow, inflow_share, impact, production


# -----------------------------------------------------------------------------
# Outputs: GeoPackage for QGIS, plus PNG figures
# -----------------------------------------------------------------------------
def export_gis(flow, sinks, production):
    z = sinks.to_crs(METRIC_CRS).dissolve(by="zone_id", aggfunc={"group": "first"})
    cent = z.geometry.centroid.to_crs("EPSG:4326")
    new_names = set(z.index[z["group"] == "new"])
    z["production"] = production.reindex(z.index).fillna(0.0)
    z["received_total"] = flow.sum(axis=0).reindex(z.index).fillna(0.0)
    from_new = flow.loc[[s for s in flow.index if s in new_names]].sum(axis=0)
    z["received_from_new"] = from_new.reindex(z.index).fillna(0.0)
    z["pct_received_from_new"] = 100 * z["received_from_new"] / z["received_total"].replace(0, np.nan)
    z["exported_total"] = flow.sum(axis=1).reindex(z.index).fillna(0.0)
    z["self_retained"] = pd.Series({k: flow.at[k, k] for k in flow.index if k in flow.columns}
                                   ).reindex(z.index).fillna(0.0)

    gpkg = RUN_DIR / "connectivity.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    z.to_crs("EPSG:4326").reset_index().to_file(gpkg, layer="zones", driver="GPKG")

    rows = []
    for s in flow.index:
        for k in flow.columns:
            v = flow.at[s, k]
            if v > 0 and s != k and s in cent.index and k in cent.index:
                rows.append({"source": s, "sink": k, "delivered": v,
                             "frac_of_source": v / production[s] if production.get(s, 0) > 0 else np.nan,
                             "source_group": z.at[s, "group"], "sink_group": z.at[k, "group"],
                             "geometry": LineString([cent[s], cent[k]])})
    if rows:
        gpd.GeoDataFrame(rows, crs="EPSG:4326").to_file(gpkg, layer="flows", driver="GPKG")
    print("Saved GIS layers:", gpkg, "(layers: zones, flows)")
    return z, cent, new_names


def make_figure(outflow, inflow_share, impact):
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    panels = [(outflow.drop(columns="not_intercepted"), "OUTFLOW: new reef -> zone (fraction of larvae)"),
              (inflow_share, "INFLOW: source zone -> new reef (share of supply)")]
    for a, (df, title) in zip(ax[:2], panels):
        if df.empty:
            continue
        im = a.imshow(df.values.astype(float), aspect="auto", cmap="viridis")
        a.set_xticks(range(df.shape[1])); a.set_xticklabels(df.columns, rotation=90, fontsize=7)
        a.set_yticks(range(df.shape[0])); a.set_yticklabels(df.index, fontsize=7)
        a.set_title(title, fontsize=10)
        fig.colorbar(im, ax=a, shrink=0.7)
    top = impact.dropna(subset=["pct_change"]).sort_values("pct_change", ascending=False).head(15)
    ax[2].barh(top.index[::-1], top["pct_change"].values[::-1])
    ax[2].set_title("IMPACT: % change in larval supply to existing zones", fontsize=10)
    ax[2].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(RUN_DIR / "summary.png", dpi=200)


def make_map(flow, z, cent, new_names):
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    z4326 = z.to_crs("EPSG:4326")
    colors = z4326["group"].map({"existing": "#d9d9d9", "new": "#fdae61"})
    modes = [("OUTFLOW from new reefs", "out", "#2c7fb8"), ("INFLOW to new reefs", "in", "#d7301f")]
    for ax, (title, mode, col) in zip(axes, modes):
        z4326.plot(ax=ax, color=colors, edgecolor="black", linewidth=0.6)
        for name, pt in cent.items():
            ax.text(pt.x, pt.y, name, fontsize=7, ha="center", va="center")
        pairs = [(s, k, flow.at[s, k]) for s in flow.index for k in flow.columns
                 if s != k and flow.at[s, k] > 0 and ((mode == "out" and s in new_names)
                                                       or (mode == "in" and k in new_names))]
        vmax = max([v for _, _, v in pairs], default=1.0)
        for s, k, v in pairs:
            ax.annotate("", xy=(cent[k].x, cent[k].y), xytext=(cent[s].x, cent[s].y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.5 + 7 * v / vmax, alpha=0.7,
                                        shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=0.15"))
        ax.set_title(title + "  (arrow width = larvae delivered; orange = new reefs)")
        ax.set_aspect(1 / np.cos(np.radians(z4326.geometry.centroid.y.mean())))
    fig.tight_layout()
    fig.savefig(RUN_DIR / "connectivity_map.png", dpi=200)
    print("Saved figures: summary.png, connectivity_map.png in", RUN_DIR)


# -----------------------------------------------------------------------------
def main():
    global RUN_DIR, N_PER_POINT, SPAWN_DATES, RELEASE_SPACING_M, PLD_DAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="tiny fast run to check the pipeline")
    ap.add_argument("--analyse-only", action="store_true", help="skip Parcels; reuse finished runs")
    args = ap.parse_args()

    if args.test:
        N_PER_POINT, SPAWN_DATES = 2, SPAWN_DATES[:1]
        RELEASE_SPACING_M *= 3
        PLD_DAYS = min(PLD_DAYS, 7)
    RUN_DIR = OUTPUT_ROOT / ("test" if args.test else "full")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    points, sinks = build_inputs()
    points.to_csv(RUN_DIR / "release_points.csv", index=False)

    if args.analyse_only:
        outputs = sorted(RUN_DIR.glob("run_*.zarr"))
        if not outputs:
            raise SystemExit(f"No finished runs found in {RUN_DIR}")
    else:
        outputs = run_all(build_fieldset(), points)

    hits = count_hits(outputs, sinks)
    hits.to_csv(RUN_DIR / "hits_by_point_and_zone.csv", index=False)
    flow, outflow, inflow_share, impact, production = analyse(points, hits)
    z, cent, new_names = export_gis(flow, sinks, production)
    make_figure(outflow, inflow_share, impact)
    make_map(flow, z, cent, new_names)


if __name__ == "__main__":
    main()
