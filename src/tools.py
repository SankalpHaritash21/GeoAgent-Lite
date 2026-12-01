"""Analysis tools the agent can call. Each returns a small JSON-friendly dict.
By default they read the Pilani scene in data/; set_scene() switches to one of the
scenes downloaded by download_scenes.py (data/scenes/<name>/)."""
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # save images without opening a window
import matplotlib.pyplot as plt
import numpy as np
import rasterio

DATA = Path("data")
OUT = Path("outputs")

SCL_CLASSES = {
    0: "no_data", 1: "saturated_or_defective", 2: "dark_or_shadowed_area",
    3: "cloud_shadow", 4: "vegetation", 5: "not_vegetated", 6: "water",
    7: "unclassified", 8: "cloud_medium_probability", 9: "cloud_high_probability",
    10: "thin_cirrus", 11: "snow_or_ice",
}
INVALID = [0, 1, 3, 8, 9, 10]            # excluded from index statistics

_scene = {"dir": DATA, "name": None}     # which scene the tools read


def set_scene(name=None):
    """Use data/scenes/<name>/ for all tools (None = the default Pilani scene in data/)."""
    _scene["dir"] = DATA if name is None else DATA / "scenes" / name
    _scene["name"] = name
    _load.cache_clear()


def current_place():
    """Human-readable place name of the current scene (used in the agent's prompt)."""
    return _load()[0].get("place", "Pilani")


@lru_cache(maxsize=1)
def _load():
    """Read the scene once and convert raw numbers to surface reflectance (0-1)."""
    folder = _scene["dir"]
    meta = json.loads((folder / "scene.json").read_text())
    with rasterio.open(folder / "scene.tif") as src:
        raw = src.read()
        res = src.res
    baseline = float(meta.get("processing_baseline") or 0)
    offset = 1000 if baseline >= 4.0 else 0      # newer Sentinel-2 data adds +1000
    refl = {
        name: (raw[i].astype("float32") - offset) / 10000
        for i, name in enumerate(meta["bands"]) if name != "SCL"
    }
    scl = raw[meta["bands"].index("SCL")]
    return meta, refl, scl, res


def scene_info() -> dict:
    """Get basic facts about the loaded Sentinel-2 scene: place, date, ID, size and resolution.
    Note: tile_cloud_cover_percent is the catalog value for the whole ~110 km satellite tile,
    not for this area; use land_cover_summary for cloud in this area.

    Returns:
        A dictionary describing the scene.
    """
    meta, _, scl, res = _load()
    h, w = scl.shape
    return {
        "place": meta.get("place", "Pilani"),
        "scene_id": meta["id"],
        "date": meta["date"],
        "tile_cloud_cover_percent": round(meta["cloud_cover"], 2),
        "pixels": f"{w} x {h}",
        "pixel_size_m": res[0],
        "width_km": round(w * res[0] / 1000, 1),
        "height_km": round(h * res[1] / 1000, 1),
        "area_km2": round(h * w * res[0] * res[1] / 1e6, 1),
        "bbox_lon_lat": meta["bbox"],
    }


def land_cover_summary() -> dict:
    """Get the percentage of the area in each surface class (vegetation, bare soil,
    water, cloud, shadow) from Sentinel-2's Scene Classification Layer.

    Returns:
        Percent of pixels per class and the total cloud percent of this area.
    """
    _, _, scl, _ = _load()
    values, counts = np.unique(scl, return_counts=True)
    pct = {
        SCL_CLASSES.get(int(v), str(v)): round(100 * c / scl.size, 2)
        for v, c in zip(values, counts)
    }
    cloud = sum(pct.get(SCL_CLASSES[k], 0) for k in (8, 9, 10))
    return {"class_percent": pct, "total_cloud_percent": round(cloud, 2)}


def compute_index(index: str) -> dict:
    """Compute a spectral index over the scene, save a colour map, and return statistics.

    Args:
        index: Which index to compute: 'ndvi' (vegetation) or 'ndwi' (surface water).

    Returns:
        Statistics over valid (cloud-free) pixels and the path of the saved map.
    """
    index = index.lower().strip()
    meta, refl, scl, _ = _load()
    if index == "ndvi":
        a, b = refl["B08"], refl["B04"]          # (NIR - Red) / (NIR + Red)
        threshold, cmap = 0.3, "RdYlGn"
    elif index == "ndwi":
        a, b = refl["B03"], refl["B08"]          # (Green - NIR) / (Green + NIR)
        threshold, cmap = 0.0, "BrBG"
    else:
        return {"error": f"Unknown index '{index}'. Use 'ndvi' or 'ndwi'."}

    with np.errstate(divide="ignore", invalid="ignore"):
        values = (a - b) / (a + b)
    valid = ~np.isin(scl, INVALID) & np.isfinite(values)
    v = values[valid]
    if v.size == 0:
        return {"error": "No valid (cloud-free) pixels in this scene."}

    folder = OUT if _scene["name"] is None else OUT / "scenes" / _scene["name"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index}.png"
    plt.figure(figsize=(7, 7))
    plt.imshow(np.where(valid, values, np.nan), cmap=cmap, vmin=-1, vmax=1)
    plt.colorbar(label=index.upper(), shrink=0.8)
    plt.title(f"{index.upper()} - {meta.get('place', 'Pilani')} area")
    plt.axis("off")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()

    median = float(np.median(v))
    pct = 100 * float((v > threshold).mean())
    return {
        "index": index,
        "valid_pixel_percent": round(100 * float(valid.mean()), 2),
        "mean": round(float(v.mean()), 3),
        "median": round(median, 3),
        "p10": round(float(np.percentile(v, 10)), 3),
        "p90": round(float(np.percentile(v, 90)), 3),
        "threshold": threshold,
        "percent_above_threshold": round(pct, 2),
        "summary": f"{index.upper()} median {median:.3f}; {pct:.2f}% of valid pixels are above {threshold}.",
        "map_file": str(path),
    }


if __name__ == "__main__":                       # quick self-test without the agent
    import sys
    set_scene(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(scene_info(), indent=2))
    print(json.dumps(land_cover_summary(), indent=2))
    print(json.dumps(compute_index("ndvi"), indent=2))
    print(json.dumps(compute_index("ndwi"), indent=2))