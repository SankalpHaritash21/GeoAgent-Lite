"""Download one Sentinel-2 L2A scene per site and season (sites in eval/scenes.json).
Chosen scene IDs are saved in eval/scenes.lock.json, so a later run downloads exactly
the same scenes. Usage:
    python src/download_scenes.py                 # all sites and seasons
    python src/download_scenes.py jaipur_dry      # only the named scene(s)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

CONFIG = Path("eval/scenes.json")
LOCK = Path("eval/scenes.lock.json")
OUT_ROOT = Path("data/scenes")
OVERVIEW = Path("outputs/scenes_overview.png")
BANDS = ["B03", "B04", "B08", "SCL"]
CLOUD_CLASSES = [8, 9, 10]               # SCL: cloud medium, cloud high, thin cirrus
MAX_CANDIDATES = 25                      # how many catalog scenes to check per site/season


def bbox_for(site, size):
    """Square box (lon_min, lat_min, lon_max, lat_max) of `size` degrees around a site."""
    h = size / 2
    return [round(site["lon"] - h, 4), round(site["lat"] - h, 4),
            round(site["lon"] + h, 4), round(site["lat"] + h, 4)]


def read_band(href, bbox, out_shape=None):
    """Read only the box from a remote band file (resampled to out_shape if given)."""
    with rasterio.open(href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        if out_shape is None:
            data = src.read(1, window=window, boundless=True, fill_value=0)
        else:
            data = src.read(1, window=window, out_shape=out_shape,
                            resampling=Resampling.nearest, boundless=True, fill_value=0)
        return data, src.window_transform(window), src.crs


def window_stats(item, bbox):
    """Cloud % and no-data % inside OUR box (the catalog value is for the whole tile)."""
    scl, _, _ = read_band(item.assets["SCL"].href, bbox)
    cloud = 100 * float(np.isin(scl, CLOUD_CLASSES).mean())
    nodata = 100 * float((scl == 0).mean())
    return cloud, nodata


def choose(catalog, bbox, season):
    """Pick a scene whose cloud inside the box is in the season's allowed range."""
    items = list(catalog.search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=season["dates"],
        query={"eo:cloud_cover": {"lt": season["max_tile_cloud"]}},
    ).items())
    items.sort(key=lambda it: abs(it.properties["eo:cloud_cover"] - season["target_cloud"]))
    for item in items[:MAX_CANDIDATES]:
        cloud, nodata = window_stats(item, bbox)
        print(f"   candidate {item.datetime.date()}  tile cloud {item.properties['eo:cloud_cover']:5.1f}%"
              f"  box cloud {cloud:5.1f}%  no-data {nodata:4.1f}%")
        if nodata <= 1 and season["min_window_cloud"] <= cloud <= season["max_window_cloud"]:
            return item, cloud
    return None, None


def quicklook(stack, path):
    """False-colour image (NIR, red, green): vegetation red, water dark, cloud white."""
    rgb = np.stack([stack[2], stack[1], stack[0]], axis=-1).astype("float32")
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0, 1)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    plt.imsave(path, rgb)
    return rgb


def save(item, bbox, out, site, season_name, box_cloud):
    """Download the 4 bands for the box and write scene.tif, scene.json, quicklook.png."""
    red, transform, crs = read_band(item.assets["B04"].href, bbox)
    arrays = {"B04": red}
    for band in ["B03", "B08", "SCL"]:
        arrays[band], _, _ = read_band(item.assets[band].href, bbox, out_shape=red.shape)
    stack = np.stack([arrays[b] for b in BANDS]).astype("uint16")

    out.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": red.shape[0], "width": red.shape[1],
               "count": len(BANDS), "dtype": "uint16", "crs": crs,
               "transform": transform, "compress": "deflate"}
    with rasterio.open(out / "scene.tif", "w", **profile) as dst:
        dst.write(stack)
        for i, name in enumerate(BANDS, start=1):
            dst.set_band_description(i, name)

    meta = {
        "id": item.id,
        "place": site["place"],
        "season": season_name,
        "date": str(item.datetime.date()),
        "cloud_cover": item.properties["eo:cloud_cover"],
        "box_cloud_percent": round(box_cloud, 2),
        "processing_baseline": item.properties.get("s2:processing_baseline"),
        "bbox": bbox,
        "bands": BANDS,
    }
    (out / "scene.json").write_text(json.dumps(meta, indent=2))
    quicklook(stack, out / "quicklook.png")
    print(f"   saved {out}  {item.datetime.date()}  box cloud {box_cloud:.1f}%  shape {stack.shape}")


def overview():
    """One image with every downloaded scene, to check locations and clouds by eye."""
    folders = sorted(p for p in OUT_ROOT.glob("*") if (p / "quicklook.png").exists())
    if not folders:
        return
    cols = 4
    rows = -(-len(folders) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, folder in zip(np.ravel(axes), folders):
        meta = json.loads((folder / "scene.json").read_text())
        ax.imshow(plt.imread(folder / "quicklook.png"))
        ax.set_title(f"{folder.name}\n{meta['date']}  cloud {meta['box_cloud_percent']}%", fontsize=9)
    OVERVIEW.parent.mkdir(exist_ok=True)
    fig.savefig(OVERVIEW, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"\nOverview: {OVERVIEW}")


def main():
    cfg = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    only = set(sys.argv[1:])
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    for site in cfg["sites"]:
        bbox = bbox_for(site, cfg["bbox_size_deg"])
        for season_name, season in cfg["seasons"].items():
            name = f"{site['name']}_{season_name}"
            if only and name not in only:
                continue
            out = OUT_ROOT / name
            if name in lock and (out / "scene.tif").exists():
                print(f"{name}: already downloaded")
                continue
            print(f"{name}:")
            try:
                if name in lock:                     # reproduce the locked scene
                    item = catalog.get_collection("sentinel-2-l2a").get_item(lock[name])
                    cloud, _ = window_stats(item, bbox)
                else:
                    item, cloud = choose(catalog, bbox, season)
                    if item is None:
                        print("   no suitable scene found, skipped")
                        continue
                save(item, bbox, out, site, season_name, cloud)
            except Exception as e:                   # network hiccup: skip, rerun later
                print(f"   FAILED: {e}")
                continue
            lock[name] = item.id
            LOCK.write_text(json.dumps(lock, indent=2))

    overview()


if __name__ == "__main__":
    main()