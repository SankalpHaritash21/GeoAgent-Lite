"""Download one low-cloud Sentinel-2 L2A scene (small area around Pilani)
from Microsoft Planetary Computer and save it as a local GeoTIFF."""
import json
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BBOX = [75.55, 28.32, 75.65, 28.42]      # lon_min, lat_min, lon_max, lat_max (~10 x 10 km)
DATES = "2026-10-01/2026-11-30"          # post-monsoon: usually clear skies in Rajasthan
MAX_CLOUD = 10                           # percent
BANDS = ["B03", "B04", "B08", "SCL"]     # green, red, near-infrared, scene classification
OUT_DIR = Path("data")
SCENE_ID = "S2C_MSIL2A_20261003T053651_R005_T43REM_20261003T101308"  # set to None to search again


def find_best_item():
    """Return the pinned scene if SCENE_ID is set; otherwise the least-cloudy match."""
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    if SCENE_ID:
        return catalog.get_collection("sentinel-2-l2a").get_item(SCENE_ID)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=BBOX,
        datetime=DATES,
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
    )
    items = list(search.items())
    if not items:
        raise SystemExit("No scene found. Widen DATES or raise MAX_CLOUD.")
    return min(items, key=lambda it: it.properties["eo:cloud_cover"])


def read_band(href, out_shape=None):
    """Read only our small box from a remote band file.
    If out_shape is given, resample to that shape (used for 20 m bands)."""
    with rasterio.open(href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *BBOX)
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        if out_shape is None:
            data = src.read(1, window=window)
        else:
            data = src.read(1, window=window, out_shape=out_shape,
                            resampling=Resampling.nearest)
        return data, src.window_transform(window), src.crs


def main():
    item = find_best_item()
    cloud = item.properties["eo:cloud_cover"]
    print(f"Scene: {item.id} | date: {item.datetime.date()} | cloud: {cloud:.1f}%")

    # Red band (10 m) defines the grid; every other band is matched to its shape.
    red, transform, crs = read_band(item.assets["B04"].href)
    arrays = {"B04": red}
    for band in ["B03", "B08", "SCL"]:
        arrays[band], _, _ = read_band(item.assets[band].href, out_shape=red.shape)

    OUT_DIR.mkdir(exist_ok=True)
    stack = np.stack([arrays[b] for b in BANDS]).astype("uint16")
    profile = {
        "driver": "GTiff", "height": red.shape[0], "width": red.shape[1],
        "count": len(BANDS), "dtype": "uint16", "crs": crs,
        "transform": transform, "compress": "deflate",
    }
    with rasterio.open(OUT_DIR / "scene.tif", "w", **profile) as dst:
        dst.write(stack)
        for i, name in enumerate(BANDS, start=1):
            dst.set_band_description(i, name)

    meta = {
        "id": item.id,
        "date": str(item.datetime.date()),
        "cloud_cover": cloud,
        "processing_baseline": item.properties.get("s2:processing_baseline"),
        "bbox": BBOX,
        "bands": BANDS,
    }
    (OUT_DIR / "scene.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved data/scene.tif  shape={stack.shape}  (bands, height, width)")


if __name__ == "__main__":
    main()