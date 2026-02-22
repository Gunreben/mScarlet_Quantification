import tifffile
import numpy as np
import os

img_dir = r"c:\Users\logun\OneDrive\Dokumente\mScarlet_quantification\images"

files = [
    ("d1", "CB_Exp001_20260204_HIO_cloneA1_doxy_d1_10x_air_TD_80_594_50_2_MAXIP.tif"),
    ("d3", "CB_Exp012_20260206_HIO_cloneA1_doxy_d3_10x_air_TD_80_594_50_2_MAXIP.tif"),
    ("d6", "CB_Exp012_20260209_HIO_cloneA1_doxy_d6_10x_air_TD_80_594_50_2_MAXIP.tif"),
    ("d8", "CB_Exp012_20260211_HIO_cloneA1_doxy_d8_10x_air_TD_80_594_50_2-MAXIP.tif"),
]

for label, fname in files:
    img = tifffile.imread(os.path.join(img_dir, fname))
    red = img[:, :, 0].flatten()
    print(f"=== {label} ===")
    total = len(red)
    print(f"Total pixels: {total}")

    vals, counts = np.unique(red, return_counts=True)
    print("Value distribution (top 20 most common):")
    order = np.argsort(-counts)
    cumulative = 0
    for i in order[:20]:
        pct = counts[i] / total * 100
        cumulative += pct
        print(f"  value={vals[i]:3d}: {counts[i]:>8d} pixels ({pct:5.2f}%)  cumulative: {cumulative:.1f}%")

    print(f"Percentiles: p50={np.percentile(red, 50):.0f}, p75={np.percentile(red, 75):.0f}, "
          f"p90={np.percentile(red, 90):.0f}, p95={np.percentile(red, 95):.0f}, "
          f"p99={np.percentile(red, 99):.0f}, p99.5={np.percentile(red, 99.5):.0f}")
    print()
