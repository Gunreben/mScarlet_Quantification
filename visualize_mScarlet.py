import os
import re
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

IMG_DIR = os.path.join(os.path.dirname(__file__), "images")
OUT_DIR = os.path.dirname(__file__)

FILENAMES = [
    "CB_Exp001_20260203_HIO_cloneA1_doxy_d0_10x_air_TD_80_594_50_2.tif",
    "CB_Exp001_20260204_HIO_cloneA1_doxy_d1_10x_air_TD_80_594_50_2_MAXIP.tif",
    "CB_Exp012_20260206_HIO_cloneA1_doxy_d3_10x_air_TD_80_594_50_2_MAXIP.tif",
    "CB_Exp012_20260209_HIO_cloneA1_doxy_d6_10x_air_TD_80_594_50_2_MAXIP.tif",
    "CB_Exp012_20260211_HIO_cloneA1_doxy_d8_10x_air_TD_80_594_50_2-MAXIP.tif",
]


def parse_day(filename):
    match = re.search(r"_d(\d+)_", filename)
    return int(match.group(1)) if match else None


def load_images():
    images = []
    days = []
    for fname in FILENAMES:
        path = os.path.join(IMG_DIR, fname)
        img = tifffile.imread(path)
        day = parse_day(fname)
        images.append(img)
        days.append(day)
    return images, days


def extract_fluorescence_channel(img, day):
    """Extract the mScarlet fluorescence signal from the red channel.
    Day 0 is a transmitted-light image (no fluorescence), so we return zeros."""
    if day == 0:
        return np.zeros(img.shape[:2], dtype=np.float64)
    return img[:, :, 0].astype(np.float64)


def make_mScarlet_colormap():
    """Custom colormap mimicking mScarlet emission (black -> deep red -> bright orange-red)."""
    colors = [(0, 0, 0), (0.55, 0.0, 0.0), (0.92, 0.22, 0.08), (1.0, 0.55, 0.2)]
    return LinearSegmentedColormap.from_list("mScarlet", colors, N=256)


def estimate_background_threshold(fluor):
    """Estimate background threshold from the dominant low-intensity peak.
    Finds the mode of the image, computes the std of the background peak
    (pixels within ±2 of the mode), and returns mode + 3*std."""
    flat = fluor.flatten()
    vals, counts = np.unique(flat[flat > 0], return_counts=True)
    mode_val = vals[np.argmax(counts)]
    bg_pixels = flat[(flat >= mode_val - 2) & (flat <= mode_val + 2)]
    bg_std = bg_pixels.std()
    threshold = mode_val + 3 * bg_std
    return threshold, mode_val, bg_std


def compute_intensity_stats(images, days):
    """Compute mean and SEM of fluorescence intensity per time point,
    using automatic background thresholding per image.
    Also returns integrated intensity (sum) and fraction of signal pixels."""
    means = []
    sems = []
    integrated = []
    bright_frac = []
    thresholds = []
    for img, day in zip(images, days):
        fluor = extract_fluorescence_channel(img, day)
        total_pixels = fluor.size
        if day == 0:
            means.append(0.0)
            sems.append(0.0)
            integrated.append(0.0)
            bright_frac.append(0.0)
            thresholds.append(0.0)
            continue
        thresh, bg_mode, bg_std = estimate_background_threshold(fluor)
        thresholds.append(thresh)
        mask = fluor > thresh
        n_bright = mask.sum()
        if n_bright > 0:
            vals = fluor[mask]
            means.append(vals.mean())
            sems.append(vals.std() / np.sqrt(n_bright))
            integrated.append(vals.sum())
            bright_frac.append(n_bright / total_pixels * 100)
        else:
            means.append(0.0)
            sems.append(0.0)
            integrated.append(0.0)
            bright_frac.append(0.0)
        print(f"  Day {day}: bg_mode={bg_mode:.0f}, bg_std={bg_std:.2f}, "
              f"threshold={thresh:.1f}, signal_pixels={n_bright} ({n_bright/total_pixels*100:.1f}%)")
    return (np.array(means), np.array(sems), np.array(integrated),
            np.array(bright_frac), np.array(thresholds))


def create_figure(images, days):
    cmap = make_mScarlet_colormap()
    means, sems, integrated, bright_frac, thresholds = compute_intensity_stats(images, days)

    vmax_global = max(
        extract_fluorescence_channel(img, d).max()
        for img, d in zip(images, days)
        if d != 0
    )

    fig = plt.figure(figsize=(18, 10), facecolor="black")
    gs = gridspec.GridSpec(
        2, 6,
        height_ratios=[1.3, 1],
        hspace=0.40,
        wspace=0.30,
        left=0.05,
        right=0.96,
        top=0.91,
        bottom=0.08,
    )

    fig.suptitle(
        "mScarlet Fluorescence — HIO Clone A1 (Doxycycline Induction Time Course)",
        color="white",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )

    # --- Top row: fluorescence image panels ---
    img_positions = [0, 1, 2, 3, 4]
    for idx, (img, day) in enumerate(zip(images, days)):
        ax = fig.add_subplot(gs[0, img_positions[idx]])
        fluor = extract_fluorescence_channel(img, day)

        if day == 0:
            gray = np.mean(img.astype(np.float64), axis=2) / 255.0
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
            label = "Day 0\n(Brightfield)"
        else:
            ax.imshow(fluor, cmap=cmap, vmin=0, vmax=vmax_global)
            label = f"Day {day}"

        ax.set_title(label, color="white", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    # Colorbar in the 6th column slot
    ax_cb = fig.add_subplot(gs[0, 5])
    ax_cb.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=vmax_global))
    cbar = fig.colorbar(sm, ax=ax_cb, fraction=0.8, pad=0.0, aspect=20)
    cbar.set_label("Fluorescence Intensity (AU)", color="white", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # --- Bottom-left: Mean intensity bar chart ---
    ax_mean = fig.add_subplot(gs[1, 0:3])
    ax_mean.set_facecolor("#1a1a1a")

    bar_colors = ["#666666"] + ["#e83820"] * 4
    ax_mean.bar(
        days, means,
        width=0.55,
        color=bar_colors,
        edgecolor="#ff6644",
        linewidth=0.8,
        alpha=0.9,
        zorder=3,
    )
    ax_mean.errorbar(
        days, means,
        yerr=sems,
        fmt="none",
        ecolor="#ffaa66",
        elinewidth=1.5,
        capsize=5,
        capthick=1.5,
        zorder=4,
    )
    ax_mean.plot(days, means, "o-", color="white", markersize=5, linewidth=1.2, zorder=5)

    ax_mean.set_xlabel("Days after Doxycycline Induction", color="white", fontsize=11)
    ax_mean.set_ylabel("Mean Intensity (AU)", color="white", fontsize=11)
    ax_mean.set_title(
        "Mean Fluorescence Intensity (above background)",
        color="white", fontsize=12, fontweight="bold", pad=8,
    )
    ax_mean.set_xticks(days)
    ax_mean.set_xticklabels([f"d{d}" for d in days])
    ax_mean.set_ylim(bottom=0)
    ax_mean.tick_params(colors="white", labelsize=10)
    for spine in ax_mean.spines.values():
        spine.set_color("#555555")
    ax_mean.grid(axis="y", color="#333333", linewidth=0.5, zorder=0)

    # --- Bottom-right: Bright pixel fraction ---
    ax_frac = fig.add_subplot(gs[1, 3:6])
    ax_frac.set_facecolor("#1a1a1a")

    frac_colors = ["#666666"] + ["#ff7744"] * 4
    ax_frac.bar(
        days, bright_frac,
        width=0.55,
        color=frac_colors,
        edgecolor="#ffaa66",
        linewidth=0.8,
        alpha=0.9,
        zorder=3,
    )
    ax_frac.plot(days, bright_frac, "o-", color="white", markersize=5, linewidth=1.2, zorder=5)

    ax_frac.set_xlabel("Days after Doxycycline Induction", color="white", fontsize=11)
    ax_frac.set_ylabel("mScarlet⁺ Pixel Fraction (%)", color="white", fontsize=11)
    ax_frac.set_title(
        "Fraction of Pixels Above Background",
        color="white", fontsize=12, fontweight="bold", pad=8,
    )
    ax_frac.set_xticks(days)
    ax_frac.set_xticklabels([f"d{d}" for d in days])
    ax_frac.set_ylim(bottom=0)
    ax_frac.tick_params(colors="white", labelsize=10)
    for spine in ax_frac.spines.values():
        spine.set_color("#555555")
    ax_frac.grid(axis="y", color="#333333", linewidth=0.5, zorder=0)

    out_path = os.path.join(OUT_DIR, "mScarlet_intensity_visualization.png")
    fig.savefig(out_path, dpi=200, facecolor="black")
    plt.close(fig)
    print(f"Saved: {out_path}")

    print("\nIntensity summary:")
    for d, m, s, intg, bf, t in zip(days, means, sems, integrated, bright_frac, thresholds):
        print(f"  Day {d}: mean = {m:.2f} +/- {s:.2f} AU | "
              f"integrated = {intg:.0f} | signal fraction = {bf:.1f}% | threshold = {t:.1f}")


def create_line_graphs(images, days):
    means, sems, integrated, bright_frac, thresholds = compute_intensity_stats(images, days)

    # Only use fluorescence time points (exclude d0 brightfield)
    fluor_idx = [i for i, d in enumerate(days) if d != 0]
    d = np.array([days[i] for i in fluor_idx])
    m = np.array([means[i] for i in fluor_idx])
    bf = np.array([bright_frac[i] for i in fluor_idx])

    # Prepend origin (day 0, value 0)
    d_plot = np.concatenate([[0], d])
    m_norm = np.concatenate([[0], m / m[0]])
    bf_plot = np.concatenate([[0], bf])

    font = {"fontname": "Times New Roman", "fontsize": 12}

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.subplots_adjust(wspace=0.4, left=0.10, right=0.95, bottom=0.15, top=0.88)

    # --- Left: ΔRFI normalized to day 1 ---
    ax_l.plot(d_plot, m_norm, "o-", color="black", markersize=5, linewidth=1.5)
    ax_l.set_xlabel("Zeit [Tage]", **font)
    ax_l.set_ylabel(r"$\Delta$RFI (normiert auf Tag 1)", **font)
    ax_l.set_xticks(d_plot)
    ax_l.set_ylim(bottom=0)
    ax_l.tick_params(labelsize=12)
    for label in ax_l.get_xticklabels() + ax_l.get_yticklabels():
        label.set_fontname("Times New Roman")
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # --- Right: mScarlet+ pixel fraction ---
    ax_r.plot(d_plot, bf_plot, "o-", color="black", markersize=5, linewidth=1.5)
    ax_r.set_xlabel("Zeit [Tage]", **font)
    ax_r.set_ylabel(r"mScarlet$^+$ Pixel [%]", **font)
    ax_r.set_xticks(d_plot)
    ax_r.set_ylim(bottom=0)
    ax_r.tick_params(labelsize=12)
    for label in ax_r.get_xticklabels() + ax_r.get_yticklabels():
        label.set_fontname("Times New Roman")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    out_path = os.path.join(OUT_DIR, "mScarlet_line_graphs.png")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    images, days = load_images()
    create_figure(images, days)
    create_line_graphs(images, days)
