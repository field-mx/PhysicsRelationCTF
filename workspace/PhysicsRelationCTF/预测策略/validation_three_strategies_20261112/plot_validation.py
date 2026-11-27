"""Full validation curves from frozen stride12 forecasts, no training/inference."""
import csv
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

REVIEW = Path("/home/maxon/workspace/PhysicsRelationCTF/paper/eaai_draft/review/section_4_2")
DATA = REVIEW / "lowpass_training_seed42/data"
CACHE = REVIEW / "rolling_all_channels_weighted24_20261110"
UNIQUE = ["FT010304", "TT010403", "PIC010306_PV"]
CASES = [
    ("Hydrogen_outlet_flow", "FT010304", "Hydrogen outlet flow", "Flow (m³/h)"),
    ("Hydrogen_stack_temperature_Case1", "TT010403", "Hydrogen-side stack outlet temperature 1 — Case 1", "Temperature (°C)"),
    ("Hydrogen_stack_temperature_Case2", "TT010403", "Hydrogen-side stack outlet temperature 1 — Case 2", "Temperature (°C)"),
    ("Hydrogen_minus_oxygen_separator_level", "PIC010306_PV", "Hydrogen-minus-oxygen separator level", "Level difference (mm)"),
]
STRATEGIES = [
    ("latest24", "1  Latest eligible prediction"),
    ("equal24", "2  Equal-weight overlap"),
    ("exponential24", "3  Exponential overlap · half-life 24 s"),
]
COLORS = {"truth": "#0072B2", "CTF": "#7A8088", "Physics": "#D55E00"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse(prediction, origins, targets, strategy):
    """origin is first target row; last observed row is origin-1."""
    n, c = len(targets), prediction.shape[-1]
    total = np.zeros((n, c), dtype=np.float64)
    denominator = np.zeros(n, dtype=np.float64)
    count = np.zeros(n, dtype=int)
    last_input = np.full(n, -1, dtype=np.int64)
    minimum = np.full(n, np.inf)
    lead_sum = np.zeros(n, dtype=np.float64)
    for row, origin in enumerate(origins):
        h = np.arange(24, 97)
        valid_time = origin + h - 1
        keep = (valid_time >= targets[0]) & (valid_time <= targets[-1])
        h, valid_time = h[keep], valid_time[keep]
        slots = valid_time - targets[0]
        values = prediction[row, h - 1].astype(np.float64)
        if strategy == "latest24":
            total[slots] = values
            denominator[slots] = 1.0
            count[slots] = 1
            last_input[slots] = origin - 1
            minimum[slots] = h
            lead_sum[slots] = h
        else:
            w = np.ones(len(h)) if strategy == "equal24" else np.exp2(-(h - 24) / 24.0)
            total[slots] += values * w[:, None]
            denominator[slots] += w
            count[slots] += 1
            last_input[slots] = origin - 1
            minimum[slots] = np.minimum(minimum[slots], h)
            lead_sum[slots] += w * h
    available = denominator > 0
    result = np.full((n, c), np.nan)
    result[available] = total[available] / denominator[available, None]
    mean_lead = np.full(n, np.nan)
    mean_lead[available] = lead_sum[available] / denominator[available]
    minimum[~available] = np.nan
    assert np.all(last_input[available] <= targets[available] - 24)
    assert np.all(minimum[available] >= 24)
    return dict(prediction=result, mean_lead=mean_lead, minimum_lead=minimum,
                last_input=last_input, count=count, available=available)


def check_reference(prediction, origins, targets, strategy, result):
    # Independent pointwise selection checks catch lead/off-by-one/weight bugs.
    chosen = np.unique(np.r_[np.arange(110), len(targets) - 1,
                              np.linspace(110, len(targets) - 1, 41).astype(int)])
    for i in chosen:
        t = targets[i]
        lead = t - origins + 1
        eligible = np.flatnonzero((lead >= 24) & (lead <= 96))
        if not len(eligible):
            assert not result["available"][i]
            continue
        if strategy == "latest24":
            j = eligible[-1]
            expected = prediction[j, lead[j] - 1]
        else:
            values = np.stack([prediction[j, lead[j] - 1] for j in eligible]).astype(np.float64)
            w = np.ones(len(eligible)) if strategy == "equal24" else np.exp2(-(lead[eligible] - 24) / 24.0)
            expected = np.average(values, axis=0, weights=w)
        np.testing.assert_allclose(result["prediction"][i], expected, atol=1e-12, rtol=1e-12)


def decorate(ax, title, ylabel, x, truth, pred, mask, ylim):
    # Entire validation timeline, no model values fabricated before first lead24.
    ax.axvspan(0, 96, color="#F4E5C9", alpha=0.65, zorder=0)
    ax.plot(x, truth, color=COLORS["truth"], lw=1.05, label="Filtered observation", zorder=2)
    ax.plot(x, pred["CTF"], color=COLORS["CTF"], lw=0.9, label="Original CTF", zorder=3)
    ax.plot(x, pred["Physics"], color=COLORS["Physics"], lw=0.9, label="PRCTF", zorder=4)
    ax.set(xlim=(0, int(x[-1])), ylim=ylim, title=title, ylabel=ylabel)
    ax.set_xticks(np.arange(0, 4801, 960))
    ax.grid(axis="both", color="#D8DEE5", lw=0.45, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3)


def main():
    if (HERE / "provenance.json").exists():
        raise RuntimeError("Completed figure set already exists; use a new output directory")
    sources = [DATA / n for n in ("metadata.json", "scalers.json", "raw_values.npy")]
    sources += [CACHE / f"{kind}_validation.npz" for kind in ("CTF", "Physics")]
    sources += [HERE.parent / "four_selected_intervals_20261112/provenance.json"]
    before = {str(p): sha(p) for p in sources}
    meta = json.loads((DATA / "metadata.json").read_text())
    scalers = json.loads((DATA / "scalers.json").read_text())
    start, end = meta["split"]["val"]["start_row"], meta["split"]["val"]["end_row_exclusive"]
    targets = np.arange(start, end)
    x = targets - start
    channel_indices = [meta["channels"].index(c) for c in UNIQUE]
    truth = np.asarray(np.load(DATA / "raw_values.npy", mmap_mode="r")[start:end])[:, channel_indices].astype(np.float64)
    scale = np.asarray(scalers["raw_scale"])[channel_indices]
    mean = np.asarray(scalers["raw_mean"])[channel_indices]
    fused = {key: {} for key, _ in STRATEGIES}
    source_origins = None
    for kind in ("CTF", "Physics"):
        with np.load(CACHE / f"{kind}_validation.npz") as a:
            origins = a["origins"].copy()
            assert a["prediction"].shape == (404, 96, 56)
            assert np.array_equal(origins, np.arange(start, end, 12))
            if source_origins is None:
                source_origins = origins
            else:
                np.testing.assert_array_equal(origins, source_origins)
            pred = a["prediction"][:, :, channel_indices].astype(np.float64)
        for key, _ in STRATEGIES:
            r = fuse(pred, origins, targets, key)
            check_reference(pred, origins, targets, key, r)
            r["prediction"] = r["prediction"] * scale + mean
            assert np.isnan(r["prediction"][:23]).all()
            assert np.isfinite(r["prediction"][23:]).all()
            fused[key][kind] = r
    mask = x >= 96
    assert len(x) == 4847 and mask.sum() == 4751
    for key, _ in STRATEGIES:
        for field in ("mean_lead", "minimum_lead", "count", "last_input"):
            np.testing.assert_equal(fused[key]["CTF"][field], fused[key]["Physics"][field])
    metrics = []
    for key, _ in STRATEGIES:
        for kind in ("CTF", "Physics"):
            r = fused[key][kind]
            for j, channel in enumerate(UNIQUE):
                error = r["prediction"][mask, j] - truth[mask, j]
                metrics.append(dict(channel=channel, strategy=key, model=kind, points=int(mask.sum()),
                                    mse=float(np.mean(error ** 2)), rmse=float(np.sqrt(np.mean(error ** 2))),
                                    mae=float(np.mean(np.abs(error))),
                                    minimum_lead_seconds=int(np.nanmin(r["minimum_lead"][mask])),
                                    mean_lead_seconds=float(np.mean(r["mean_lead"][mask]))))
    with (HERE / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader(); w.writerows(metrics)
    with (HERE / "source_data.csv").open("w", newline="") as f:
        fields = ["validation_second", "source_row", "channel", "truth", "scored"]
        fields += [f"{key}_{kind}" for key, _ in STRATEGIES for kind in ("CTF", "Physics")]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for j, channel in enumerate(UNIQUE):
            for i, t in enumerate(targets):
                row = dict(validation_second=int(x[i]), source_row=int(t), channel=channel,
                           truth=float(truth[i, j]), scored=int(mask[i]))
                for key, _ in STRATEGIES:
                    for kind in ("CTF", "Physics"):
                        value = fused[key][kind]["prediction"][i, j]
                        row[f"{key}_{kind}"] = float(value) if np.isfinite(value) else ""
                w.writerow(row)
    archive = dict(validation_second=x, source_rows=targets, channels=np.asarray(UNIQUE), truth=truth,
                   common_metric_mask=mask, forecast_origins=source_origins)
    for key, _ in STRATEGIES:
        for kind in ("CTF", "Physics"):
            for field, value in fused[key][kind].items():
                archive[f"{key}_{kind}_{field}"] = value
    np.savez_compressed(HERE / "fused_validation.npz", **archive)

    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
             "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
             "savefig.facecolor": "white", "savefig.bbox": None,
             "path.simplify": False}
    handles = [Line2D([], [], color=COLORS[k], lw=1.5, label=label) for k, label in
               (("truth", "Filtered observation"), ("CTF", "Original CTF"), ("Physics", "PRCTF"))]
    ylimits = {}
    for j, channel in enumerate(UNIQUE):
        values = np.concatenate([truth[:, j]] + [fused[key][kind]["prediction"][23:, j]
                                 for key, _ in STRATEGIES for kind in ("CTF", "Physics")])
        lo, hi = float(values.min()), float(values.max())
        margin = max((hi - lo) * .075, 1e-6)
        ylimits[channel] = (lo - margin, hi + margin)
    exported = []
    with plt.rc_context(style), PdfPages(HERE / "four_cases_full_validation.pdf") as pdf:
        for stem, channel, title, unit in CASES:
            j = UNIQUE.index(channel)
            fig, axes = plt.subplots(3, 1, figsize=(13.4, 8.3), sharex=True, sharey=True)
            fig.subplots_adjust(left=.085, right=.985, bottom=.095, top=.84, hspace=.34)
            fig.suptitle(f"{title}\nFull validation period · {channel}", fontsize=14, y=.97)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .915),
                       ncol=3, frameon=False)
            for ax, (key, label) in zip(axes, STRATEGIES):
                series = {kind: fused[key][kind]["prediction"][:, j] for kind in ("CTF", "Physics")}
                decorate(ax, label, unit, x, truth[:, j], series, mask, ylimits[channel])
            axes[-1].set_xlabel("Time since validation start (s)")
            fig.text(.085, .025, "Seed 42 · input/output 96 s · update 12 s · minimum lead 24 s · shaded: first 96 s warm-up",
                     fontsize=9, color="#444444")
            for suffix in ("png", "pdf", "svg"):
                path = HERE / f"{stem}_full_validation.{suffix}"
                fig.savefig(path, dpi=300)
                exported.append(path)
            pdf.savefig(fig)
            plt.close(fig)

        fig, axes = plt.subplots(4, 3, figsize=(18.4, 12.4), sharex=True)
        fig.subplots_adjust(left=.065, right=.99, bottom=.075, top=.86, hspace=.55, wspace=.23)
        fig.suptitle("Full validation period · Three prediction-use strategies", fontsize=18, y=.975)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .942), ncol=3, frameon=False, fontsize=11)
        for row, (_, channel, title, unit) in enumerate(CASES):
            j = UNIQUE.index(channel)
            short = title.replace("Hydrogen-side stack outlet temperature 1 — ", "H₂-side stack outlet temperature 1\n")
            for col, (key, label) in enumerate(STRATEGIES):
                series = {kind: fused[key][kind]["prediction"][:, j] for kind in ("CTF", "Physics")}
                panel_title = short + "\n" + label
                decorate(axes[row, col], panel_title, unit if col == 0 else "", x, truth[:, j], series, mask, ylimits[channel])
                axes[row, col].title.set_fontsize(9)
                axes[row, col].tick_params(labelsize=8)
                if row == 3:
                    axes[row, col].set_xlabel("Validation time (s)", fontsize=9)
        fig.text(.065, .02, "Seed 42 · update 12 s · minimum lead 24 s · temperature Cases 1 and 2 share TT010403 and therefore have identical full-period curves",
                 fontsize=10, color="#444444")
        for suffix in ("png", "pdf", "svg"):
            path = HERE / f"three_strategies_full_validation_overview.{suffix}"
            fig.savefig(path, dpi=240)
            exported.append(path)
        plt.close(fig)

    assert all(sha(p) == h for p, h in before.items())
    from PIL import Image
    with Image.open(HERE / "three_strategies_full_validation_overview.png") as im:
        image_shape = list(im.size)
    record = dict(split="validation", source_row_range=[start, end], displayed_points=len(x),
                  common_scored_points=int(mask.sum()), warmup_seconds=96,
                  first_available_prediction_second=23, seed=42, input_seconds=96, output_seconds=96,
                  update_seconds=12, minimum_lead_seconds=24, exponential_half_life_seconds=24,
                  channels=UNIQUE, requested_cases=[dict(filename=stem, channel=ch, label=label) for stem,ch,label,_ in CASES],
                  duplicate_temperature_cases="Case1/Case2 were two selected test intervals of the same TT010403 channel. Full validation data identical, retained under both requested labels.",
                  preprocessing=meta["filtering"], additional_smoothing=False, new_training=False,
                  new_model_inference=False, test_predictions_loaded=False,
                  source_sha256=before, sources_unchanged=True, pointwise_reference_checks_passed=True,
                  prediction_causality_checks_passed=True, paired_lead_weights_identical=True,
                  overview_pixel_size=image_shape,
                  outputs={p.name:sha(p) for p in exported+[HERE/"four_cases_full_validation.pdf"]})
    (HERE / "provenance.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status":"complete", "directory":str(HERE), "displayed_points":len(x),
                      "scored_points":int(mask.sum()), "cases":4, "unique_channels":3,
                      "figures":len(exported)+1, "source_hashes_unchanged":True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
