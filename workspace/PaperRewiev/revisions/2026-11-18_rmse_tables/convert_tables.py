"""Convert PRCTF.pdf Tables6–10 from archived, unrounded error summaries.

No training, inference, test re-evaluation, or changes to the manuscript/PDF.
Multi-seed RMSE means are means of per-run square roots, not roots of means.
"""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
PROJECT = WORKSPACE / "PhysicsRelationCTF"
SOURCES = {
    "paper": WORKSPACE / "PaperRewiev/PRCTF.pdf",
    "primary": PROJECT / "runs/multiseed_100_v1/summary.json",
    "ablation": PROJECT / "runs/paper_minimal_v1/summary.json",
    "comparators": PROJECT / "runs/physics_ai_comparison_v1/summary.json",
    "intervals": PROJECT / "预测策略/github_showcase_update_20261116/verification.json",
    "missing": PROJECT / "预测策略/missing48_per_channel_20261117/local_metrics.json",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value, bold=False):
    s = f"{value:.5f}"
    return r"\textbf{" + s + "}" if bold else s


def summarize(rows):
    assert len(rows) == 3
    return dict(rmse_mean=mean(math.sqrt(r["mse"]) for r in rows),
                rmse_best=min(math.sqrt(r["mse"]) for r in rows),
                mae_mean=mean(r["mae"] for r in rows), mae_best=min(r["mae"] for r in rows),
                original_mse_mean=mean(r["mse"] for r in rows),
                per_seed=[dict(seed=r["seed"], mse=r["mse"], rmse=math.sqrt(r["mse"]), mae=r["mae"]) for r in rows])


def main():
    hashes = {name: sha(p) for name, p in SOURCES.items()}
    primary = json.loads(SOURCES["primary"].read_text())["results"]
    ablation = json.loads(SOURCES["ablation"].read_text())["results"]
    comparators = json.loads(SOURCES["comparators"].read_text())["results"]
    intervals = json.loads(SOURCES["intervals"].read_text())["metrics"]
    missing = [r for r in json.loads(SOURCES["missing"].read_text()) if r["condition"] == "missing48"]
    assert len(intervals) == len(missing) == 4
    values = {"table6": {}, "table7": {}, "table8": [], "table9": [], "table10": []}
    tables = []
    # The source PDF reports three-seed MSE means to five decimal places.
    expected_ablation_mse = {"lbnl": [.00255, .00255, .00257], "tep": [.82119, .82119, .82708]}
    lines = [r"% Table 6", r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Ablation results of the two physics-injection components. Normalized RMSE and MAE are averaged across three random seeds. RMSE is calculated separately for each run before averaging. Bold denotes the lowest unrounded mean error within each dataset.}",
             r"\label{tab:ablation}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcc@{}}",
             r"\toprule", r"Configuration & RMSE & MAE \\", r"\midrule"]
    for dataset, title in (("lbnl", "LBNL chiller plant"), ("tep", "Tennessee Eastman Process")):
        rows = []
        for model in ("Physics", "no_bias", "no_equation"):
            r = summarize(ablation[dataset][model]["rows"])
            rows.append(r)
        assert [round(r["original_mse_mean"], 5) for r in rows] == expected_ablation_mse[dataset]
        values["table6"][dataset] = rows
        best_rmse = min(r["rmse_mean"] for r in rows)
        best_mae = min(r["mae_mean"] for r in rows)
        lines.append(r"\multicolumn{3}{@{}l}{\textit{" + title + r"}}\\")
        for name, r in zip(("Full PRCTF", "w/o attention bias", "w/o equation messages"), rows):
            lines.append(name + " & " + fmt(r["rmse_mean"], r["rmse_mean"] == best_rmse) + " & " + fmt(r["mae_mean"], r["mae_mean"] == best_mae) + r" \\")
        if dataset == "lbnl":
            lines.append(r"\addlinespace[4pt]")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    tables.append("\n".join(lines))

    lines = [r"% Table 7", r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Prediction performance of PRCTF and Original CTF across three datasets. Each metric is averaged across three random seeds; RMSE is calculated separately for each run before averaging.}",
             r"\label{tab:cross-scenario}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcc@{}}",
             r"\toprule", r"Dataset & Metric & Original CTF & PRCTF \\", r"\midrule"]
    main_stats = {}
    expected_primary = {"industrial": [.10901, .10858], "lbnl": [.00257, .00255], "tep": [.82708, .82119]}
    for dataset, name in (("industrial", "Industrial Electrolyzer"), ("lbnl", "LBNL"), ("tep", "TEP")):
        rows = {model: summarize([r for r in primary[dataset]["runs"] if r["kind"] == model]) for model in ("CTF", "Physics")}
        assert [round(rows[m]["original_mse_mean"], 5) for m in ("CTF", "Physics")] == expected_primary[dataset]
        main_stats[dataset] = rows
        values["table7"][dataset] = rows
        for i, (metric, key) in enumerate((("RMSE", "rmse_mean"), ("MAE", "mae_mean"))):
            best = min(r[key] for r in rows.values())
            lines.append((name if i == 0 else "") + f" & {metric} & " + fmt(rows["CTF"][key], rows["CTF"][key] == best) + " & " + fmt(rows["Physics"][key], rows["Physics"][key] == best) + r" \\")
        if dataset != "tep":
            lines.append(r"\addlinespace[3pt]")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    tables.append("\n".join(lines))

    lines = [r"% Table 8", r"\begin{table}[htbp]", r"\centering\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Forecasting performance and recorded training time on the industrial electrolyzer dataset. Mean and Best denote the average and minimum, respectively, across three random seeds. RMSE is calculated separately for each run before averaging. Training time is the reported average duration in seconds.}",
             r"\label{tab:industrial-comparison}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}", r"\toprule",
             r"Models & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{MAE} & Training Time (s) \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"& Mean & Best & Mean & Best & \\", r"\midrule"]
    models = [("Original CTF", main_stats["industrial"]["CTF"], 514.1),
              ("MTGNN", summarize(comparators["MTGNN"]), 182.2),
              ("PatchTST", summarize(comparators["PatchTST"]), 89.2),
              ("PhyGNN", summarize(comparators["PhyGNN"]), 69.8),
              ("PRCTF (Ours)", main_stats["industrial"]["Physics"], 615.2)]
    expected_models_mse = [.10901, .11012, .11145, .14649, .10858]
    for i, (name, r, timing) in enumerate(models):
        assert round(r["original_mse_mean"], 5) == expected_models_mse[i]
        nums = [fmt(r[key], r[key] == min(x[1][key] for x in models)) for key in ("rmse_mean", "rmse_best", "mae_mean", "mae_best")]
        lines.append(name + " & " + " & ".join(nums + [fmt(timing, timing == min(x[2] for x in models))]) + r" \\")
        values["table8"].append(dict(model=name, **r, training_seconds_as_reported=timing))
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    tables.append("\n".join(lines))

    lines = [r"% Table 9", r"\begin{table}[htbp]", r"\centering\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Comparison of model performance over variable-operating-condition intervals. Gain is the percentage reduction relative to CTF, recalculated separately for RMSE and TDI.}",
             r"\label{tab:variable-operating-intervals}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{@{}p{0.35\linewidth}lrrrr@{}}", r"\toprule",
             r"Channel & Model & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{TDI} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"& & Value $\downarrow$ & Gain (\%) & Value $\downarrow$ & Gain (\%) \\", r"\midrule"]
    for idx, r in enumerate(intervals):
        name = r["name"]
        if r["panel"] in ("b", "c"):
            name += " (Case " + ("1" if r["panel"] == "b" else "2") + ")"
        ctf, prctf = math.sqrt(r["CTF_MSE"]), math.sqrt(r["PRCTF_MSE"])
        gain = 100 * (1 - prctf / ctf)
        td_gain = 100 * (1 - r["PRCTF_TDI"] / r["CTF_TDI"])
        lines.append(name + " & CTF & " + fmt(ctf) + r" & -- & " + fmt(r["CTF_TDI"]) + r" & -- \\")
        lines.append(" & PRCTF & " + fmt(prctf) + " & " + fmt(gain) + " & " + fmt(r["PRCTF_TDI"]) + " & " + fmt(td_gain) + r" \\")
        if idx < 3:
            lines.append(r"\addlinespace[3pt]")
        values["table9"].append(dict(panel=r["panel"], channel=name, CTF_rmse=ctf, PRCTF_rmse=prctf,
                                     rmse_gain_percent=gain, CTF_tdi=r["CTF_TDI"], PRCTF_tdi=r["PRCTF_TDI"], tdi_gain_percent=td_gain))
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    tables.append("\n".join(lines))

    lines = [r"% Table 10", r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{RMSE and TDI reductions of PRCTF relative to CTF for the intervals in Figure~8. Percentages are calculated from the archived unrounded metrics.}",
             r"\label{tab:rolling-interval-reductions}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}clrr@{}}", r"\toprule",
             r"Interval & Channel & \multicolumn{2}{c}{Reduction (\%)} \\",
             r"\cmidrule(lr){3-4}", r"& & RMSE & TDI \\", r"\midrule"]
    for r in missing:
        name = next(x["name"] for x in intervals if x["panel"] == r["panel"])
        rg = 100 * (1 - math.sqrt(r["PRCTF_mse"] / r["CTF_mse"]))
        tg = 100 * (1 - r["PRCTF_tdi"] / r["CTF_tdi"])
        lines.append(r["panel"] + " & " + name + " & " + fmt(rg) + " & " + fmt(tg) + r" \\")
        values["table10"].append(dict(panel=r["panel"], CTF_mse=r["CTF_mse"], PRCTF_mse=r["PRCTF_mse"], rmse_reduction_percent=rg, tdi_reduction_percent=tg))
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    tables.append("\n".join(lines))

    for num, code in enumerate(tables, 6):
        (HERE / f"table_{num:02d}.tex").write_text(code + "\n")
    package_note = "% Required packages: \\usepackage{booktabs,array,graphicx}\n"
    (HERE / "tables_06_10_rmse.tex").write_text(package_note + "\n\n".join(tables) + "\n")
    (HERE / "preview.tex").write_text(r"\documentclass{article}" + "\n" + r"\usepackage[margin=1in]{geometry}" + "\n" + r"\usepackage{booktabs,array,graphicx}" + "\n" + r"\begin{document}" + "\n" + r"\setcounter{table}{5}" + "\n" + r"\input{tables_06_10_rmse.tex}" + "\n" + r"\end{document}" + "\n")
    (HERE / "converted_values.json").write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
    assert all(sha(p) == hashes[name] for name, p in SOURCES.items())
    record = dict(scope="PRCTF.pdf Tables6–10 only", input_sources={name:dict(path=str(p),sha256=hashes[name]) for name,p in SOURCES.items()},
                  multi_seed_definition="mean_s(sqrt(MSE_s)); Best=min_s(sqrt(MSE_s))",
                  relative_reduction_definition="100*(1-RMSE_PRCTF/RMSE_CTF)",
                  precision="All metric values, percentage gains and training times displayed with5 decimal places",
                  training_time_source="PDF reported one-decimal values retained and zero-padded; additional precision not recoverable from the PDF",
                  normalized_metrics_source="Archived scalar per-run normalized MSE, not mean of channel-wise RMSE",
                  original_pdf_values_matched=True,sources_unchanged=True,new_training=False,new_inference=False,new_test_evaluation=False,
                  outputs={p.name:sha(p) for p in sorted(HERE.glob('*.tex'))})
    (HERE / "provenance.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    print((HERE / "tables_06_10_rmse.tex").read_text())


if __name__ == "__main__":
    main()
