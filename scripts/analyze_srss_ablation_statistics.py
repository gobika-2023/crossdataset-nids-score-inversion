import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


INPUT = Path("outputs/ablations/srss_ablation_stability_results.json")
OUTPUT_DIR = Path("outputs/ablations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Load results
# ------------------------------------------------------------

with INPUT.open() as f:
    results = json.load(f)

if not isinstance(results, list):
    raise TypeError(f"Expected a list of results, got {type(results).__name__}")

print("=" * 78)
print("SRSS-NET FIVE-SEED STATISTICAL AGGREGATION")
print("=" * 78)
print(f"Input: {INPUT}")
print(f"Records: {len(results)}")

expected_models = {
    "SRSS",
    "RelationConditionedSRSS",
    "CapacityMatchedSRSS",
}

expected_datasets = {"unsw", "cicids"}

rows = []

for r in results:
    rows.append({
        "dataset": r["dataset"],
        "model": r["model"],
        "seed": r["seed"],
        "f1": r["test"]["f1"],
        "roc_auc": r["test"]["roc_auc"],
        "pr_auc": r["test"]["pr_auc"],
        "accuracy": r["test"]["accuracy"],
        "precision": r["test"]["precision"],
        "recall": r["test"]["recall"],
    })

df = pd.DataFrame(rows)

# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

print("\nValidation:")
print("Datasets:", sorted(df["dataset"].unique()))
print("Models:", sorted(df["model"].unique()))
print("Seeds:", sorted(df["seed"].unique()))

if set(df["dataset"]) != expected_datasets:
    raise ValueError("Unexpected datasets detected.")

if set(df["model"]) != expected_models:
    raise ValueError("Unexpected models detected.")

counts = (
    df.groupby(["dataset", "model"])["seed"]
    .agg(["count", "nunique"])
    .reset_index()
)

print("\nRuns per dataset/model:")
print(counts.to_string(index=False))

if not (counts["count"] == 5).all():
    raise ValueError("Expected exactly 5 runs per dataset/model.")

# ------------------------------------------------------------
# Mean / SD / median / 95% CI
# ------------------------------------------------------------

def summary(group, metric):
    values = group[metric].to_numpy(dtype=float)
    n = len(values)

    mean = np.mean(values)
    sd = np.std(values, ddof=1)
    median = np.median(values)

    sem = stats.sem(values)
    if n > 1:
        ci_low, ci_high = stats.t.interval(
            0.95,
            df=n - 1,
            loc=mean,
            scale=sem,
        )
    else:
        ci_low = ci_high = np.nan

    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "median": median,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "mean_sd": f"{mean:.6f} ± {sd:.6f}",
    }


summary_rows = []

for (dataset, model), group in df.groupby(["dataset", "model"]):
    for metric in ["f1", "roc_auc", "pr_auc", "accuracy", "precision", "recall"]:
        s = summary(group, metric)

        summary_rows.append({
            "dataset": dataset,
            "model": model,
            "metric": metric,
            **s,
        })

summary_df = pd.DataFrame(summary_rows)

summary_csv = OUTPUT_DIR / "srss_ablation_statistical_summary.csv"
summary_df.to_csv(summary_csv, index=False)

# ------------------------------------------------------------
# Publication-friendly F1 / ROC / PR table
# ------------------------------------------------------------

publication_rows = []

for (dataset, model), group in df.groupby(["dataset", "model"]):
    row = {
        "dataset": dataset,
        "model": model,
    }

    for metric in ["f1", "roc_auc", "pr_auc"]:
        s = summary(group, metric)

        row[f"{metric}_mean"] = s["mean"]
        row[f"{metric}_sd"] = s["sd"]
        row[f"{metric}_mean_sd"] = s["mean_sd"]

    publication_rows.append(row)

publication_df = pd.DataFrame(publication_rows)

publication_csv = OUTPUT_DIR / "srss_ablation_publication_table.csv"
publication_df.to_csv(publication_csv, index=False)

# ------------------------------------------------------------
# Paired comparisons
# ------------------------------------------------------------

def paired_comparison(dataset, alternative, baseline="SRSS"):
    base = (
        df[
            (df["dataset"] == dataset)
            & (df["model"] == baseline)
        ][["seed", "f1", "roc_auc", "pr_auc"]]
        .sort_values("seed")
        .reset_index(drop=True)
    )

    alt = (
        df[
            (df["dataset"] == dataset)
            & (df["model"] == alternative)
        ][["seed", "f1", "roc_auc", "pr_auc"]]
        .sort_values("seed")
        .reset_index(drop=True)
    )

    if not np.array_equal(base["seed"], alt["seed"]):
        raise ValueError(
            f"Seed mismatch for {dataset}: {baseline} vs {alternative}"
        )

    rows = []

    for metric in ["f1", "roc_auc", "pr_auc"]:
        x = base[metric].to_numpy(dtype=float)
        y = alt[metric].to_numpy(dtype=float)

        diff = y - x
        n = len(diff)

        mean_diff = np.mean(diff)
        sd_diff = np.std(diff, ddof=1)

        # Paired t-test
        t_stat, t_p = stats.ttest_rel(y, x)

        # Wilcoxon signed-rank test.
        # With only five seeds this is low-power; report it descriptively.
        try:
            w_stat, w_p = stats.wilcoxon(
                y,
                x,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
        except ValueError:
            w_stat, w_p = np.nan, np.nan

        # Cohen's dz = mean paired difference / SD paired difference
        if sd_diff > 0:
            cohens_dz = mean_diff / sd_diff
        else:
            cohens_dz = np.nan

        sem = sd_diff / np.sqrt(n)

        if n > 1 and sd_diff > 0:
            ci_low, ci_high = stats.t.interval(
                0.95,
                df=n - 1,
                loc=mean_diff,
                scale=sem,
            )
        else:
            ci_low = ci_high = np.nan

        rows.append({
            "dataset": dataset,
            "baseline": baseline,
            "alternative": alternative,
            "metric": metric,
            "n_pairs": n,
            "mean_difference": mean_diff,
            "sd_difference": sd_diff,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "cohens_dz": cohens_dz,
            "paired_t": t_stat,
            "paired_t_p": t_p,
            "wilcoxon_stat": w_stat,
            "wilcoxon_p": w_p,
        })

    return pd.DataFrame(rows)


comparison_tables = []

for dataset in ["unsw", "cicids"]:
    for alternative in [
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]:
        comparison_tables.append(
            paired_comparison(dataset, alternative)
        )

comparison_df = pd.concat(comparison_tables, ignore_index=True)

comparison_csv = OUTPUT_DIR / "srss_ablation_paired_effects.csv"
comparison_df.to_csv(comparison_csv, index=False)

# ------------------------------------------------------------
# Per-seed paired differences
# ------------------------------------------------------------

paired_seed_rows = []

for dataset in ["unsw", "cicids"]:
    base = (
        df[
            (df["dataset"] == dataset)
            & (df["model"] == "SRSS")
        ][["seed", "f1", "roc_auc", "pr_auc"]]
        .sort_values("seed")
    )

    for alternative in [
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]:
        alt = (
            df[
                (df["dataset"] == dataset)
                & (df["model"] == alternative)
            ][["seed", "f1", "roc_auc", "pr_auc"]]
            .sort_values("seed")
        )

        for _, b in base.iterrows():
            a = alt[alt["seed"] == b["seed"]].iloc[0]

            paired_seed_rows.append({
                "dataset": dataset,
                "seed": int(b["seed"]),
                "baseline": "SRSS",
                "alternative": alternative,
                "delta_f1": a["f1"] - b["f1"],
                "delta_roc_auc": a["roc_auc"] - b["roc_auc"],
                "delta_pr_auc": a["pr_auc"] - b["pr_auc"],
            })

paired_seed_df = pd.DataFrame(paired_seed_rows)

paired_seed_csv = OUTPUT_DIR / "srss_ablation_per_seed_differences.csv"
paired_seed_df.to_csv(paired_seed_csv, index=False)

# ------------------------------------------------------------
# Human-readable report
# ------------------------------------------------------------

report_path = OUTPUT_DIR / "srss_ablation_statistical_report.txt"

with report_path.open("w") as f:
    f.write("=" * 78 + "\n")
    f.write("SRSS-NET FIVE-SEED STATISTICAL AGGREGATION REPORT\n")
    f.write("=" * 78 + "\n\n")

    f.write(f"Input: {INPUT}\n")
    f.write(f"Records: {len(df)}\n")
    f.write("Protocol: 5 independent seeds per dataset/model\n\n")

    f.write("MEAN ± SD\n")
    f.write("-" * 78 + "\n")

    for dataset in ["unsw", "cicids"]:
        f.write(f"\nDATASET: {dataset.upper()}\n")

        for model in [
            "SRSS",
            "RelationConditionedSRSS",
            "CapacityMatchedSRSS",
        ]:
            group = df[
                (df["dataset"] == dataset)
                & (df["model"] == model)
            ]

            f.write(f"\n{model}\n")

            for metric in ["f1", "roc_auc", "pr_auc"]:
                s = summary(group, metric)
                f.write(
                    f"  {metric.upper():8s}: "
                    f"{s['mean']:.6f} ± {s['sd']:.6f} "
                    f"(95% CI [{s['ci95_low']:.6f}, "
                    f"{s['ci95_high']:.6f}])\n"
                )

    f.write("\n\nPAIRED COMPARISONS AGAINST SRSS\n")
    f.write("-" * 78 + "\n")

    for _, r in comparison_df.iterrows():
        f.write(
            f"\n{r['dataset']} | "
            f"{r['alternative']} vs SRSS | "
            f"{r['metric'].upper()}\n"
        )
        f.write(
            f"  Mean difference: {r['mean_difference']:+.6f}\n"
        )
        f.write(
            f"  95% CI: "
            f"[{r['ci95_low']:+.6f}, "
            f"{r['ci95_high']:+.6f}]\n"
        )
        f.write(
            f"  Cohen's dz: {r['cohens_dz']:+.6f}\n"
        )
        f.write(
            f"  Paired t-test: "
            f"t={r['paired_t']:+.6f}, "
            f"p={r['paired_t_p']:.6f}\n"
        )
        f.write(
            f"  Wilcoxon: "
            f"stat={r['wilcoxon_stat']}, "
            f"p={r['wilcoxon_p']}\n"
        )

    f.write("\n\nPER-SEED F1 DIFFERENCES\n")
    f.write("-" * 78 + "\n")
    f.write(
        paired_seed_df[
            [
                "dataset",
                "seed",
                "alternative",
                "delta_f1",
            ]
        ].to_string(index=False)
    )
    f.write("\n")

# ------------------------------------------------------------
# Terminal summary
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("MEAN ± SD")
print("=" * 78)

for dataset in ["unsw", "cicids"]:
    print(f"\n{dataset.upper()}")

    for model in [
        "SRSS",
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]:
        group = df[
            (df["dataset"] == dataset)
            & (df["model"] == model)
        ]

        values = []

        for metric in ["f1", "roc_auc", "pr_auc"]:
            s = summary(group, metric)
            values.append(
                f"{metric.upper()}={s['mean']:.6f}±{s['sd']:.6f}"
            )

        print(f"{model:28s} | " + " | ".join(values))

print("\n" + "=" * 78)
print("PAIRED F1 DIFFERENCES AGAINST SRSS")
print("=" * 78)

for dataset in ["unsw", "cicids"]:
    print(f"\n{dataset.upper()}")

    for alternative in [
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]:
        r = comparison_df[
            (comparison_df["dataset"] == dataset)
            & (comparison_df["alternative"] == alternative)
            & (comparison_df["metric"] == "f1")
        ].iloc[0]

        print(
            f"{alternative:28s} | "
            f"ΔF1={r['mean_difference']:+.6f} | "
            f"95% CI=[{r['ci95_low']:+.6f}, "
            f"{r['ci95_high']:+.6f}] | "
            f"Cohen dz={r['cohens_dz']:+.4f} | "
            f"t-test p={r['paired_t_p']:.6f} | "
            f"Wilcoxon p={r['wilcoxon_p']}"
        )

print("\n" + "=" * 78)
print("FILES WRITTEN")
print("=" * 78)

for path in [
    summary_csv,
    publication_csv,
    comparison_csv,
    paired_seed_csv,
    report_path,
]:
    print(path)

print("\nSTATISTICAL AGGREGATION COMPLETE")
