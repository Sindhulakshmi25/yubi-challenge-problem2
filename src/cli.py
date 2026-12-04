"""Command line quote interface and full reproducible evaluation runner."""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from .data_gen import GeneratorConfig
from .evaluate import CONFIDENCE_LEVELS, group_coverage, interval_metrics, point_metrics
from .pipeline import fit_run, quote, validate_quote_inputs
from .pricing import price_from_yield


def _baseline_metrics(run: dict) -> dict:
    """Compute point and 90% interval metrics for all requested simple baselines."""
    test, cal = run["test"], run["calibration"]
    actual_spread = test.true_spread_bps.to_numpy()
    actual_price = run["actual_price"]
    result: dict[str, dict[str, float]] = {}
    sigma = float(np.std(cal.true_spread_bps.to_numpy() - run["model"].predict(
        run["builder"].transform(cal)), ddof=1))
    comparable = run["builder"].transform(test)["comparable_median_spread_bps"].to_numpy()
    predictions = {"model_gaussian": run["prediction"], "comparable_gaussian": comparable,
                   "last_trade": test.last_trade_spread_bps.fillna(
                       pd.Series(comparable, index=test.index)).to_numpy(),
                   "model_unnormalized_conformal": run["prediction"]}
    residuals = np.abs(cal.true_spread_bps.to_numpy() - run["model"].predict(run["builder"].transform(cal)))
    q_abs = float(np.quantile(residuals, .90, method="higher"))
    q_normal = float(norm.ppf(.95) * sigma)
    for name, pred in predictions.items():
        half = q_abs if name == "model_unnormalized_conformal" else q_normal
        if name == "comparable_gaussian":
            half = max(q_normal, 40.0)
        low_spread, high_spread = pred - half, pred + half
        point_price = price_from_yield(test.coupon.to_numpy() / 100,
            test.risk_free_rate.to_numpy() + pred / 10000, test.tenor.to_numpy(), 2)
        low_price = price_from_yield(test.coupon.to_numpy() / 100,
            test.risk_free_rate.to_numpy() + high_spread / 10000, test.tenor.to_numpy(), 2)
        high_price = price_from_yield(test.coupon.to_numpy() / 100,
            test.risk_free_rate.to_numpy() + low_spread / 10000, test.tenor.to_numpy(), 2)
        result[name] = {"mae_price": float(np.mean(np.abs(actual_price - point_price))),
            "rmse_price": float(np.sqrt(np.mean((actual_price - point_price) ** 2))),
            "mae_bps": float(np.mean(np.abs(actual_spread - pred))),
            "rmse_bps": float(np.sqrt(np.mean((actual_spread - pred) ** 2))),
            **interval_metrics(actual_spread, low_spread, high_spread, .90)}
    return result


def _plot_images(run: dict, summary: dict) -> dict[str, str]:
    """Create four compact report plots and return base64 PNG data."""
    images: dict[str, str] = {}

    def store(name: str) -> None:
        buffer = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buffer, format="png", dpi=115)
        plt.close()
        images[name] = base64.b64encode(buffer.getvalue()).decode("ascii")

    empirical = [summary["coverage_by_confidence"][str(level)]["coverage"]["mean"]
                 for level in CONFIDENCE_LEVELS]
    plt.figure(figsize=(5.4, 3.5)); plt.plot(CONFIDENCE_LEVELS, empirical, "o-", label="held-out test")
    plt.plot([.75, 1], [.75, 1], "--", color="gray", label="ideal")
    plt.xlabel("Nominal confidence"); plt.ylabel("Empirical coverage"); plt.ylim(0, 1); plt.legend()
    plt.title("Calibration by nominal level"); store("calibration")

    frame = run["test"]
    covered = ((frame.true_spread_bps.to_numpy() >= run["spread_bounds"][.9][0]) &
               (frame.true_spread_bps.to_numpy() <= run["spread_bounds"][.9][1]))
    labels = [*sorted(frame.rating.unique()), "liquid", "illiquid"]
    vals = [covered[frame.rating.to_numpy() == label].mean() for label in sorted(frame.rating.unique())]
    vals += [covered[frame.trade_count.to_numpy() > 3].mean(), covered[frame.trade_count.to_numpy() <= 3].mean()]
    plt.figure(figsize=(7, 3.5)); plt.bar(labels, vals, color="#247b78"); plt.axhline(.9, ls="--", color="#bb5b38")
    plt.ylim(0, 1); plt.ylabel("90% interval coverage"); plt.title("Coverage by rating and liquidity"); store("groups")

    dates = frame.date.to_numpy()
    misses_static = ~covered
    misses_aci = run["aci_misses"]
    window = max(25, len(frame) // 20)
    rolling = lambda x: pd.Series(x.astype(float)).rolling(window, min_periods=window // 2).mean().to_numpy()
    plt.figure(figsize=(7, 3.5)); plt.plot(dates, 1 - rolling(misses_static), label="static conformal")
    plt.plot(dates, 1 - rolling(misses_aci), label="ACI")
    plt.axhline(.9, ls="--", color="gray"); plt.ylabel(f"Rolling coverage ({window} bonds)")
    plt.title("Coverage through test regime shift"); plt.legend(); store("time")

    output = run["outputs"][.9]
    take = np.linspace(0, len(frame) - 1, min(140, len(frame))).astype(int)
    actual = run["actual_price"][take]
    pred = output.price_point.to_numpy()[take]
    err_low = pred - output.price_low.to_numpy()[take]
    err_high = output.price_high.to_numpy()[take] - pred
    plt.figure(figsize=(5.4, 4)); plt.errorbar(actual, pred, yerr=[err_low, err_high], fmt=".", alpha=.55, ecolor="#a4b8b2")
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "--", color="#bb5b38")
    plt.xlabel("Actual clean price"); plt.ylabel("Predicted price"); plt.title("Predictions with 90% intervals"); store("predicted")
    return images


class _OneLineArgumentParser(argparse.ArgumentParser):
    """Report command-line errors without usage dumps or tracebacks."""

    def error(self, message: str) -> None:
        """Write one concise validation message and exit with argparse status 2."""
        self.exit(2, f"{self.prog}: error: {message}\n")


def run_full(seeds: int = 20, n_bonds: int = 5000, output_dir: str = "outputs") -> dict:
    """Run repeated-seed evaluation, write JSON and self-contained HTML report."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    primary = None
    for seed in range(seeds):
        run = fit_run(seed, GeneratorConfig(n_bonds=n_bonds))
        if seed == 0:
            primary = run
        test = run["test"]
        truth = test.true_spread_bps.to_numpy()
        row: dict = {"seed": seed, "model": run["model"].model_name}
        for confidence, (low, high) in run["spread_bounds"].items():
            suffix = int(confidence * 100)
            interval = interval_metrics(truth, low, high, confidence)
            row[f"coverage_{suffix}"] = interval["coverage"]
            row[f"width_{suffix}_bps"] = interval["mean_width"]
            row[f"pinball_{suffix}"] = interval["pinball_loss"]
            row[f"winkler_{suffix}"] = interval["winkler_score"]
            row[f"coverage_{suffix}_shift"] = float(np.mean(((truth >= low) & (truth <= high))[test.regime_shift]))
            row[f"group_coverage_{suffix}"] = group_coverage(test, (truth >= low) & (truth <= high))
        row["coverage_90_aci"] = float(1 - run["aci_misses"].mean())
        aci_covered = ~run["aci_misses"]
        row["aci_group_coverage_90"] = {
            "rating": {str(label): float(aci_covered[test.rating.to_numpy() == label].mean())
                       for label in np.unique(test.rating.to_numpy())},
            "liquidity": {str(label): float(aci_covered[
                np.where(test.trade_count.to_numpy() <= 3, "illiquid", "liquid") == label].mean())
                for label in np.unique(np.where(test.trade_count.to_numpy() <= 3, "illiquid", "liquid"))}}
        row["coverage_90_shift"] = float(np.mean(((truth >= run["spread_bounds"][.9][0]) &
                                                    (truth <= run["spread_bounds"][.9][1]))[test.regime_shift]))
        row["coverage_90_aci_shift"] = float(1 - run["aci_misses"][test.regime_shift.to_numpy()].mean())
        point = run["outputs"][.9].price_point.to_numpy()
        errors = point_metrics(np.column_stack((run["actual_price"], truth)),
                       np.column_stack((point, run["prediction"])))
        row.update(errors)
        records.append(row)
        print(f"seed {seed + 1:02d}/{seeds}: {run['model'].model_name}, 90% static={row['coverage_90']:.3f}, ACI={row['coverage_90_aci']:.3f}")
    assert primary is not None
    table = pd.DataFrame(records)
    metrics: dict = {"environment": {"python": __import__("sys").version.split()[0], "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": __import__("sklearn").__version__,
        "scipy": __import__("scipy").__version__, "matplotlib": __import__("matplotlib").__version__},
        "assumptions": {"bonds_per_seed": n_bonds, "seeds": seeds, "split": "60/20/20 temporal; 2023 test shifted +125 bps",
                        "noise": "heteroskedastic Student-t(5)", "data": "synthetic; per seed"},
        "coverage_by_confidence": {}, "seed_results": records,
        "summary": {}}
    for confidence in CONFIDENCE_LEVELS:
        suffix = int(confidence * 100)
        metrics["coverage_by_confidence"][str(confidence)] = {}
        for metric in (f"coverage_{suffix}", f"width_{suffix}_bps", f"pinball_{suffix}", f"winkler_{suffix}"):
            values = table[metric]
            metrics["coverage_by_confidence"][str(confidence)][metric.removesuffix(f"_{suffix}")] = {
                "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    for key in ("coverage_90_aci", "coverage_90_shift", "coverage_90_aci_shift", "mae_price", "rmse_price", "mae_bps", "rmse_bps"):
        metrics["summary"][key] = {"mean": float(table[key].mean()),
            "std": float(table[key].std(ddof=1)) if len(table) > 1 else 0.0}
    metrics["summary"]["model_choices"] = table.model.value_counts().to_dict()
    metrics["shift_coverage_by_confidence"] = {
        str(confidence): {"static_mean": float(table[f"coverage_{int(confidence * 100)}_shift"].mean()),
            "static_std": float(table[f"coverage_{int(confidence * 100)}_shift"].std(ddof=1)) if len(table) > 1 else 0.0}
        for confidence in CONFIDENCE_LEVELS}
    metrics["group_coverage_by_confidence"] = {}
    for confidence in CONFIDENCE_LEVELS:
        suffix = int(confidence * 100)
        group_result: dict[str, dict[str, dict[str, float]]] = {}
        for group_name in ("rating", "liquidity"):
            values_by_label: dict[str, list[float]] = {}
            for record in records:
                for label, value in record[f"group_coverage_{suffix}"][group_name].items():
                    values_by_label.setdefault(label, []).append(value)
            group_result[group_name] = {label: {"mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
                for label, values in values_by_label.items()}
        metrics["group_coverage_by_confidence"][str(confidence)] = group_result
    metrics["aci_group_coverage_90"] = {}
    for group_name in ("rating", "liquidity"):
        values_by_label: dict[str, list[float]] = {}
        for record in records:
            for label, value in record["aci_group_coverage_90"][group_name].items():
                values_by_label.setdefault(label, []).append(value)
        metrics["aci_group_coverage_90"][group_name] = {
            label: {"mean": float(np.mean(values)),
                   "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
            for label, values in values_by_label.items()}
    metrics["baselines_seed_0"] = _baseline_metrics(primary)
    metrics["runtime_seconds"] = time.perf_counter() - started
    images = _plot_images(primary, metrics)
    metrics["report_plot_names"] = list(images)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    sections = "".join(f'<section><h2>{name.title()}</h2><img alt="{name}" src="data:image/png;base64,{data}"></section>' for name, data in images.items())
    report_metrics = {"summary": metrics["summary"], "coverage_by_confidence": metrics["coverage_by_confidence"],
                      "shift_coverage_by_confidence": metrics["shift_coverage_by_confidence"],
                      "group_coverage_by_confidence": metrics["group_coverage_by_confidence"],
                      "aci_group_coverage_90": metrics["aci_group_coverage_90"]}
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Illiquid Bond Valuation Report</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1c302d}}h1{{border-bottom:3px solid #247b78;padding-bottom:.5rem}}section{{display:inline-block;vertical-align:top;margin:1rem;max-width:48%}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse}}td,th{{border:1px solid #b8c5c1;padding:.45rem .7rem;text-align:right}}</style><h1>Illiquid Bond Valuation with Calibrated Uncertainty</h1><p>{seeds} deterministic seeds; {n_bonds} synthetic bonds per seed; held-out 2023 test period contains a +125 bps regime shift. Coverage below is post-shift and should not be read as exchangeable coverage.</p><p>Runtime: {metrics['runtime_seconds']:.1f} seconds. Selected model: {metrics['summary']['model_choices']}</p>{sections}<h2>Metrics</h2><pre>{json.dumps(report_metrics, indent=2)}</pre><h2>Baselines (seed 0)</h2><pre>{json.dumps(metrics['baselines_seed_0'], indent=2)}</pre></html>'''
    (output / "report.html").write_text(html, encoding="utf-8")
    summary = table[["coverage_80", "coverage_90", "coverage_95", "coverage_90_aci", "mae_price", "mae_bps"]].agg(["mean", "std"])
    print("\nRepeated-seed summary (mean / std)")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nCompleted in {metrics['runtime_seconds']:.1f}s; report: {output / 'report.html'}; metrics: {output / 'metrics.json'}")
    return metrics


def main() -> None:
    """Parse command-line options and run a quote or evaluation."""
    parser = _OneLineArgumentParser(description="Illiquid bond valuation with calibrated uncertainty")
    parser.add_argument("--full", action="store_true", help="run the repeated-seed evaluation")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n-bonds", type=int, default=5000)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--rating")
    parser.add_argument("--sector", default="NBFC")
    parser.add_argument("--tenor", type=float)
    parser.add_argument("--coupon", type=float, help="coupon in percent, from 0 to 100")
    parser.add_argument("--issue-size", type=float)
    parser.add_argument("--days-since-trade", type=int, default=120)
    args = parser.parse_args()
    try:
        if args.full:
            run_full(args.seeds, args.n_bonds, args.output)
            return
        if None in (args.rating, args.tenor, args.coupon, args.issue_size):
            parser.error("provide rating, tenor, coupon, and issue-size, or use --full")
        coupon_rate = args.coupon / 100
        validate_quote_inputs(args.rating, args.sector, args.tenor, coupon_rate,
                              args.issue_size, args.days_since_trade)
        result = quote(fit_run(), args.rating, args.sector, args.tenor, coupon_rate,
                       args.issue_size, args.days_since_trade)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()