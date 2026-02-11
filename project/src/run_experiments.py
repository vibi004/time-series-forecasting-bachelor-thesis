import time
import pandas as pd
from pathlib import Path

from splitting import rolling_splits
from utils import append_df_to_csv
from resource_monitor import ResourceMonitor


def run_rolling_and_save(
    ts: pd.DataFrame,
    dataset_name: str,
    model,
    horizons,
    train_size: int,
    test_size: int,
    step_size: int,
    out_dir: str = "outputs",
    overwrite: bool = True,
    verbose: bool = True,
    print_every: int = 1,
    min_print_sec: float = 0.0,
):
    """Run rolling forecasting, save predictions, and log runtime/resource metrics."""
    out_dir = Path(out_dir)
    pred_base = out_dir / "predictions" / dataset_name / model.name
    metrics_path = out_dir / "run_metrics.csv"
    pred_base.mkdir(parents=True, exist_ok=True)

    horizons = list(horizons)
    max_h = max(horizons)

    def _fmt_sec(s: float) -> str:
        if s < 60:
            return f"{s:.1f}s"
        m = int(s // 60)
        r = s - 60 * m
        if m < 60:
            return f"{m}m {r:.0f}s"
        h = int(m // 60)
        m2 = m - 60 * h
        return f"{h}h {m2}m"

    # Reset prediction files and remove old metric rows for the same dataset/model.
    if overwrite:
        for h in horizons:
            p = pred_base / f"h{h}.csv"
            if p.exists():
                p.unlink()

        if metrics_path.exists() and metrics_path.stat().st_size > 0:
            old = pd.read_csv(metrics_path)
            if "dataset" in old.columns and "model" in old.columns:
                old = old[old["dataset"].astype(str) != "dataset"]
                keep_mask = ~(
                    (old["dataset"].astype(str) == str(dataset_name)) &
                    (old["model"].astype(str) == str(model.name))
                )
                old.loc[keep_mask].to_csv(metrics_path, index=False)
            else:
                metrics_path.write_text("")

    metrics_rows = []

    splits = list(rolling_splits(ts, train_size, test_size, step_size))
    total_splits = len(splits)

    if verbose:
        print(
            f"[run_rolling_and_save] dataset={dataset_name} model={model.name} "
            f"| total_splits={total_splits} | horizons={horizons} | max_h={max_h}"
        )

    run_t0 = time.perf_counter()
    last_print_t = 0.0
    split_durations = []

    for split_idx, split in enumerate(splits, start=1):
        split_t0 = time.perf_counter()

        y_train = split.train["y"]
        y_test_full = split.test["y"]
        if len(y_test_full) == 0:
            continue

        origin_date = y_train.index[-1]

        mon_train = ResourceMonitor()
        mon_train.start(); mon_train.sample()
        t0 = time.perf_counter()
        model.fit(y_train)
        train_time = time.perf_counter() - t0
        mon_train.sample()
        train_res = mon_train.stop()

        used_path = "SLOW"
        computed_h = []
        pred_time_shared = None
        pred_res_shared = None

        # If available, compute forecasts up to max_h once and reuse for all horizons.
        if hasattr(model, "predict_multi"):
            used_path = "FAST"
            mon_pred = ResourceMonitor()
            mon_pred.start(); mon_pred.sample()
            t1 = time.perf_counter()
            y_pred_max = model.predict_multi(max_h)
            pred_time_shared = time.perf_counter() - t1
            mon_pred.sample()
            pred_res_shared = mon_pred.stop()

            for h in horizons:
                if len(y_test_full) < h:
                    continue

                date_h = y_test_full.index[h - 1]
                true_h = float(y_test_full.iloc[h - 1])
                pred_h = float(y_pred_max[h - 1])

                append_df_to_csv(
                    pd.DataFrame({"date": [date_h], "true_y": [true_h], "predicted_y": [pred_h]}),
                    str(pred_base / f"h{h}.csv"),
                )

                metrics_rows.append({
                    "dataset": dataset_name,
                    "model": model.name,
                    "origin_date": origin_date,
                    "horizon": h,
                    "train_time_s": train_time,
                    "predict_time_s": pred_time_shared,
                    "train_avg_rss_mb": train_res["avg_rss_mb"],
                    "train_peak_rss_mb": train_res["peak_rss_mb"],
                    "pred_avg_rss_mb": pred_res_shared["avg_rss_mb"],
                    "pred_peak_rss_mb": pred_res_shared["peak_rss_mb"],
                })
                computed_h.append(h)

        else:
            for h in horizons:
                if len(y_test_full) < h:
                    continue

                mon_pred = ResourceMonitor()
                mon_pred.start(); mon_pred.sample()
                t1 = time.perf_counter()
                y_pred_full = model.predict(h)
                pred_time = time.perf_counter() - t1
                mon_pred.sample()
                pred_res = mon_pred.stop()

                date_h = y_test_full.index[h - 1]
                true_h = float(y_test_full.iloc[h - 1])
                pred_h = float(y_pred_full[-1])

                append_df_to_csv(
                    pd.DataFrame({"date": [date_h], "true_y": [true_h], "predicted_y": [pred_h]}),
                    str(pred_base / f"h{h}.csv"),
                )

                metrics_rows.append({
                    "dataset": dataset_name,
                    "model": model.name,
                    "origin_date": origin_date,
                    "horizon": h,
                    "train_time_s": train_time,
                    "predict_time_s": pred_time,
                    "train_avg_rss_mb": train_res["avg_rss_mb"],
                    "train_peak_rss_mb": train_res["peak_rss_mb"],
                    "pred_avg_rss_mb": pred_res["avg_rss_mb"],
                    "pred_peak_rss_mb": pred_res["peak_rss_mb"],
                })
                computed_h.append(h)

        split_dt = time.perf_counter() - split_t0
        split_durations.append(split_dt)

        recent = split_durations[-10:]
        avg_recent = sum(recent) / len(recent)
        eta = (total_splits - split_idx) * avg_recent
        elapsed = time.perf_counter() - run_t0

        do_print = verbose and (split_idx % print_every == 0)
        if min_print_sec > 0:
            now = time.perf_counter()
            if (now - last_print_t) < min_print_sec:
                do_print = False
            else:
                last_print_t = now

        if do_print:
            pred_info = f"pred={_fmt_sec(pred_time_shared)}" if used_path == "FAST" else f"pred=per-h({len(computed_h)})"
            print(
                f"[{split_idx}/{total_splits}] {used_path} "
                f"| origin={origin_date} "
                f"| train={_fmt_sec(train_time)} {pred_info} "
                f"| split={_fmt_sec(split_dt)} "
                f"| elapsed={_fmt_sec(elapsed)} ETA={_fmt_sec(eta)} "
                f"| horizons_done={computed_h}"
            )

    metrics_df = pd.DataFrame(metrics_rows)
    append_df_to_csv(metrics_df, str(metrics_path))

    if verbose:
        total_time = time.perf_counter() - run_t0
        print(f"[run_rolling_and_save] DONE in {_fmt_sec(total_time)} | rows={len(metrics_df)} | metrics={metrics_path}")

    return metrics_df
