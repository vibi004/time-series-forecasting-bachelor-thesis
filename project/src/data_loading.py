import pandas as pd
from pathlib import Path


def load_bank_daily_timeseries(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"], errors="coerce")
    df["Transaction_Amount"] = pd.to_numeric(df["Transaction_Amount"], errors="coerce")
    df = df.dropna(subset=["Transaction_Date", "Transaction_Amount"]).copy()

    daily = (
        df.groupby(df["Transaction_Date"].dt.date)["Transaction_Amount"]
        .sum()
        .rename("y")
        .to_frame()
    )
    daily.index = pd.to_datetime(daily.index)

    daily = daily.asfreq("D")
    daily["y"] = daily["y"].fillna(0.0)

    return daily


def load_energy_timeseries(path: str, target_col: str = "RRP") -> pd.DataFrame:
    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=["date", target_col]).copy()

    ts = df.sort_values("date").set_index("date")[[target_col]].rename(columns={target_col: "y"})
    ts = ts.asfreq("D")
    ts["y"] = ts["y"].interpolate(limit_direction="both")

    return ts

def load_spx_timeseries(path: str, target_col: str = "Close") -> pd.DataFrame:
    df = pd.read_csv(path)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=["Date", target_col]).copy()

    ts = df.sort_values("Date").set_index("Date")[[target_col]].rename(columns={target_col: "y"})
    ts = ts.asfreq("B")
    ts["y"] = ts["y"].interpolate(limit_direction="both")

    return ts

def load_predictions(dataset: str, model_name: str, horizon: int, out_dir):
    path = Path(out_dir) / "predictions" / dataset / model_name / f"h{horizon}.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date"]), path

