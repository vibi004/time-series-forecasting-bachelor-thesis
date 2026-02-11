import pandas as pd

def make_supervised_features(df: pd.DataFrame, target_col: str, lags, rolling_windows):
    x = pd.DataFrame(index=df.index)

    for l in lags:
        x[f"lag_{l}"] = df[target_col].shift(l)

    for w in rolling_windows:
        x[f"roll_mean_{w}"] = df[target_col].shift(1).rolling(w).mean()
        x[f"roll_std_{w}"] = df[target_col].shift(1).rolling(w).std()

    return x
