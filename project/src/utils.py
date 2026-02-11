from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def ensure_parent_dir(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def append_df_to_csv(df: pd.DataFrame, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    write_header = (not path.exists()) or (path.stat().st_size == 0)
    df.to_csv(path, mode="a", header=write_header, index=False)


def plot_true_vs_pred(df_pred: pd.DataFrame, title: str, style: dict):
    x = pd.to_datetime(df_pred["date"])
    y_true = df_pred["true_y"].values
    y_pred = df_pred["predicted_y"].values

    plt.figure(figsize=(12,4))
    plt.plot(
        x, y_true,
        label=style["true_label"],
        linewidth=style["lw_true"],
        color=style["true_color"],
    )
    plt.plot(
        x, y_pred,
        label=style["pred_label"],
        linewidth=style["lw_pred"],
        color=style["pred_color"],
        alpha=style["alpha_pred"],
    )
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()