# src/splitting.py
from dataclasses import dataclass
import pandas as pd

@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame

def rolling_splits(df: pd.DataFrame, train_size: int, test_size: int, step_size: int):
    n = len(df)
    start = 0

    while True:
        train_end = start + train_size
        test_end = train_end + test_size

        if test_end > n:
            break

        train = df.iloc[start:train_end].copy()
        test = df.iloc[train_end:test_end].copy()

        yield Split(train=train, test=test)

        start += step_size
