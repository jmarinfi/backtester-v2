from collections.abc import AsyncGenerator

import pandas as pd

from engine.engine_base import EngineBase


class EngineBacktest(EngineBase):
    def __init__(self, datasets: dict[str, pd.DataFrame]) -> None:
        self.datasets = datasets
        self.symbols = list(datasets.keys())

    async def get_stream(self) -> AsyncGenerator[tuple, None]:
        dfs: list[pd.DataFrame] = []
        for symbol, df in self.datasets.items():
            df_temp = df.copy()
            df_temp["symbol"] = symbol
            dfs.append(df_temp)

        combined_df = pd.concat(dfs).sort_index()

        timestamp_ms = (
            combined_df.index.to_numpy().astype("datetime64[ms]").astype("int64")
        )
        symbols_array = combined_df["symbol"].to_numpy()
        market_data = combined_df.drop(columns=["symbol"]).to_numpy()

        for i in range(len(timestamp_ms)):
            # (symbol, timestamp_ms, open, high, low, close, volume)
            yield (symbols_array[i], timestamp_ms[i], *market_data[i])
