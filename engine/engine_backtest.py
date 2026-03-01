from collections.abc import AsyncGenerator

import pandas as pd

from engine.engine_base import EngineBase


class EngineBacktest(EngineBase):
    def __init__(self, dataset: pd.DataFrame, symbol: str) -> None:
        self.dataset = dataset
        self.symbol = symbol

    async def get_stream(self) -> AsyncGenerator[tuple, None]:
        timestamp_ms = (
            self.dataset.index.to_numpy().astype("datetime64[ms]").astype("int64")
        )
        market_data = self.dataset.to_numpy()

        for i in range(len(timestamp_ms)):
            row = market_data[i]

            # (symbol, timestamp_ms, open, high, low, close, volume)
            yield (self.symbol, timestamp_ms[i], *row)
