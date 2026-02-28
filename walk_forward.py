from datetime import timedelta
from enum import Enum

import pandas as pd


class PeriodType(str, Enum):
    DAY = "day"
    HOR = "hour"


class WalkForward:
    def __init__(
        self, n_periods_train: int, n_periods_test: int, period_type: PeriodType
    ) -> None:
        self.n_periods_train = n_periods_train
        self.n_periods_test = n_periods_test
        self.period_type = period_type

    def _get_timedelta(self, n_periods: int) -> timedelta:
        return (
            timedelta(days=n_periods)
            if self.period_type == PeriodType.DAY
            else timedelta(hours=n_periods)
        )

    def generate_sequences(
        self, data: pd.DataFrame
    ) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        intervals = []

        date_range = pd.date_range(
            start=data.index.min(),
            end=data.index.max(),
            freq=self._get_timedelta(self.n_periods_test),
        )

        for interval_init in date_range:
            init_train = interval_init
            init_test = interval_init + self._get_timedelta(self.n_periods_train)
            end_test = init_test + self._get_timedelta(self.n_periods_test)

            if end_test - self._get_timedelta(1) > data.index.max():
                print(
                    f"Se llegó al final. Fecha divisoria: {interval_init}. Máxima fecha: {data.index.max()}"
                )
                break

            train_data = data[(data.index >= init_train) & (data.index < init_test)]
            test_data = data[(data.index >= init_test) & (data.index < end_test)]

            intervals.append((train_data, test_data))

        return intervals
