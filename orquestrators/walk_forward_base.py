import asyncio
from datetime import datetime, timedelta
from typing import Any

import nest_asyncio
import optuna
import pandas as pd

from models import PeriodType
from strategies import StrategyBase
from utils import get_logger

logger = get_logger(
    __name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_walk_forward.log"
)

nest_asyncio.apply()


class WalkForwardBase:
    def __init__(
        self,
        n_periods_train: int,
        n_periods_test: int,
        period_type: PeriodType,
        data: pd.DataFrame,
        strategy_class: type[StrategyBase],
    ) -> None:
        self.n_periods_train = n_periods_train
        self.n_periods_test = n_periods_test
        self.period_type = period_type
        self.data = data
        self.strategy_class = strategy_class

        self.metrics: list[dict[str, float]] = []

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

    async def run(self) -> dict[str, float]:
        for sequence in self.generate_sequences(self.data):
            train, test = sequence

            # Se optimizan los parámetros de la estrategia con los datos de entrenamiento
            params = self.strategy_class.optimize(train)

            # Se obtiene una instancia de la estrategia con los parámetros optimizados con los datos de prueba
            strategy = self.strategy_class.init_strategy(params, test)

            # Se ejecuta la estrategia con los parámetros ajustados y los datos de prueba
            await strategy.run_strategy()

            # Se guardan las métricas de la iteración
            metrics_iteration = await strategy.broker.get_metrics()
            if metrics_iteration:
                self.metrics.append(metrics_iteration)

            # Se finaliza y limpia el estado
            strategy.stop_strategy()
            await strategy.broker.reset()

        # Se calculan y devuelven las métricas
        return self.get_global_metrics()

    @classmethod
    def optimize(
        cls,
        period_type: PeriodType,
        data: pd.DataFrame,
        strategy_class: type[StrategyBase],
        n_periods_train_range: tuple[int, int, int],
        n_periods_test_range: tuple[int, int, int],
    ) -> dict[str, Any]:

        def objective(trial: optuna.Trial) -> float:
            n_periods_train = trial.suggest_int(
                "n_periods_train",
                n_periods_train_range[0],
                n_periods_train_range[1],
                step=n_periods_train_range[2],
            )
            n_periods_test = trial.suggest_int(
                "n_periods_test",
                n_periods_test_range[0],
                n_periods_test_range[1],
                step=n_periods_test_range[2],
            )

            async def run_walk_forward() -> float:
                wf = cls(
                    n_periods_train=n_periods_train,
                    n_periods_test=n_periods_test,
                    period_type=period_type,
                    data=data,
                    strategy_class=strategy_class,
                )

                global_metrics = await wf.run()

                return global_metrics["sharpe_ratio"]

            return asyncio.run(run_walk_forward())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=30)

        logger.info(f"Best params: {study.best_params}")
        logger.info(f"Best value: {study.best_value}")
        logger.info("------------------------------------------------------------")

        return study.best_params

    def get_global_metrics(self) -> dict[str, float]:
        if not self.metrics:
            return {}

        global_metrics = {}
        num_iteraciones = len(self.metrics)

        keys_to_sum = [
            "total_trades",
            "open_trades",
            "unrealized_pnl",
            "total_pnl",
            "total_commision",
            "gross_profit",
            "gross_loss",
        ]
        keys_to_avg = [
            "win_rate",
            "avg_pnl",
            "profit_factor",
            "max_drawdown",
            "sharpe_ratio",
            "sortino_ratio",
        ]

        # Para max_pnl y min_pnl tomamos el valor máximo y mínimo global respectivamente
        global_metrics["max_pnl"] = max(m.get("max_pnl", 0) for m in self.metrics)
        global_metrics["min_pnl"] = min(m.get("min_pnl", 0) for m in self.metrics)

        for key in keys_to_sum:
            global_metrics[key] = sum(m.get(key, 0) for m in self.metrics)

        for key in keys_to_avg:
            global_metrics[key] = (
                sum(m.get(key, 0) for m in self.metrics) / num_iteraciones
            )

        return global_metrics
