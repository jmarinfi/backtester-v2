import asyncio
from datetime import datetime
from typing import Any

import nest_asyncio
import optuna
import pandas as pd

from broker import BrokerBase
from engine import EngineBacktest
from exchange import ExchangeSimulated
from models import PeriodType
from orquestrators.walk_forward_base import WalkForwardBase
from strategies import StrategyBase
from strategies.strategy_spread_pairs_pair_a import StrategySpreadPairsPairA
from strategies.strategy_spread_pairs_pair_b import StrategySpreadPairsPairB
from utils import get_logger

logger = get_logger(
    __name__,
    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_walk_forward_spread_pairs.log",
)

nest_asyncio.apply()


class WalkForwardSpreadPairs(WalkForwardBase):
    def __init__(
        self,
        n_periods_train: int,
        n_periods_test: int,
        period_type: PeriodType,
        data: pd.DataFrame,
        strategy_class_a: type[StrategyBase],
        strategy_class_b: type[StrategyBase],
    ) -> None:
        super().__init__(
            n_periods_train, n_periods_test, period_type, data, strategy_class_a
        )
        self.strategy_class_b = strategy_class_b

    async def run(self) -> dict[str, float]:
        for sequence in self.generate_sequences(self.data):
            train, test = sequence

            # Se optimizan ambas estrategias en conjunto
            def objective(trial: optuna.Trial) -> float:
                zscore_lower = trial.suggest_float("zscore_lower", 1.0, 5.0, step=0.5)
                zscore_upper = trial.suggest_float("zscore_upper", 1.0, 5.0, step=0.5)
                zscore_sl_lower = trial.suggest_float(
                    "zscore_sl_lower", 1.0, 5.0, step=0.5
                )
                zscore_sl_upper = trial.suggest_float(
                    "zscore_sl_upper", 1.0, 5.0, step=0.5
                )
                rolling_window = trial.suggest_int("rolling_window", 5, 100, step=5)

                async def run_backtest():
                    exchange_a = ExchangeSimulated(cash=100, commision_pct=0.001)
                    broker_a = BrokerBase(exchange_a)
                    engine_a = EngineBacktest(train, "BTC/USDT:USDT")
                    strategy_a = StrategySpreadPairsPairA(
                        broker_a,
                        engine_a,
                        zscore_lower,
                        zscore_upper,
                        zscore_sl_lower,
                        zscore_sl_upper,
                        rolling_window,
                    )

                    exchange_b = ExchangeSimulated(cash=100, commision_pct=0.001)
                    broker_b = BrokerBase(exchange_b)
                    engine_b = EngineBacktest(train, "SOL/USDT:USDT")
                    strategy_b = StrategySpreadPairsPairB(
                        broker_b,
                        engine_b,
                        zscore_lower,
                        zscore_upper,
                        zscore_sl_lower,
                        zscore_sl_upper,
                        rolling_window,
                    )

                    await strategy_a.run_strategy()
                    metrics_a = await strategy_a.broker.get_metrics()
                    if metrics_a:
                        for key, value in metrics_a.items():
                            trial.set_user_attr(f"A_{key}", value)

                    await strategy_b.run_strategy()
                    metrics_b = await strategy_b.broker.get_metrics()
                    if metrics_b:
                        for key, value in metrics_b.items():
                            trial.set_user_attr(f"B_{key}", value)

                    total_pnl = (
                        metrics_a["total_pnl"]
                        + metrics_b["total_pnl"]
                        + metrics_a["unrealized_pnl"]
                        + metrics_b["unrealized_pnl"]
                    )
                    total_trades = metrics_a["total_trades"] + metrics_b["total_trades"]
                    max_drawdown = max(
                        metrics_a["max_drawdown"], metrics_b["max_drawdown"]
                    )

                    return total_pnl * total_trades / max(max_drawdown, 1)

                return asyncio.run(run_backtest())

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=30)
            best_params = study.best_params

            logger.info(f"Best parameters: {best_params}")
            logger.info(f"Best value: {study.best_value}")
            logger.info(f"Metrics: {study.best_trial.user_attrs}")

            # Se obtienen las instancias conlos parámetros optimizados
            strategy_a = StrategySpreadPairsPairA.init_strategy(best_params, test)
            strategy_b = StrategySpreadPairsPairB.init_strategy(best_params, test)

            # Se ejecutan las estrategias con los parámetros optimizados y los datos de test
            await strategy_a.run_strategy()
            await strategy_b.run_strategy()

            # Se guardan las métricas de la iteración
            metrics_iteration_a = await strategy_a.broker.get_metrics()
            if metrics_iteration_a:
                self.metrics.append(metrics_iteration_a)

            metrics_iteration_b = await strategy_b.broker.get_metrics()
            if metrics_iteration_b:
                self.metrics.append(metrics_iteration_b)

            # Se finaliza y limpia el estado
            strategy_a.stop_strategy()
            await strategy_a.broker.reset()

            strategy_b.stop_strategy()
            await strategy_b.broker.reset()

        return self.get_global_metrics()

    @classmethod
    def optimize_spread_pairs(
        cls,
        period_type: PeriodType,
        data: pd.DataFrame,
        strategy_class_a: type[StrategyBase],
        strategy_class_b: type[StrategyBase],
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

            async def run_walk_forward_spread_pairs() -> float:
                wf = cls(
                    n_periods_train=n_periods_train,
                    n_periods_test=n_periods_test,
                    period_type=period_type,
                    data=data,
                    strategy_class_a=strategy_class_a,
                    strategy_class_b=strategy_class_b,
                )

                global_metrics = await wf.run()

                return global_metrics["total_trades"] * global_metrics["sharpe_ratio"]

            return asyncio.run(run_walk_forward_spread_pairs())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=30)

        logger.info(f"Best params: {study.best_params}")
        logger.info(f"Best value: {study.best_value}")
        logger.info("-----------------------------------------------")

        return study.best_params
