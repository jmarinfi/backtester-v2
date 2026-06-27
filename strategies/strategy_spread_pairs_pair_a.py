import asyncio
from collections import deque
from datetime import datetime
from typing import Any

import numpy as np
import optuna
import pandas as pd

from broker.broker_base import BrokerBase
from engine.engine_backtest import EngineBacktest
from exchange import ExchangeSimulated
from models import OrderCreate, OrderDirection, OrderType, Trade
from strategies.strategy_base import StrategyBase
from utils.logger import get_logger

logger = get_logger(
    __name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_strategy.log"
)


class StrategySpreadPairsPairA(StrategyBase):
    def __init__(
        self,
        broker: BrokerBase,
        engine: EngineBacktest,
        zscore_lower: float,
        zscore_upper: float,
        zscore_sl_lower: float,
        zscore_sl_upper: float,
        rolling_window: int,
    ):
        super().__init__(broker, engine)
        self.zscore_lower = zscore_lower
        self.zscore_upper = zscore_upper
        self.zscore_sl_lower = zscore_sl_lower
        self.zscore_sl_upper = zscore_sl_upper
        self.rolling_window = rolling_window

        self.position_entry_pct = 0.245
        self.is_long_open = False
        self.is_short_open = False
        self.spreads_buffer: deque[float] = deque(maxlen=rolling_window)

    @classmethod
    def init_strategy(
        cls, params: dict[str, Any], data: pd.DataFrame
    ) -> StrategySpreadPairsPairA:
        exchange = ExchangeSimulated(cash=100, commision_pct=0.001)
        broker = BrokerBase(exchange)
        engine = EngineBacktest(data, "BTC/USDT:USDT")

        return cls(
            broker,
            engine,
            params["zscore_lower"],
            params["zscore_upper"],
            params["zscore_sl_lower"],
            params["zscore_sl_upper"],
            params["rolling_window"],
        )

    @classmethod
    def optimize(cls, data: pd.DataFrame) -> dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            zscore_lower = trial.suggest_float("zscore_lower", 1.0, 5.0, step=0.5)
            zscore_upper = trial.suggest_float("zscore_upper", 1.0, 5.0, step=0.5)
            zscore_sl_lower = trial.suggest_float("zscore_sl_lower", 1.0, 5.0, step=0.5)
            zscore_sl_upper = trial.suggest_float("zscore_sl_upper", 1.0, 5.0, step=0.5)
            rolling_window = trial.suggest_int("rolling_window", 5, 100, step=5)

            async def run_backtest():
                exchange = ExchangeSimulated(cash=100, commision_pct=0.001)
                broker = BrokerBase(exchange)
                engine = EngineBacktest(data, "BTC/USDT:USDT")
                strategy = cls(
                    broker,
                    engine,
                    zscore_lower,
                    zscore_upper,
                    zscore_sl_lower,
                    zscore_sl_upper,
                    rolling_window,
                )

                await strategy.run_strategy()
                metrics = await strategy.broker.get_metrics()

                if metrics:
                    for key, value in metrics.items():
                        trial.set_user_attr(key, value)

                total_trades: float = metrics["total_trades"]
                sharpe_ratio: float = metrics["sharpe_ratio"]

                return total_trades * sharpe_ratio

            return asyncio.run(run_backtest())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=30)
        best_params = study.best_params

        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best value: {study.best_value}")
        logger.info(f"Metrics: {study.best_trial.user_attrs}")
        logger.info("----------------------------------------------------------")

        return best_params

    async def _generate_indicators(self, bar: tuple) -> float:
        # (symbol, timestamp_ms, spread)
        spread = bar[7]
        self.spreads_buffer.append(spread)

        zscore = 0.0
        if len(self.spreads_buffer) == self.rolling_window:
            spreads_array = np.asarray(self.spreads_buffer)
            mean = spreads_array.mean()
            std = spreads_array.std()

            if std > 0:
                zscore = (spread - mean) / std

        return zscore

    def should_long(self, bar: tuple, indicators: float) -> bool:
        zscore = indicators
        return not self.is_long_open and zscore < -self.zscore_lower

    def should_short(self, bar: tuple, indicators: float) -> bool:
        zscore = indicators
        return not self.is_short_open and zscore > self.zscore_upper

    def should_close_long(self, trade: Trade, bar: tuple, indicators: float) -> bool:
        zscore = indicators

        if self.is_long_open:
            # Take profit
            if zscore > 0:
                return True

            # Stop loss
            if zscore <= -self.zscore_sl_lower:
                return True

        return False

    def should_close_short(self, trade: Trade, bar: tuple, indicators: float) -> bool:
        zscore = indicators

        if self.is_short_open:
            # Take profit
            if zscore < 0:
                return True

            # Stop loss
            if zscore >= self.zscore_sl_upper:
                return True

        return False

    async def open_position(self, symbol: str, order_direction: OrderDirection) -> None:
        order = OrderCreate(
            symbol=symbol,
            type=OrderType.MARKET,
            direction=order_direction,
            amount_base=await self.broker.get_size_position(
                symbol, self.position_entry_pct
            ),
            price=None,
        )

        await self.broker.open_trade(order)

        if order_direction == OrderDirection.BUY:
            self.is_long_open = True
        else:
            self.is_short_open = True

    async def close_position(self, trade: Trade) -> None:
        await self.broker.close_trade(trade, OrderType.MARKET)

        if trade.direction == OrderDirection.BUY:
            self.is_long_open = False
        else:
            self.is_short_open = False

    def stop_strategy(self) -> None: ...
