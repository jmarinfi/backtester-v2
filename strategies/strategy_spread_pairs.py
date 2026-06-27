import asyncio
import math
import statistics
from collections import deque
from datetime import datetime
from typing import Any

import optuna
import pandas as pd

from broker import BrokerBase
from engine import EngineBacktest, EngineBase
from exchange import ExchangeSimulated
from models import OrderCreate, OrderDirection, OrderType, Trade
from strategies.strategy_base import StrategyBase
from utils.logger import get_logger

logger = get_logger(
    __name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_strategy.log"
)


class StrategySpreadPairs(StrategyBase):
    def __init__(
        self,
        broker: BrokerBase,
        engine: EngineBase,
        zscore_lower: float,
        zscore_upper: float,
        zscore_sl_lower: float,
        zscore_sl_upper: float,
        rolling_window: int,
        symbol_a: str,
        symbol_b: str,
    ) -> None:
        super().__init__(broker, engine)

        self.zscore_lower = zscore_lower
        self.zscore_upper = zscore_upper
        self.zscore_sl_lower = zscore_sl_lower
        self.zscore_sl_upper = zscore_sl_upper
        self.rolling_window = rolling_window
        self.symbol_a = symbol_a
        self.symbol_b = symbol_b

        self.position_entry_pct = 0.245

        self.pending_bars: dict[int, float] = {}
        self.spreads: deque[float] = deque(maxlen=rolling_window)
        self.is_long_spread: bool = False
        self.is_short_spread: bool = False
        self.trade_a: Trade | None = None
        self.trade_b: Trade | None = None

    @classmethod
    def init_strategy(
        cls,
        params: dict[str, Any],
        data: dict[str, pd.DataFrame],
        cash: float,
        commision_pct: float,
    ) -> "StrategySpreadPairs":
        exchange = ExchangeSimulated(cash=cash, commision_pct=commision_pct)
        broker = BrokerBase(exchange)
        engine = EngineBacktest(data)

        symbols = data.keys()
        if len(symbols) != 2:
            raise Exception("Esta estrategia sólo permite dos símbolos.")

        symbol_a, symbol_b = symbols

        return cls(
            broker,
            engine,
            params["zscore_lower"],
            params["zscore_upper"],
            params["zscore_sl_lower"],
            params["zscore_sl_upper"],
            params["rolling_window"],
            symbol_a,
            symbol_b,
        )

    @classmethod
    def optimize(
        cls, data: dict[str, pd.DataFrame], cash: float, commision_pct: float
    ) -> dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            params: dict[str, Any] = {}
            params["zscore_lower"] = trial.suggest_float(
                "zscore_lower", 1.0, 5.0, step=0.5
            )
            params["zscore_upper"] = trial.suggest_float(
                "zscore_upper", 1.0, 5.0, step=0.5
            )
            params["zscore_sl_lower"] = trial.suggest_float(
                "zscore_sl_lower", params["zscore_lower"], 8.0, step=0.5
            )
            params["zscore_sl_upper"] = trial.suggest_float(
                "zscore_sl_upper", params["zscore_upper"], 8.0, step=0.5
            )
            params["rolling_window"] = trial.suggest_int(
                "rolling_window", 5, 100, step=5
            )

            async def run_backtest():
                strategy = cls.init_strategy(
                    params=params, data=data, cash=cash, commision_pct=commision_pct
                )

                await strategy.run_strategy()
                metrics = await strategy.broker.get_metrics()

                if metrics:
                    for key, value in metrics.items():
                        trial.set_user_attr(key, value)

                return float(metrics["sharpe_ratio"])

            return asyncio.run(run_backtest())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=20)
        best_params = study.best_params

        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best value: {study.best_value}")
        logger.info(f"Metrics: {study.best_trial.user_attrs}")
        logger.info("----------------------------------------------------------")

        return best_params

    async def _generate_indicators(self, bar: tuple) -> float:
        # (symbol, timestamp_ms, open, high, low, close, volume)
        symbol, timestamp_ms, _, _, _, close, _ = bar

        if timestamp_ms in self.pending_bars:
            other_close = self.pending_bars[timestamp_ms]
            self.pending_bars = {}

            if symbol == self.symbol_a:
                close_a, close_b = close, other_close
            else:
                close_a, close_b = other_close, close

            spread = math.log(close_a) - math.log(close_b)
            self.spreads.append(spread)

            if len(self.spreads) < self.rolling_window:
                raise Exception(f"Buffer insuficiente: {len(self.spreads)}")

            mean = statistics.mean(self.spreads)
            stdev = statistics.stdev(self.spreads)

            return (spread - mean) / stdev if stdev != 0 else 0.0

        else:
            self.pending_bars = {timestamp_ms: close}

            raise Exception(f"Esperando pareja para {timestamp_ms}")

    def should_long(self, bar: tuple, indicators: float) -> bool:
        # Should long pair_a
        # Should short pair_b
        symbol = bar[0]
        zscore = indicators

        is_long_open = (
            self.trade_a is not None
            and self.trade_a.symbol == symbol
            and self.trade_a.direction == OrderDirection.BUY
        )

        return not is_long_open and zscore < -self.zscore_lower

    def should_short(self, bar: tuple, indicators: float) -> bool:
        # Should short pair_a
        # Should long pair_b
        symbol = bar[0]
        zscore = indicators

        is_short_open = (
            self.trade_a is not None
            and self.trade_a.symbol == symbol
            and self.trade_a.direction == OrderDirection.SELL
        )

        return not is_short_open and zscore > self.zscore_upper

    def should_close_long(self, trade: Trade, bar: tuple, indicators: float) -> bool:
        # Should close long on pair_a
        # Should close short on pair_b
        symbol = bar[0]
        zscore = indicators

        is_long_open = (
            self.trade_a is not None
            and self.trade_a.symbol == symbol
            and self.trade_a.direction == OrderDirection.BUY
        )

        if is_long_open:
            # Take profit
            if zscore >= 0:
                return True

            # Stop loss
            if zscore <= -self.zscore_sl_lower:
                return True

        return False

    def should_close_short(self, trade: Trade, bar: tuple, indicators: float) -> bool:
        # Should close short on pair_a
        # Should close long on pair_b
        symbol = bar[0]
        zscore = indicators

        is_short_open = (
            self.trade_a is not None
            and self.trade_a.symbol == symbol
            and self.trade_a.direction == OrderDirection.SELL
        )

        if is_short_open:
            # Take profit
            if zscore <= 0:
                return True

            # Stop loss
            if zscore >= self.zscore_sl_upper:
                return True

        return False

    async def open_position(self, symbol: str, order_direction: OrderDirection) -> None:
        amount_base = await self.broker.get_size_position(
            symbol, self.position_entry_pct
        )

        order = OrderCreate(
            symbol=symbol,
            type=OrderType.MARKET,
            direction=order_direction,
            amount_base=amount_base,
            price=None,
        )

        other_symbol = self.symbol_b if symbol == self.symbol_a else self.symbol_a
        other_direction = (
            OrderDirection.BUY
            if order_direction == OrderDirection.SELL
            else OrderDirection.SELL
        )

        other_order = OrderCreate(
            symbol=other_symbol,
            type=OrderType.MARKET,
            direction=other_direction,
            amount_base=amount_base,
            price=None,
        )

        if order.symbol == self.symbol_a:
            self.trade_a = await self.broker.open_trade(order)
            self.trade_b = await self.broker.open_trade(other_order)
        else:
            self.trade_a = await self.broker.open_trade(other_order)
            self.trade_b = await self.broker.open_trade(order)

    async def close_position(self, trade: Trade) -> None:
        if self.trade_a is not None:
            await self.broker.close_trade(self.trade_a, OrderType.MARKET)
            self.trade_a = None

        if self.trade_b is not None:
            await self.broker.close_trade(self.trade_b, OrderType.MARKET)
            self.trade_b = None

    def stop_strategy(self) -> None: ...
