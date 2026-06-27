import asyncio
from collections import deque
from datetime import datetime
from typing import Any

import optuna
import pandas as pd

from broker.broker_base import BrokerBase
from engine.engine_backtest import EngineBacktest
from exchange.exchange_simulated import ExchangeSimulated
from models import OrderCreate, OrderDirection, OrderType, Trade
from strategies.strategy_base import StrategyBase
from utils import calculate_bb, calculate_rsi, get_logger

logger = get_logger(
    __name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_strategy.log"
)


class StrategySpreadBB(StrategyBase):
    def __init__(
        self,
        broker: BrokerBase,
        engine: EngineBacktest,
        zscore_lower: float,
        zscore_upper: float,
        rolling_window_zscore: int,
        atr_multiplier: float,
        sl_pct: float,
    ):
        super().__init__(broker, engine)
        self.zscore_lower = zscore_lower
        self.zscore_upper = zscore_upper
        self.rolling_window_zscore = rolling_window_zscore
        self.atr_multiplier = atr_multiplier
        self.sl_pct = sl_pct

        self.position_entry_pct = 0.99
        self.is_long_opened = False
        self.is_short_opened = False
        self.entry_long_price = None
        self.entry_short_price = None
        self.close_buffer_bb: deque[float] = deque(maxlen=rolling_window_zscore)

    @classmethod
    def init_strategy(
        cls, params: dict[str, Any], data: pd.DataFrame
    ) -> StrategySpreadBB:
        exchange = ExchangeSimulated(cash=10_000, commision_pct=0.001)
        broker = BrokerBase(exchange)
        engine = EngineBacktest(data, "")

        return cls(
            broker,
            engine,
            params["zscore_lower"],
            params["zscore_upper"],
            params["rsi_long"],
            params["rsi_short"],
            params["rolling_window_zscore"],
            params["rolling_window_rsi"],
            params["sl_pct"],
        )

    async def _generate_indicators(
        self, bar: tuple
    ) -> tuple[float, float, float, float]:
        self.close_buffer_rsi.append(bar[5])
        self.close_buffer_bb.append(bar[5])

        if (
            len(self.close_buffer_rsi) < self.rolling_window_rsi + 1
            or len(self.close_buffer_bb) < self.rolling_window_zscore
        ):
            raise Exception("Calentando... Aún no se pueden calcular los indicadores.")

        rsi = calculate_rsi(self.close_buffer_rsi)
        middle_band, upper_band, lower_band = calculate_bb(
            self.close_buffer_bb, self.zscore_upper, self.zscore_lower
        )

        return rsi, middle_band, upper_band, lower_band

    def should_long(
        self, bar: tuple, indicators: tuple[float, float, float, float]
    ) -> bool:
        rsi, _, _, lower_band = indicators
        return not self.is_long_opened and bar[5] < lower_band and rsi < self.rsi_long

    def should_short(
        self, bar: tuple, indicators: tuple[float, float, float, float]
    ) -> bool:
        rsi, _, upper_band, _ = indicators
        return not self.is_short_opened and bar[5] > upper_band and rsi > self.rsi_short

    def should_close_long(
        self, trade: Trade, bar: tuple, indicators: tuple[float, float, float, float]
    ) -> bool:
        _, middle_band, _, _ = indicators

        if self.is_long_opened:
            # Take profit
            if bar[5] > middle_band:
                return True

            # Stop loss
            if (
                self.entry_long_price is not None
                and bar[5] < self.entry_long_price - self.entry_long_price * self.sl_pct
            ):
                return True

        return False

    def should_close_short(
        self, trade: Trade, bar: tuple, indicators: tuple[float, float, float, float]
    ) -> bool:
        _, middle_band, _, _ = indicators

        if self.is_short_opened:
            # Take profit
            if bar[5] < middle_band:
                return True

            # Stop loss
            if (
                self.entry_short_price is not None
                and bar[5]
                > self.entry_short_price + self.entry_short_price * self.sl_pct
            ):
                return True

        return False

    async def close_position(self, trade: Trade) -> None:
        await self.broker.close_trade(trade, OrderType.MARKET)

        if trade.direction == OrderDirection.BUY:
            self.is_long_opened = False
            self.entry_long_price = None
        else:
            self.is_short_opened = False
            self.entry_short_price = None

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
            self.is_long_opened = True
            self.entry_long_price = await self.broker.exchange.get_current_price(symbol)
        else:
            self.is_short_opened = True
            self.entry_short_price = await self.broker.exchange.get_current_price(
                symbol
            )

    def stop_strategy(self) -> None: ...

    @classmethod
    def optimize(cls, data: pd.DataFrame) -> dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            zscore_lower = trial.suggest_float("zscore_lower", 1.0, 5.0, step=0.5)
            zscore_upper = trial.suggest_float("zscore_upper", 1.0, 5.0, step=0.5)
            rsi_long = trial.suggest_int("rsi_long", 20, 60, step=5)
            rsi_short = trial.suggest_int("rsi_short", 40, 80, step=5)
            rolling_window_zscore = trial.suggest_int(
                "rolling_window_zscore", 5, 100, step=5
            )
            rolling_window_rsi = trial.suggest_int("rolling_window_rsi", 5, 100, step=5)
            sl_pct = trial.suggest_float("sl_pct", 0.02, 0.2, step=0.02)

            async def run_backtest():
                exchange = ExchangeSimulated(cash=100, commision_pct=0.001)
                broker = BrokerBase(exchange)
                engine = EngineBacktest(data, "SOL/USDT:USDT")
                strategy = cls(
                    broker,
                    engine,
                    zscore_lower,
                    zscore_upper,
                    rsi_long,
                    rsi_short,
                    rolling_window_zscore,
                    rolling_window_rsi,
                    sl_pct,
                )

                await strategy.run_strategy()
                metrics = await strategy.broker.get_metrics()

                if metrics:
                    for key, value in metrics.items():
                        trial.set_user_attr(key, value)

                total_trades: float = metrics["total_trades"]
                avg_pnl: float = metrics["avg_pnl"]
                max_drawdown: float = metrics["max_drawdown"]
                max_drawdown = max(max_drawdown, 1)

                return total_trades * avg_pnl / max_drawdown

            return asyncio.run(run_backtest())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=30)
        best_params = study.best_params

        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best value: {study.best_value}")
        logger.info(f"Metrics: {study.best_trial.user_attrs}")
        logger.info("----------------------------------------------------------")

        return best_params
