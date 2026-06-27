from collections import deque
from typing import cast, Any
import asyncio
from datetime import datetime

import numpy as np
import pandas as pd
from pykalman import KalmanFilter
import optuna

from exchange import ExchangeSimulated
from broker import BrokerBase
from engine import EngineBacktest
from models import OrderCreate, OrderDirection, OrderType, Trade
from strategies import StrategyBase
from utils import get_kalman_results, get_kf_with_estimated_params, get_logger

logger = get_logger(
    __name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_strategy.log"
)


class StrategyKalmanSpreadPairs(StrategyBase):
    def __init__(
        self,
        broker: BrokerBase,
        engine: EngineBacktest,
        mult_std_long: float,
        mult_std_short: float,
        sl_pct: float,
        kf: KalmanFilter,
        rolling_window: int,
    ) -> None:
        super().__init__(broker, engine)

        self.mult_std_long = mult_std_long
        self.mult_std_short = mult_std_short
        self.sl_pct = sl_pct
        self.kf = kf
        self.rolling_window = rolling_window

        self.position_entry_pct = 0.5
        self.last_state_mean: np.ndarray = cast(np.ndarray, kf.initial_state_mean)
        self.last_state_cov: np.ndarray = cast(np.ndarray, kf.initial_state_covariance)
        self.is_long_opened = False
        self.is_short_opened = False
        self.entry_long_innovation: float | None = None
        self.entry_short_innovation: float | None = None
        self.spread_buffer: deque[float] = deque(maxlen=rolling_window)

    @classmethod
    def init_strategy(
        cls, params: dict[str, Any], data: pd.DataFrame
    ) -> StrategyKalmanSpreadPairs:
        exchange = ExchangeSimulated(cash=10_000, commision_pct=0.001)
        broker = BrokerBase(exchange)
        engine = EngineBacktest(data, "")
        return cls(
            broker=broker,
            engine=engine,
            mult_std_long=params["mult_std_long"],
            mult_std_short=params["mult_std_short"],
            sl_pct=params["sl_pct"],
            kf=params["kf"],
            rolling_window=params["rolling_window"],
        )

    async def _generate_indicators(self, bar: tuple) -> tuple[float, float]:
        try:
            close_y = float(bar[5])
            close_x = float(bar[10])
        except Exception as e:
            raise Exception(f"No se han podido generar los indicadores: {e}") from e

        mean, cov = get_kalman_results(
            self.kf, self.last_state_mean, self.last_state_cov, close_y, close_x
        )
        self.last_state_mean = mean
        self.last_state_cov = cov

        spread = close_y - (mean[0] * close_x + mean[1])
        self.spread_buffer.append(spread)

        if len(self.spread_buffer) < self.rolling_window:
            print("Calentando...")
            return spread, float("inf")

        rolling_std = float(np.std(self.spread_buffer))

        return spread.item(), rolling_std

    def should_long(self, bar: tuple, indicators: tuple[float, float]) -> bool:
        spread, rolling_std = indicators
        if not self.is_long_opened and spread <= -self.mult_std_long * rolling_std:
            self.entry_long_innovation = spread
            return True
        return False

    def should_short(self, bar: tuple, indicators: tuple[float, float]) -> bool:
        spread, rolling_std = indicators
        if not self.is_short_opened and spread >= self.mult_std_short * rolling_std:
            self.entry_short_innovation = spread
            return True
        return False

    def should_close_long(
        self, trade: Trade, bar: tuple, indicators: tuple[float, float]
    ) -> bool:
        innovation, innovation_std = indicators
        if self.is_long_opened:
            # Take profit
            if innovation >= 0:
                return True

            # Stop loss
            if self.entry_long_innovation is not None:
                sl_level = self.entry_long_innovation * (1 + self.sl_pct)
                if innovation <= sl_level:
                    return True

        return False

    def should_close_short(
        self, trade: Trade, bar: tuple, indicators: tuple[float, float]
    ) -> bool:
        innovation, innovation_std = indicators
        if self.is_short_opened:
            # Take profit
            if innovation <= 0:
                return True

            # Stop loss
            if self.entry_short_innovation is not None:
                sl_level = self.entry_short_innovation * (1 + self.sl_pct)
                if innovation >= sl_level:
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
            self.is_long_opened = True
        else:
            self.is_short_opened = True

    async def close_position(self, trade: Trade) -> None:
        await self.broker.close_trade(trade, OrderType.MARKET)

        if trade.direction == OrderDirection.BUY:
            self.is_long_opened = False
            self.entry_long_innovation = None
        else:
            self.is_short_opened = False
            self.entry_short_innovation = None

    def stop_strategy(self) -> None: ...

    @classmethod
    def optimize(cls, data: pd.DataFrame) -> dict[str, Any]:
        kf = get_kf_with_estimated_params(data["close_y"], data["close_x"])

        def objective(trial: optuna.Trial) -> float:
            mult_std_long = trial.suggest_float("mult_std_long", 1.0, 5.0, step=0.25)
            mult_std_short = trial.suggest_float("mult_std_short", 1.0, 5.0, step=0.25)
            sl_pct = trial.suggest_float("sl_pct", 0.05, 0.5, step=0.05)
            rolling_window = trial.suggest_int("rolling_window", 5, 150)

            async def run_backtest():
                exchange = ExchangeSimulated(cash=10_000, commision_pct=0.001)
                broker = BrokerBase(exchange)
                engine = EngineBacktest(data, "")
                strategy = cls(
                    broker=broker,
                    engine=engine,
                    mult_std_long=mult_std_long,
                    mult_std_short=mult_std_short,
                    sl_pct=sl_pct,
                    kf=kf,
                    rolling_window=rolling_window,
                )

                await strategy.run_strategy()
                metrics = await strategy.broker.get_metrics()

                return metrics["sharpe_ratio"]

            return asyncio.run(run_backtest())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=10, n_jobs=12)
        best_params = study.best_params
        best_params["kf"] = kf

        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best result: {study.best_value}")
        logger.info("----------------------------------------------------------")

        return best_params
