from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from broker import BrokerBase
from engine import EngineBase
from models import OrderDirection, Trade


class StrategyBase(ABC):
    def __init__(self, broker: BrokerBase, engine: EngineBase) -> None:
        self.broker = broker
        self.engine = engine

    @classmethod
    @abstractmethod
    def init_strategy(
        cls,
        params: dict[str, Any],
        data: dict[str, pd.DataFrame],
        cash: float,
        commision_pct: float,
    ) -> StrategyBase: ...

    @classmethod
    @abstractmethod
    def optimize(
        cls, data: dict[str, pd.DataFrame], cash: float, commision_pct: float
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def _generate_indicators(self, bar: tuple) -> Any: ...

    @abstractmethod
    def should_long(self, bar: tuple, indicators: Any) -> bool: ...

    @abstractmethod
    def should_short(self, bar: tuple, indicators: Any) -> bool: ...

    @abstractmethod
    def should_close_long(self, trade: Trade, bar: tuple, indicators: Any) -> bool: ...

    @abstractmethod
    def should_close_short(self, trade: Trade, bar: tuple, indicators: Any) -> bool: ...

    @abstractmethod
    async def open_position(
        self, symbol: str, order_direction: OrderDirection
    ) -> None: ...

    @abstractmethod
    async def close_position(self, trade: Trade) -> None: ...

    @abstractmethod
    def stop_strategy(self) -> None: ...

    async def run_strategy(self) -> None:

        async for bar in self.engine.get_stream():
            symbol = bar[0]
            try:
                current_price = float(bar[5])
                await self.broker.exchange.set_current_price(symbol, current_price)
            except Exception as e:
                print(f"Error al establecer el precio en el exchange: {e}")
                continue

            try:
                indicators = await self._generate_indicators(bar)
            except Exception as e:
                print(f"Error al generar indicadores: {e}")
                continue

            for trade in list(self.broker.opened_trades):
                if trade.symbol == symbol:
                    if trade.direction == OrderDirection.BUY and self.should_close_long(
                        trade, bar, indicators
                    ):
                        print(f"[{symbol}] Cerrando posición LONG")
                        await self.close_position(trade)
                    elif (
                        trade.direction == OrderDirection.SELL
                        and self.should_close_short(trade, bar, indicators)
                    ):
                        print(f"[{symbol}] Cerrando posición SHORT")
                        await self.close_position(trade)

            if self.should_long(bar, indicators):
                print(f"[{symbol}] Abriendo posición LONG")
                await self.open_position(symbol, OrderDirection.BUY)

            if self.should_short(bar, indicators):
                print(f"[{symbol}] Abriendo posición SHORT")
                await self.open_position(symbol, OrderDirection.SELL)
