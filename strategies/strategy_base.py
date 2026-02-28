from abc import ABC, abstractmethod
from typing import Any

from broker import BrokerBase
from engine import EngineBase
from models import Bar, OrderDirection, Trade


class StrategyBase(ABC):
    def __init__(self, broker: BrokerBase, engine: EngineBase) -> None:
        self.broker = broker
        self.engine = engine

    @abstractmethod
    def init_strategy(self) -> None: ...

    @abstractmethod
    async def _generate_indicators(self, bar: Bar) -> Any: ...

    @abstractmethod
    def should_long(self, bar: Bar, indicators: Any) -> bool: ...

    @abstractmethod
    def should_short(self, bar: Bar, indicators: Any) -> bool: ...

    @abstractmethod
    def should_close_long(self, trade: Trade, bar: Bar, indicators: Any) -> bool: ...

    @abstractmethod
    def should_close_short(self, trade: Trade, bar: Bar, indicators: Any) -> bool: ...

    @abstractmethod
    async def close_position(self, trade: Trade) -> None: ...

    @abstractmethod
    async def open_position(
        self, symbol: str, order_direction: OrderDirection
    ) -> None: ...

    @abstractmethod
    def stop_strategy(self) -> None: ...

    async def run_strategy(self) -> None:
        self.init_strategy()

        async for bar in self.engine.get_stream():
            indicators = await self._generate_indicators(bar)

            for trade in self.broker.opened_trades:
                if trade.symbol == bar.symbol:
                    if trade.direction == OrderDirection.BUY and self.should_close_long(
                        trade, bar, indicators
                    ):
                        await self.close_position(trade)
                    elif (
                        trade.direction == OrderDirection.SELL
                        and self.should_close_short(trade, bar, indicators)
                    ):
                        await self.close_position(trade)

            if self.should_long(bar, indicators):
                await self.open_position(bar.symbol, OrderDirection.BUY)

            if self.should_short(bar, indicators):
                await self.open_position(bar.symbol, OrderDirection.SELL)
