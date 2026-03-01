from abc import ABC, abstractmethod

from models import Balance, OrderCreate, OrderFilled


class ExchangeBase(ABC):
    def __init__(self, balances: dict[str, Balance], commision_pct: float) -> None:
        self.balances = balances
        self.commision_pct = commision_pct

        self._current_price: dict[str, float] = {}

    async def get_current_price(self, symbol: str) -> float | None:
        return self._current_price.get(symbol, None)

    async def set_current_price(self, symbol: str, price: float) -> None:
        self._current_price[symbol] = price

    @abstractmethod
    async def get_position(self, symbol: str, pct_cash: float) -> float: ...

    @abstractmethod
    async def open_order(self, order: OrderCreate) -> OrderFilled: ...
