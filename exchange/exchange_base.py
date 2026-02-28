from abc import ABC, abstractmethod

from models import Balance, OrderCreate, OrderFilled


class ExchangeBase(ABC):
    def __init__(self, balances: dict[str, Balance], commision_pct: float) -> None:
        self.balances = balances
        self.commision_pct = commision_pct

    @abstractmethod
    async def get_current_price(self, symbol: str) -> float: ...

    @abstractmethod
    async def open_order(self, order: OrderCreate) -> OrderFilled: ...
