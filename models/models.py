from dataclasses import dataclass, field
from enum import Enum


class OrderDirection(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class OrderCreate:
    symbol: str
    type: OrderType
    direction: OrderDirection
    amount_base: float


@dataclass
class OrderFilled(OrderCreate):
    filled_price: float
    timestamp: int
    commision: float


@dataclass
class Trade:
    symbol: str
    direction: OrderDirection
    open_price: float
    size: float
    orders: list[OrderFilled] = field(default_factory=list)
    close_price: float | None = None
    pnl: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.close_price is None


@dataclass
class Balance:
    coin: str
    total: float
    available: float
    usd_value: float


@dataclass
class Bar:
    symbol: str
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float
