from time import time

from exchange import ExchangeBase
from models import OrderCreate, OrderDirection, OrderFilled, OrderType


class ExchangeSimulated(ExchangeBase):
    def __init__(self, cash: float, commision_pct: float) -> None:
        super().__init__(balances={}, commision_pct=commision_pct)
        self.cash = cash
        self.historical: list[OrderFilled] = []

    async def get_position(self, symbol: str, pct_cash: float) -> float:
        return self.cash * pct_cash

    async def open_order(self, order: OrderCreate) -> OrderFilled:
        if order.type == OrderType.LIMIT:
            print("Todas las órdenes se ejecutan a mercado en backtest.")
            order.type = OrderType.MARKET

        price = await self.get_current_price(order.symbol)
        if price is None:
            raise Exception(
                f"No hay precio disponible para ejecutar la orden en {order.symbol}"
            )

        cost_quote = order.amount_base * price
        commision = cost_quote * self.commision_pct

        if order.direction == OrderDirection.BUY:
            total_cost = cost_quote + commision
            self.cash -= total_cost
            if self.cash <= 0:
                raise Exception("Se ha agotado tu cuenta.")

        elif order.direction == OrderDirection.SELL:
            total_cost = cost_quote - commision
            self.cash += total_cost

        current_ts = int(time() * 1000)
        order_filled = OrderFilled(
            symbol=order.symbol,
            type=order.type,
            direction=order.direction,
            amount_base=order.amount_base,
            price=None,
            filled_price=price,
            timestamp=current_ts,
            commision=commision,
        )
        self.historical.append(order_filled)

        return order_filled
