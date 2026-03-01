from datetime import datetime

from exchange import ExchangeBase
from models import OrderCreate, OrderDirection, OrderType, Trade
from utils import get_logger

logger = get_logger(__name__, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_broker.log")


class BrokerBase:
    def __init__(self, exchange: ExchangeBase) -> None:
        self.exchange = exchange

        self.opened_trades: list[Trade] = []
        self.closed_trades: list[Trade] = []

    async def get_size_position(self, symbol: str, pct_cash: float) -> float:
        position_quote = await self.exchange.get_position(symbol, pct_cash)
        try:
            current_price = await self.exchange.get_current_price(symbol)
        except Exception as e:
            raise Exception(
                "No se ha podido determinar el tamaño de la posición porque no se conoce el precio actual."
            ) from e

        if not current_price:
            raise Exception(
                "No se ha podido determinar el tamaño de la posición porque no se conoce el precio actual."
            )

        return position_quote / current_price

    async def get_metrics(self) -> dict[str, float]:
        # Calcular información de trades abiertos
        open_trades_count = len(self.opened_trades)
        unrealized_pnl = 0.0

        for trade in self.opened_trades:
            current_price = await self.exchange.get_current_price(trade.symbol)
            if current_price is not None:
                if trade.direction == OrderDirection.BUY:
                    unrealized_pnl += (current_price - trade.open_price) * trade.size
                else:
                    unrealized_pnl += (trade.open_price - current_price) * trade.size

                # Restar comisiones ya pagadas en los trades abiertos
                unrealized_pnl -= sum([order.commision for order in trade.orders])

        # Si no hay trades cerrados, solo devolvemos los datos de los abiertos
        if not self.closed_trades:
            return {
                "total_trades": 0,
                "open_trades": open_trades_count,
                "unrealized_pnl": unrealized_pnl,
                "total_pnl": 0.0,
                "total_commision": 0.0,
                "gross_profit": 0.0,
                "gross_loss": 0.0,
                "win_rate": 0.0,
                "avg_pnl": 0.0,
                "profit_factor": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
            }

        total_trades = len(self.closed_trades)
        winning_trades = [trade for trade in self.closed_trades if trade.pnl > 0]
        losing_trades = [trade for trade in self.closed_trades if trade.pnl <= 0]

        pnls = [trade.pnl for trade in self.closed_trades]
        total_pnl = sum(pnls)
        avg_pnl = total_pnl / total_trades

        max_pnl = max(pnls)
        min_pnl = min(pnls)

        total_commision = sum(
            sum(order.commision for order in trade.orders)
            for trade in self.closed_trades
        )

        gross_profit = sum(trade.pnl for trade in winning_trades)
        gross_loss = abs(sum(trade.pnl for trade in losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Max Drawdown
        peak = 0.0
        max_drawdown = 0.0
        current_equity = 0.0
        for pnl in pnls:
            current_equity += pnl
            if current_equity > peak:
                peak = current_equity
            drawdown = peak - current_equity
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        # Sharpe and Sortino Ratios (per-trade)
        if total_trades > 1:
            mean_pnl = total_pnl / total_trades
            variance = sum((p - mean_pnl) ** 2 for p in pnls) / (total_trades - 1)
            std_pnl = variance**0.5
            sharpe_ratio = (mean_pnl / std_pnl) if std_pnl > 0 else 0.0

            negative_pnls = [p for p in pnls if p < 0]
            if negative_pnls:
                downside_variance = sum(p**2 for p in negative_pnls) / len(
                    negative_pnls
                )
                downside_std = downside_variance**0.5
                sortino_ratio = (mean_pnl / downside_std) if downside_std > 0 else 0.0
            else:
                sortino_ratio = float("inf")
        else:
            sharpe_ratio = 0.0
            sortino_ratio = 0.0

        return {
            "total_trades": total_trades,
            "open_trades": open_trades_count,
            "unrealized_pnl": unrealized_pnl,
            "win_rate": len(winning_trades) / total_trades if total_trades > 0 else 0.0,
            "total_pnl": total_pnl,
            "avg_pnl": avg_pnl,
            "max_pnl": max_pnl,
            "min_pnl": min_pnl,
            "total_commision": total_commision,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
        }

    async def open_trade(self, order: OrderCreate) -> Trade:
        try:
            order_filled = await self.exchange.open_order(order)
        except Exception as e:
            raise Exception(f"No se ha podido abrir el trade: {str(e)}") from e

        trade = Trade(
            symbol=order_filled.symbol,
            direction=order_filled.direction,
            open_price=order_filled.filled_price,
            size=order_filled.amount_base,
            orders=[order_filled],
        )
        self.opened_trades.append(trade)

        return trade

    async def close_trade(
        self, trade: Trade, order_type: OrderType, price: float | None = None
    ) -> Trade:
        if order_type == OrderType.LIMIT and price is None:
            raise Exception("El precio no puede ser nulo para una orden limit")
        elif order_type == OrderType.MARKET and price is not None:
            print(
                "La orden es market, se procede a ignorar el precio proporcionado y se ejecutará la orden al precio de mercado."
            )
            price = None

        order_to_close = OrderCreate(
            symbol=trade.symbol,
            type=order_type,
            direction=OrderDirection.BUY
            if trade.direction == OrderDirection.SELL
            else OrderDirection.SELL,
            amount_base=trade.size,
            price=price,
        )
        try:
            order_filled = await self.exchange.open_order(order_to_close)
        except Exception as e:
            raise Exception(f"No se ha podido cerrar el trade: {str(e)}") from e

        if trade.direction == OrderDirection.BUY:
            realized_pnl = (order_filled.filled_price - trade.open_price) * trade.size
        else:
            realized_pnl = (trade.open_price - order_filled.filled_price) * trade.size

        trade.orders.append(order_filled)
        trade.pnl += realized_pnl - sum([order.commision for order in trade.orders])
        trade.close_price = order_filled.filled_price
        trade.size = 0

        self.opened_trades.remove(trade)
        self.closed_trades.append(trade)
        logger.info(f"Trade closed: {trade}")

        return trade

    async def reset(self):
        for trade in list(self.opened_trades):
            await self.close_trade(trade, OrderType.MARKET)

        self.opened_trades = []
        self.closed_trades = []
