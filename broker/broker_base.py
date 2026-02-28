from exchange import ExchangeBase
from models import OrderCreate, OrderDirection, OrderType, Trade


class BrokerBase:
    def __init__(
        self,
        cash: float,
        exchange: ExchangeBase,
    ) -> None:
        self.cash = cash
        self.exchange = exchange

        self.opened_trades: list[Trade] = []
        self.closed_trades: list[Trade] = []

    def get_metrics(self) -> dict[str, float]:
        if not self.closed_trades:
            return {}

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

    async def close_trade(self, trade: Trade, order_type: OrderType) -> Trade:
        order_to_close = OrderCreate(
            symbol=trade.symbol,
            type=order_type,
            direction=OrderDirection.BUY
            if trade.direction == OrderDirection.SELL
            else OrderDirection.SELL,
            amount_base=trade.size,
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

        return trade
