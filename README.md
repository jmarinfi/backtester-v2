# Asynchronous Cryptocurrency Backtester (v2)

An asynchronous, modular, and extensible backtesting engine designed for cryptocurrency trading strategies. Built with Python and `asyncio`, this framework allows for efficient simulation of trading strategies, parameter optimization using Optuna, and robustness validation through Walk-Forward analysis.

## Features

- **Asynchronous Execution:** Built from the ground up using `asyncio` to simulate data streaming and order execution efficiently.
- **Modular Architecture:** Clean separation of concerns between data ingestion (Engine), market simulation (Exchange), trade management (Broker), and trading logic (Strategies).
- **Robustness Testing:** Built-in Walk-Forward analysis orchestrator to validate strategy performance across out-of-sample data, mitigating overfitting.
- **Parameter Optimization:** Integrated with Optuna for intelligent hyperparameter tuning of strategies and walk-forward periods.
- **Comprehensive Metrics:** Detailed trade tracking and performance metric calculations, including PnL, Win Rate, Profit Factor, Max Drawdown, Sharpe Ratio, and Sortino Ratio.

## Project Structure

The project is organized into modular components, making it easy to extend and customize:

### `models/`

Defines the core data structures used throughout the application using Python `dataclasses` and `Enums`.

- **Entities:** `OrderCreate`, `OrderFilled`, `Trade`, `Balance`.
- **Enums:** `OrderDirection` (BUY/SELL), `OrderType` (MARKET/LIMIT), `PeriodType`.

### `engine/`

Responsible for data ingestion and streaming.

- **`EngineBase`:** Abstract base class defining the `get_stream` asynchronous generator.
- **`EngineBacktest`:** Implementation that takes a Pandas DataFrame and streams historical market data row by row, simulating live market ticks.

### `exchange/`

Simulates the cryptocurrency exchange where orders are executed.

- **`ExchangeBase`:** Abstract interface for tracking prices, balances, and opening orders.
- **`ExchangeSimulated`:** A simulated exchange implementation for backtesting. It tracks cash balances, applies commission percentages, and executes simulated market orders (converting limit orders to market orders for backtesting simplicity).

### `broker/`

Acts as the intermediary between the strategy and the exchange.

- **`BrokerBase`:** Manages the lifecycle of trades. It handles position sizing based on available cash, opens and closes trades, keeps track of open and historical trades, and calculates comprehensive performance metrics.

### `strategies/`

Contains the trading logic.

- **`StrategyBase`:** An abstract class that dictates how strategies should be structured. Strategies must implement methods for generating indicators, evaluating entry/exit conditions (`should_long`, `should_close_short`, etc.), opening/closing positions, and a class method for optimizing parameters (`optimize`) and initializing the strategy (`init_strategy`).

### `orquestrators/`

Handles complex execution flows like Walk-Forward optimization.

- **`WalkForwardBase`:** Splits historical data into multiple sequential train/test windows. For each window, it optimizes the strategy on the training set and then evaluates the out-of-sample performance on the test set, providing global performance metrics to evaluate robustness. It also includes its own optimization method to find the ideal rolling window sizes for train and test periods.

### `utils/`

Contains helper functions, such as tools for specific mathematical models or integrations.

## Workflow Overview

1. **Data Preparation:** Historical market data is loaded (e.g., via Pandas) and passed to an `Engine`.
2. **Environment Setup:** An `Exchange` is instantiated with initial capital and commission rates, and passed to a `Broker`.
3. **Strategy Initialization:** A strategy is instantiated, linking it to the `Broker` and the `Engine`.
4. **Execution:** The `Engine` streams data tick-by-tick. The `Strategy` processes these ticks, updates indicators, evaluates conditions, and sends trade commands to the `Broker`.
5. **Trade Management:** The `Broker` executes orders against the `Exchange` and records trade history and PnL.
6. **Evaluation:** Once the stream ends, the `Broker` provides detailed performance metrics.
7. **Advanced Workflows:** For robustness, the `WalkForwardBase` orchestrator automates this workflow across shifting time windows, automating the optimization and testing cycles continuously.

## Requirements

- Python 3.10+
- `pandas`
- `optuna`
- `nest-asyncio` (required for nested Optuna/asyncio loops in Walk-Forward)
