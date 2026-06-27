import pandas as pd

from models import PeriodType
from orquestrators import WalkForwardSpreadPairs
from strategies import StrategySpreadPairsPairA, StrategySpreadPairsPairB

btc_df = pd.read_csv(
    "data/BTC_USDT:USDT_15m_1740489820859_1772025820859.csv", index_col="datetime"
)
btc_df.index = pd.to_datetime(btc_df.index)
btc_df = btc_df.sort_index(ascending=True).dropna()

sol_df = pd.read_csv(
    "data/SOL_USDT:USDT_15m_1740494677219_1772030677219.csv", index_col="datetime"
)
sol_df.index = pd.to_datetime(sol_df.index)
sol_df = sol_df.sort_index(ascending=True).dropna()

df_merged = btc_df.join(sol_df, how="inner", lsuffix="_btc", rsuffix="_sol")
df_merged = df_merged.dropna()

df_merged["spread"] = df_merged["close_btc"] - df_merged["close_sol"]
print(df_merged)


def walf_forward_optimization(data: pd.DataFrame):

    best_params = WalkForwardSpreadPairs.optimize_spread_pairs(
        PeriodType.DAY,
        data,
        StrategySpreadPairsPairA,
        StrategySpreadPairsPairB,
        (5, 60, 5),
        (5, 60, 5),
    )

    return best_params


def strategy_optimization(train_data: pd.DataFrame): ...


def main():

    walf_forward_optimization(
        df_merged[
            ["open_btc", "high_btc", "low_btc", "close_btc", "volume_btc", "spread"]
        ]
    )


if __name__ == "__main__":
    main()
