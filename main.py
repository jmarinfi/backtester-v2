import pandas as pd

from models import PeriodType
from orquestrators import WalkForwardBase
from strategies import StrategyKalmanSpreadPairs


def main():
    df_sol = pd.read_csv(
        "data/SOL_USDT:USDT_15m_1740494677219_1772030677219.csv", index_col="datetime"
    )
    df_sol.index = pd.to_datetime(df_sol.index)
    df_sol = df_sol.dropna()

    df_btc = pd.read_csv(
        "data/BTC_USDT:USDT_15m_1740489820859_1772025820859.csv", index_col="datetime"
    )
    df_btc.index = pd.to_datetime(df_btc.index)
    df_btc = df_btc.dropna()

    df_merged = df_btc.join(df_sol, how="inner", lsuffix="_y", rsuffix="_x").dropna()
    print(df_merged)

    best_params = WalkForwardBase.optimize(
        period_type=PeriodType.DAY,
        data=df_merged,
        strategy_class=StrategyKalmanSpreadPairs,
    )

    print(best_params)


if __name__ == "__main__":
    main()
