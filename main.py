import pandas as pd

from walk_forward import PeriodType, WalkForward


def main():
    df_btc = pd.read_csv(
        "data/BTC_USDT:USDT_15m_1740489820859_1772025820859.csv", index_col="datetime"
    )
    df_btc.index = pd.to_datetime(df_btc.index)
    df_btc = df_btc.sort_index(ascending=True)
    df_btc = df_btc.iloc[-int(20 * 24 * 60 / 15) :, :]

    wf = WalkForward(10, 5, PeriodType.DAY)

    sequences = wf.generate_sequences(df_btc)
    print(f"Init DF: {df_btc.index.min()}")
    print(f"End DF: {df_btc.index.max()}")
    print("------------------------------")
    for sequence in sequences:
        train, test = sequence
        print(f"Init train: {train.index.min()}")
        print(f"End train: {train.index.max()}")
        print(f"Init test: {test.index.min()}")
        print(f"End test: {test.index.max()}")
        print("----------------------------------")


if __name__ == "__main__":
    main()
