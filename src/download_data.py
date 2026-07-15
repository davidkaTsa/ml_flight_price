import pandas as pd
import kagglehub


def get_data():
    path = kagglehub.dataset_download("shubhambathwal/flight-price-prediction")

    df_business = pd.read_csv(path + "/business.csv")
    df_economy = pd.read_csv(path + "/economy.csv")

    df_economy["class"] = [1] * len(df_economy)
    df_business["class"] = [0] * len(df_business)

    df = pd.concat([df_economy, df_business], axis=0, ignore_index=True)

    df.to_csv("../data/row/data.csv", index=False)
