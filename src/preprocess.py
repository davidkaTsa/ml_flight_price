import pandas as pd
import datetime
from sklearn import preprocessing


def transform_date(date_str):
    date = datetime.time.fromisoformat(date_str)
    date_0 = datetime.time.fromisoformat("00:00")
    date_6 = datetime.time.fromisoformat("06:00")
    date_12 = datetime.time.fromisoformat("12:00")
    date_18 = datetime.time.fromisoformat("18:00")

    if (date_0 <= date < date_6):
        return "A"

    if (date_6 <= date < date_12):
        return "B"

    if (date_12 <= date < date_18):
        return "C"

    return "D"


def transform_trip_time(time):
    try:
        hour = int(time.split()[0][:-1])
        minute = int(time.split()[1][:-1])

    except ValueError:
        return 60

    return (hour * 60) + minute


def price_trans_num(x):
    try:
        return float(x[:x.find(",")] + x[x.find(",") + 1:])
    except ValueError:
        return 100000.0


def data_preprocessig(df, encoder, scaler):
    df.drop_duplicates(inplace=True, ignore_index=True)

    df.drop(["date", "ch_code", "num_code", "arr_time"], axis=1, inplace=True)

    uniq_val_stop_clm = df["stop"].unique()
    value = uniq_val_stop_clm[1]
    uniq_val_stop_clm[1] = uniq_val_stop_clm[6]
    uniq_val_stop_clm[6] = value

    for i in uniq_val_stop_clm[2:]:
        df["stop"] = df["stop"].replace(i, "1-stop")

    df["dep_time"] = df["dep_time"].map(transform_date)
    df["time_taken"] = df["time_taken"].map(transform_trip_time)

    clmns_for_enc = set(df.columns.to_numpy()) - set(["class", "time_taken", "price"])

    for clm_name in clmns_for_enc:
        encoder_data = encoder.fit_transform(df[clm_name].to_numpy().reshape(-1, 1)).toarray()
        df.drop(clm_name, axis=1, inplace=True)
        new_clmns_name = encoder.get_feature_names_out([clm_name])
        encoder_df = pd.DataFrame(encoder_data, columns=new_clmns_name)

        df = pd.concat([df, encoder_df], axis=1)

    for clm_name in ["time_taken"]:
        Q1 = df[clm_name].quantile(0.25)
        Q3 = df[clm_name].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df = df[df[clm_name] > lower_bound]
        df = df[df[clm_name] < upper_bound]

    df["price"] = df["price"].apply(price_trans_num)

    df["price"] = scaler.fit_transform(df["price"].to_numpy().reshape(-1, 1))
    df["time_taken"] = scaler.fit_transform(df["time_taken"].to_numpy().reshape(-1, 1))

    return df


def do_preprocess(data):
    data = data_preprocessig(data, preprocessing.OneHotEncoder(drop="first"), preprocessing.StandardScaler())

    data.to_csv("../data/processed/data_processed.csv", index=False)
