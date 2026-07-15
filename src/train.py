import preprocess
import download_data
import pandas as pd
import numpy as np
from model import estimators
import joblib
import lightgbm as lgbm
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

download_data.get_data()

data = pd.read_csv("../data/row/data.csv")

preprocess.do_preprocess(data)

df = pd.read_csv("../data/processed/data_processed.csv")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X_data, y_data = df.loc[:, np.delete(df.columns, 1)], df.loc[:, "price"]

X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.4, random_state=42)
best_estimators_score = pd.DataFrame(np.array([0.0] * 6).reshape(-1, 1),
                                     index=["Ridge", "KNN", "Decision Tree", "Random Forest", "Gradient Boosting",
                                            "LightGBM"], columns=["score"])

for i, est in enumerate(estimators):
    fitted_est = est.fit(X_data, y_data)

    best_estimators_score.iloc[i, 0] = fitted_est.best_score_

train_lgbm = lgbm.Dataset(X_train.to_numpy(), label=y_train.to_numpy())

param = {'objective': 'regression', "metric": ["l2"], "learning_rate": 0.05, "feature_fraction": 0.8, }
model_lgbm = lgbm.train(params=param, train_set=train_lgbm)
pred_lgbm = model_lgbm.predict(X_test)

r2_lgbm = r2_score(y_test, pred_lgbm)

best_estimators_score.iloc[5, 0] = r2_lgbm

num_best_model = np.argmax(best_estimators_score.values)
if num_best_model != 5:
    joblib.dump(estimators[num_best_model].best_estimator_, "..\models\model.pkl")
else:
    joblib.dump(model_lgbm, "..\models\model.pkl")
