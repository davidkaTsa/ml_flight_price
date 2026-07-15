import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

estimators = [GridSearchCV(Ridge(), {"alpha": np.linspace(0.1, 10, 3)}, scoring="r2"),
              GridSearchCV(KNeighborsRegressor(),
                           {"weights": ["uniform", "distance"], "n_neighbors": np.linspace(3, 5, 3, dtype=int)},
                           scoring="r2"),
              GridSearchCV(DecisionTreeRegressor(), {"max_depth": np.linspace(5, 15, 10, dtype=int)}, scoring="r2"),
              GridSearchCV(RandomForestRegressor(),
                           {"n_estimators": np.linspace(50, 150, 3, dtype=int), "max_depth": [8, 10, 3]}, scoring="r2"),
              GridSearchCV(GradientBoostingRegressor(), {"max_depth": np.linspace(3, 5, 3, dtype=int),
                                                         "n_estimators": np.linspace(50, 150, 3, dtype=int)},
                           scoring="r2")]
