import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error




# 1. read data
housing = pd.read_csv("housing.csv")

# 2. Create a Stratified test Set

housing["cat_income"] = pd.cut(housing["median_income"],
                               bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                               labels=[1, 2, 3, 4, 5])

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing["cat_income"]):
    strat_train_set = housing.loc[train_index].drop("cat_income", axis=1)
    strat_test_set = housing.loc[test_index].drop("cat_income", axis=1)


housing = strat_train_set.copy()

# 3. Separate features and labels

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# print(housing, housing_labels)

# 4. Seperate numerical and categorical columns

cat_attributes = ["ocean_proximity"]
num_attributes = housing.drop("ocean_proximity", axis=1).columns.tolist()

# 5. Making the pipeline

# Numerical pipeline

num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])  

# categorical pipeline

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 6. Applying the Column Transformer

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)  
])

data_processed = full_pipeline.fit_transform(housing)

# print(data_processed.shape)


# 7. Making the model

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(data_processed, housing_labels)
lin_pred = lin_reg.predict(data_processed)
# lin_rmse = root_mean_squared_error( housing_labels, lin_pred)
# print(lin_rmse)
lin_rmses = -cross_val_score(lin_reg, data_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Linear Regression \n",pd.Series(lin_rmses).describe())

# Decesion Tree
dec_reg = DecisionTreeRegressor()
dec_reg.fit(data_processed, housing_labels)
dec_pred = dec_reg.predict(data_processed)
# dec_rmse = root_mean_squared_error( housing_labels, dec_pred)
# print("The root mean square error of desecion tree is",dec_rmse)
dec_rmses = -cross_val_score(dec_reg, data_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Decesion Tree \n", pd.Series(dec_rmses).describe())

# Random forest
ran_reg = RandomForestRegressor()
ran_reg.fit(data_processed, housing_labels)
ran_pred = ran_reg.predict(data_processed)
# ran_rmse = root_mean_squared_error( housing_labels, ran_pred)
# print(ran_rmse)
ran_rmses = -cross_val_score(ran_reg, data_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Random forest \n", pd.Series(ran_rmses).describe())
