import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline



# 1. Read the data set 
housing = pd.read_csv("housing.csv")

# 2. Create a Stratified test Set
housing["income_cat"] = pd.cut(housing["median_income"],
                               bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                               labels=[1, 2, 3, 4, 5])


split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)


split_data = split.split(housing, housing["income_cat"])

for train_index, test_index in split_data:
    strat_train_set = housing.loc[train_index].drop("income_cat", axis =1)
    strat_test_set =  housing.loc[test_index].drop("income_cat", axis =1)  


housing = strat_train_set.copy()


# 3. Seperate features and labels

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)


# print(housing, housing_labels)

# 4. Seperate numerical and categorical columns list

num_attributes = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attributes = ["ocean_proximity"]


# 5. Lets make the pipline

# for numerical columns
num_pipeline = Pipeline([
    ("imputer" , SimpleImputer(strategy="median")),
    ("scaler" , StandardScaler()),
])
# for categorical columns
cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

#Construct the full pipeline
full_pipeline =  ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)
])


# Transform the data
housing_prepared = full_pipeline.fit_transform(housing)

print(housing_prepared.shape)



