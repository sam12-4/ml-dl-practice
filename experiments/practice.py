import os, joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"


def build_pipeline(num_attributes, cat_attributes):

    num_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    pipeline_result = ColumnTransformer([
        ("num", num_pipeline, num_attributes),
        ("cat", cat_pipeline, cat_attributes)
    ])

    return pipeline_result


if not os.path.exists(MODEL_FILE):

    housing = pd.read_csv("housing.csv")

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    housing["income_cat"] = pd.cut(housing["median_income"],
                                      bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                                      labels=[1, 2, 3, 4, 5])
    
    for train_set, test_set in split.split(housing, housing["income_cat"]):
        housing.loc[test_set].drop("income_cat", axis=1).to_csv("input.csv")
        housing = housing.loc[train_set].drop("income_cat", axis=1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    num_attributes = housing_features.drop("ocean_proximity", axis=1).columns.to_list()
    cat_attributes = ["ocean_proximity"]

    pipeline_result = build_pipeline(num_attributes, cat_attributes)
    pipeline_transform = pipeline_result.fit_transform(housing)

    model = RandomForestRegressor(random_state=42)
    model.fit(pipeline_transform, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline_result, PIPELINE_FILE)

    print("Model Training Successfull!")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")

    transformed_input = pipeline.transform(input_data)
    prediction = model.predict(transformed_input)

    input_data["median_house_value"] = prediction
    input_data.to_csv("output.csv", index=False)

    print("Output saved to output.csv")
