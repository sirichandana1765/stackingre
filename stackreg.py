import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.title("Stacking Regression")

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

st.dataframe(df.head())

if st.button("Train Model"):
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    base_models = [
        ("rf", RandomForestRegressor()),
        ("dt", DecisionTreeRegressor())
    ]

    model = StackingRegressor(
        estimators=base_models,
        final_estimator=LinearRegression()
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    st.write("R2 Score:", r2_score(y_test, preds))

    fig = px.scatter(x=y_test, y=preds, title="Actual vs Predicted")
    st.plotly_chart(fig)