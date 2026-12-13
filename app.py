import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.title("Bank Customer Analytics")

df = pd.read_csv("train.csv")
st.write("Rows loaded:", len(df))
st.dataframe(df.head(20))

st.subheader("Churn by Country")
churn_by_country = df.groupby("country")["exit_status"].mean() * 100
st.bar_chart(churn_by_country)

st.subheader("Unusual Customers")
features = df[["acc_balance", "estimated_salary", "age"]]
model = IsolationForest(contamination=0.01, random_state=42)
df["anomaly"] = model.fit_predict(features)
anomalies = df[df["anomaly"] == -1]
st.write("Flagged customers:", len(anomalies))
st.dataframe(anomalies[["customer_id", "country", "acc_balance", "estimated_salary", "age"]])
csv = anomalies.to_csv(index=False).encode("utf-8")
st.download_button("Download flagged customers", csv, "flagged_customers.csv", "text/csv")

