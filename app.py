import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest
import streamlit.components.v1 as components
from datetime import datetime

st.set_page_config(page_title="Bank Analytics", layout="wide")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
.stApp { background: linear-gradient(160deg, #0b1d3a 0%, #0f2747 50%, #0a3d4f 100%); }
[data-testid="stSidebar"] { background: #071427; border-right: 1px solid rgba(34,211,238,0.25); }
h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; color: #f1f5f9 !important; }
.hero { background: linear-gradient(90deg, #06b6d4, #3b82f6, #22d3ee); padding: 26px; border-radius: 20px; text-align: center; box-shadow: 0 0 40px rgba(34,211,238,0.35); margin-bottom: 8px; }
.hero h1 { color: #ffffff !important; margin: 0; font-size: 2.6em; letter-spacing: 2px; }
.hero p { font-family: 'Inter', sans-serif; color: #e0f2fe; margin: 8px 0 0 0; }
.stamp { font-family: 'Inter', sans-serif; color: #94a3b8; font-size: 0.9em; text-align: center; margin-bottom: 18px; }
.section-title { font-family: 'Orbitron', sans-serif; color: #22d3ee; font-size: 1.6em; margin: 28px 0 10px 0; }
.reveal { opacity: 0; }
.reveal.visible { opacity: 1; animation: slideUp 0.9s ease-out; }
.metric-card { border-radius: 16px; padding: 16px; background: rgba(255,255,255,0.05); border: 1px solid rgba(34,211,238,0.35); box-shadow: 0 0 25px rgba(34,211,238,0.12); }
.metric-card .label { color: #94a3b8; font-size: 0.9em; }
.metric-card .value { color: #ffffff; font-size: 2em; font-weight: 700; font-family: 'Inter', sans-serif; }
.metric-card .note { color: #cbd5e1; font-size: 0.85em; margin-top: 6px; }
.chart-block { border-radius: 18px; padding: 14px; margin-bottom: 6px; background: rgba(255,255,255,0.03); border: 1px solid rgba(34,211,238,0.25); animation: fadeIn 1.2s ease-out; }
.chart-note { font-family: 'Inter', sans-serif; color: #94a3b8; font-size: 0.9em; margin: 0 0 24px 6px; }
.table-head { font-family: 'Inter', sans-serif; color: #e0f2fe; background: rgba(34,211,238,0.08); border-left: 4px solid #22d3ee; padding: 10px 14px; border-radius: 10px; margin-bottom: 10px; }
.empty { border-radius: 14px; padding: 18px; background: rgba(250,204,21,0.08); border: 1px dashed rgba(250,204,21,0.6); color: #fde68a; }
.onboard { border-radius: 14px; padding: 16px; background: rgba(34,211,238,0.08); border: 1px solid rgba(34,211,238,0.35); color: #e0f2fe; }
@keyframes slideUp { from { opacity: 0; transform: translateY(50px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeIn { from { opacity: 0; transform: scale(0.97); } to { opacity: 1; transform: scale(1); } }
</style>
<div class="hero">
    <h1>Bank Customer Analytics</h1>
    <p>Explore customer behaviour, spot unusual activity, and download flagged records</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

df = load_data()
PALETTE = ["#22d3ee", "#3b82f6", "#a855f7", "#f472b6", "#facc15", "#34d399"]

st.markdown(f'<div class="stamp">Data loaded at {datetime.now().strftime("%d %b %Y, %H:%M")}</div>', unsafe_allow_html=True)

st.sidebar.markdown("## Bank Analytics")
st.sidebar.page_link("app.py", label="Dashboard", icon="📊")
st.sidebar.page_link("pages/2_Insights.py", label="Insights", icon="🔍")
st.sidebar.markdown("---")
st.sidebar.markdown("### Search and filters")
search_id = st.sidebar.text_input("Customer ID")
countries = st.sidebar.multiselect("Country", sorted(df["country"].dropna().unique()), default=sorted(df["country"].dropna().unique()))

filtered = df[df["country"].isin(countries)]
filter_note = f"Filter applied: {len(countries)} countries selected, {len(filtered):,} customers in view."

st.markdown('<div class="onboard">New here? Search a customer ID in the sidebar, or scroll down to see the charts and flagged customers.</div>', unsafe_allow_html=True)

st.markdown('<div class="section-title reveal">Key numbers</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-card reveal"><div class="label">Total customers</div><div class="value">{len(df):,}</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card reveal"><div class="label">Churn rate</div><div class="value">{df["exit_status"].mean() * 100:.1f}%</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card reveal"><div class="label">Missing country</div><div class="value">{df["country"].isna().sum():,}</div><div class="note">Left out of country charts, since no country is recorded.</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-card reveal"><div class="label">Missing balance</div><div class="value">{df["acc_balance"].isna().sum():,}</div><div class="note">Shown as 0 in the balance charts, so review these records.</div></div>', unsafe_allow_html=True)

if search_id:
    st.markdown('<div class="section-title reveal">Customer search</div>', unsafe_allow_html=True)
    result = filtered[filtered["customer_id"].astype(str) == search_id.strip()]
    if result.empty:
        st.markdown('<div class="empty">No customer matches that ID in the selected countries. Check the ID or widen the country filter.</div>', unsafe_allow_html=True)
    else:
        st.dataframe(result, use_container_width=True, hide_index=True)

st.markdown('<div class="section-title reveal">Customer breakdown by country</div>', unsafe_allow_html=True)
if filtered.empty:
    st.markdown('<div class="empty">No countries selected. Choose at least one country in the sidebar.</div>', unsafe_allow_html=True)
else:
    cc = filtered["country"].value_counts().reset_index()
    cc.columns = ["country", "count"]
    cc["label"] = cc["country"] + " (" + cc["count"].map("{:,}".format) + ")"
    fig = px.pie(cc, names="label", values="count", color_discrete_sequence=PALETTE, hole=0.5, height=440)
    fig.update_traces(textinfo="percent+label", textfont_size=16)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f1f5f9", size=16), showlegend=False)
    st.markdown('<div class="chart-block reveal">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chart-note">{filter_note}</div>', unsafe_allow_html=True)

st.markdown('<div class="section-title reveal">Unusual customers</div>', unsafe_allow_html=True)
features = df[["acc_balance", "estimated_salary", "age"]].fillna(0)
flags = IsolationForest(contamination=0.01, random_state=42).fit_predict(features)
anomalies = df[flags == -1]
anomalies = anomalies[anomalies["country"].isin(countries)]
sort_by = st.selectbox("Sort flagged customers by", ["acc_balance", "estimated_salary", "age"], index=0)
anomalies = anomalies.sort_values(sort_by, ascending=False)
st.markdown(f'<div class="table-head reveal">Flagged customers in view: {len(anomalies):,}, sorted by {sort_by} (highest first)</div>', unsafe_allow_html=True)
if anomalies.empty:
    st.markdown('<div class="empty">No flagged customers in the selected countries.</div>', unsafe_allow_html=True)
else:
    st.dataframe(anomalies[["customer_id", "country", "acc_balance", "estimated_salary", "age"]], use_container_width=True, hide_index=True)
    st.download_button("Download flagged customers", anomalies.to_csv(index=False).encode("utf-8"), "flagged_customers.csv", "text/csv")

st.download_button("Download full filtered customer list", filtered.to_csv(index=False).encode("utf-8"), "filtered_customers.csv", "text/csv")

components.html("""
<script>
const doc = window.parent.document;
function reveal() {
  const trigger = window.parent.innerHeight * 0.9;
  doc.querySelectorAll('.reveal').forEach(el => {
    if (el.getBoundingClientRect().top < trigger) el.classList.add('visible');
  });
}
doc.addEventListener('scroll', reveal, true);
setInterval(reveal, 300);
</script>
""", height=0)