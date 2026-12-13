import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
import streamlit.components.v1 as components
from datetime import datetime

st.set_page_config(page_title="Insights", layout="wide")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
.stApp { background: linear-gradient(160deg, #0b1d3a 0%, #0f2747 50%, #0a3d4f 100%); }
[data-testid="stSidebar"] { background: #071427; border-right: 1px solid rgba(34,211,238,0.25); }
.hero { background: linear-gradient(90deg, #06b6d4, #3b82f6, #22d3ee); padding: 26px; border-radius: 20px; text-align: center; box-shadow: 0 0 40px rgba(34,211,238,0.35); margin-bottom: 8px; }
.hero h1 { font-family: 'Orbitron', sans-serif; color: #ffffff; margin: 0; font-size: 2.6em; letter-spacing: 2px; }
.hero p { font-family: 'Inter', sans-serif; color: #e0f2fe; margin: 8px 0 0 0; }
.stamp { font-family: 'Inter', sans-serif; color: #94a3b8; font-size: 0.9em; text-align: center; margin-bottom: 18px; }
.h-level1 { font-family: 'Orbitron', sans-serif; color: #22d3ee; font-size: 2.2em; margin: 34px 0 12px 0; }
.h-level2 { font-family: 'Orbitron', sans-serif; color: #a5f3fc; font-size: 1.7em; margin: 26px 0 10px 0; }
.h-level3 { font-family: 'Orbitron', sans-serif; color: #c4b5fd; font-size: 1.3em; margin: 20px 0 8px 0; }
.h-level4 { font-family: 'Orbitron', sans-serif; color: #f9a8d4; font-size: 1.1em; margin: 16px 0 6px 0; }
.reveal { opacity: 0; }
.reveal.visible { opacity: 1; animation: slideUp 0.9s ease-out; }
.key-card { border-radius: 20px; padding: 24px; background: linear-gradient(135deg, rgba(34,211,238,0.15), rgba(59,130,246,0.15)); border: 1px solid rgba(34,211,238,0.5); box-shadow: 0 0 35px rgba(34,211,238,0.25); text-align: center; font-family: 'Inter', sans-serif; color: #e0f2fe; }
.key-card .big { font-family: 'Orbitron', sans-serif; font-size: 2.4em; color: #ffffff; font-weight: 800; }
.chart-block { border-radius: 18px; padding: 14px; margin-bottom: 6px; background: rgba(255,255,255,0.03); border: 1px solid rgba(34,211,238,0.25); box-shadow: 0 0 30px rgba(34,211,238,0.12); animation: fadeIn 1.2s ease-out; }
.chart-summary { font-family: 'Inter', sans-serif; color: #cbd5e1; font-size: 0.95em; margin: 0 0 26px 6px; }
.chart-note { font-family: 'Inter', sans-serif; color: #94a3b8; font-size: 0.9em; margin: 0 0 24px 6px; }
.alert-ok { border-radius: 12px; padding: 10px 14px; margin: 6px 0; background: rgba(52,211,153,0.10); border-left: 4px solid #34d399; color: #d1fae5; font-family: 'Inter', sans-serif; }
.alert-high { border-radius: 12px; padding: 10px 14px; margin: 6px 0; background: rgba(251,113,133,0.10); border-left: 4px solid #fb7185; color: #ffe4e6; font-family: 'Inter', sans-serif; }
.share-bar { height: 16px; border-radius: 10px; background: rgba(255,255,255,0.1); overflow: hidden; margin-top: 10px; }
.share-fill { height: 100%; background: linear-gradient(90deg, #22d3ee, #facc15); border-radius: 10px; animation: grow 1.4s ease-out; }
.empty { border-radius: 14px; padding: 18px; background: rgba(250,204,21,0.08); border: 1px dashed rgba(250,204,21,0.6); color: #fde68a; }
@keyframes slideUp { from { opacity: 0; transform: translateY(50px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeIn { from { opacity: 0; transform: scale(0.97); } to { opacity: 1; transform: scale(1); } }
@keyframes grow { from { width: 0%; } }
</style>
<div class="hero">
    <h1>Insights and Alerts</h1>
    <p>Churn findings, country alerts and unusual patterns in one view</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

df = load_data()
HIST_COLOURS = ["#f472b6", "#a855f7", "#facc15"]
COOL_WARM = ["#22d3ee", "#3b82f6", "#a855f7", "#f472b6", "#fb7185", "#facc15"]

st.markdown(f'<div class="stamp">Data loaded at {datetime.now().strftime("%d %b %Y, %H:%M")}</div>', unsafe_allow_html=True)

st.sidebar.markdown("## Bank Analytics")
st.sidebar.page_link("app.py", label="Dashboard", icon="📊")
st.sidebar.page_link("pages/2_Insights.py", label="Insights", icon="🔍")
st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")
countries = st.sidebar.multiselect("Country", sorted(df["country"].dropna().unique()), default=sorted(df["country"].dropna().unique()))
min_age, max_age = st.sidebar.slider("Age range", int(df["age"].min()), int(df["age"].max()), (18, 90))

filtered = df[df["country"].isin(countries) & df["age"].between(min_age, max_age)]
filter_note = f"Filter applied: {len(countries)} countries, ages {min_age} to {max_age}, {len(filtered):,} customers in view."

st.markdown('<div class="h-level1 reveal">Insights and alerts</div>', unsafe_allow_html=True)

if filtered.empty:
    st.markdown('<div class="empty">No customers match these filters. Widen the country or age range in the sidebar.</div>', unsafe_allow_html=True)
    st.stop()

st.markdown(f'<div class="chart-note">{filter_note}</div>', unsafe_allow_html=True)

overall = filtered["exit_status"].mean() * 100
churn_by_country = filtered.groupby("country")["exit_status"].mean() * 100
top_country = churn_by_country.idxmax()

st.markdown('<div class="h-level2 reveal">Key finding</div>', unsafe_allow_html=True)
st.markdown(f'<div class="key-card reveal"><div>Highest churn country</div><div class="big">{top_country} · {churn_by_country.max():.1f}%</div><div>Overall churn in this view: {overall:.1f}%</div></div>', unsafe_allow_html=True)

st.markdown('<div class="h-level2 reveal">Country alerts</div>', unsafe_allow_html=True)
for country, rate in churn_by_country.items():
    if rate > overall:
        st.markdown(f'<div class="alert-high reveal">Alert: {country} churn is {rate:.1f}%, above the average of {overall:.1f}%.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-ok reveal">{country} churn is {rate:.1f}%, within the average.</div>', unsafe_allow_html=True)

st.markdown('<div class="h-level2 reveal">Churn by country</div>', unsafe_allow_html=True)
bar_df = churn_by_country.reset_index()
bar_df.columns = ["country", "churn_rate"]
fig_bar = px.bar(bar_df, x="country", y="churn_rate", color="churn_rate", color_continuous_scale=COOL_WARM, height=420)
fig_bar.update_traces(marker_line_color="rgba(255,255,255,0.4)", marker_line_width=1.5, hovertemplate="%{x}: %{y:.1f}%<extra></extra>")
fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f1f5f9", size=16), coloraxis_showscale=False, transition=dict(duration=900, easing="cubic-in-out"))
st.markdown('<div class="chart-block">', unsafe_allow_html=True)
st.plotly_chart(fig_bar, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)
st.markdown(f'<div class="chart-summary">Highest: {bar_df.loc[bar_df["churn_rate"].idxmax(), "country"]} at {bar_df["churn_rate"].max():.1f}%. Lowest: {bar_df.loc[bar_df["churn_rate"].idxmin(), "country"]} at {bar_df["churn_rate"].min():.1f}%.</div>', unsafe_allow_html=True)

st.markdown('<div class="h-level2 reveal">Distributions</div>', unsafe_allow_html=True)

def histogram(column, title, summary_label, colour):
    st.markdown(f'<div class="h-level3 reveal">{title}</div>', unsafe_allow_html=True)
    counts, edges = pd.cut(filtered[column].dropna(), bins=30, retbins=True)
    tally = counts.value_counts().sort_index()
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    fig = go.Figure(go.Bar(
        x=centres,
        y=tally.values,
        marker=dict(color=colour, line=dict(color="rgba(255,255,255,0.35)", width=2)),
        hovertemplate="Value around %{x:,.0f}<br>%{y:,} customers<extra></extra>",
    ))
    fig.update_layout(bargap=0.2, height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f1f5f9", size=16), transition=dict(duration=900, easing="cubic-in-out"))
    st.markdown('<div class="chart-block">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    series = filtered[column].dropna()
    st.markdown(f'<div class="chart-summary">{summary_label}: lowest {series.min():,.0f}, highest {series.max():,.0f}, average {series.mean():,.0f}.</div>', unsafe_allow_html=True)

histogram("credit_score", "Credit score", "Credit score", HIST_COLOURS[0])
histogram("acc_balance", "Account balance", "Account balance", HIST_COLOURS[1])
histogram("estimated_salary", "Estimated salary", "Estimated salary", HIST_COLOURS[2])

st.markdown('<div class="h-level2 reveal">Unusual pattern summary</div>', unsafe_allow_html=True)
features = filtered[["acc_balance", "estimated_salary", "age"]].fillna(0)
flags = IsolationForest(contamination=0.01, random_state=42).fit_predict(features)
flagged = (flags == -1).sum()
share = flagged / len(filtered) * 100
st.markdown(f'<div class="key-card reveal"><div>Unusual customers in this view</div><div class="big">{flagged:,}</div><div>{share:.2f}% of customers in view. See the flagged table on the Dashboard for the full list.</div><div class="share-bar"><div class="share-fill" style="width:{min(share * 10, 100):.0f}%"></div></div></div>', unsafe_allow_html=True)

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