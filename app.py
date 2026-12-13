import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest
import streamlit.components.v1 as components

PALETTE = ["#22d3ee", "#a855f7", "#f472b6", "#facc15", "#34d399", "#fb7185"]

st.set_page_config(page_title="Bank Customer Analytics", layout="wide")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Inter:wght@400;600&family=Space+Mono&display=swap" rel="stylesheet">
<style>
.stApp {
    background: linear-gradient(160deg, #1a0b2e 0%, #2d0a3e 40%, #0a1f2e 100%);
}
.hero {
    background: linear-gradient(90deg, #06b6d4, #a855f7, #ec4899, #f59e0b);
    background-size: 300% 300%;
    animation: gradientShift 8s ease infinite, fadeSpin 1.2s ease-out;
    padding: 34px;
    border-radius: 22px;
    text-align: center;
    box-shadow: 0 0 40px rgba(168, 85, 247, 0.5);
    margin-bottom: 28px;
}
.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: 3em;
    color: #ffffff;
    margin: 0;
    letter-spacing: 2px;
}
.hero p {
    font-family: 'Inter', sans-serif;
    color: #f1f5f9;
    font-size: 1.15em;
    margin: 10px 0 0 0;
}
.block-head {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.2em;
    margin: 30px 0 10px 0;
}
.head-breakdown { color: #22d3ee; }
.head-churn { color: #facc15; }
.head-unusual { color: #fb7185; }
.chart-card {
    border-radius: 20px;
    padding: 14px;
    margin-bottom: 22px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(34, 211, 238, 0.35);
    box-shadow: 0 0 30px rgba(34, 211, 238, 0.15);
    opacity: 0;
}
.chart-card.visible { opacity: 1; }
.card-spin.visible { animation: spinIn 1.1s ease-out; }
.card-flip.visible { animation: flipIn 1.1s ease-out; }
.card-bounce.visible { animation: bounceIn 1.1s ease-out; }
.card-slide.visible { animation: slideUp 1.1s ease-out; }
.card-zoom.visible { animation: zoomIn 1.1s ease-out; }
.reveal { opacity: 0; }
.reveal.visible { opacity: 1; }
.head-breakdown.visible { animation: slideLeft 1s ease-out; }
.head-churn.visible { animation: slideRight 1s ease-out; }
.head-unusual.visible { animation: zoomIn 1s ease-out; }
.table-wrap {
    border-radius: 18px;
    padding: 4px;
    background: linear-gradient(135deg, #22d3ee, #a855f7, #f472b6);
    box-shadow: 0 0 35px rgba(168, 85, 247, 0.45);
    opacity: 0;
}
.table-wrap.visible { opacity: 1; animation: flipIn 1s ease-out; }
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes fadeSpin {
    from { opacity: 0; transform: rotateX(-90deg); }
    to { opacity: 1; transform: rotateX(0deg); }
}
@keyframes spinIn {
    from { opacity: 0; transform: rotate(-360deg) scale(0.5); }
    to { opacity: 1; transform: rotate(0deg) scale(1); }
}
@keyframes flipIn {
    from { opacity: 0; transform: perspective(800px) rotateY(90deg); }
    to { opacity: 1; transform: perspective(800px) rotateY(0deg); }
}
@keyframes bounceIn {
    0% { opacity: 0; transform: translateY(-80px); }
    60% { opacity: 1; transform: translateY(15px); }
    100% { transform: translateY(0); }
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(60px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes slideLeft {
    from { opacity: 0; transform: translateX(120px); }
    to { opacity: 1; transform: translateX(0); }
}
@keyframes slideRight {
    from { opacity: 0; transform: translateX(-120px); }
    to { opacity: 1; transform: translateX(0); }
}
@keyframes zoomIn {
    from { opacity: 0; transform: scale(0.3); }
    to { opacity: 1; transform: scale(1); }
}
</style>
<div class="hero">
    <h1>Bank Customer Analytics</h1>
    <p>Explore customer behaviour, spot unusual activity, and download flagged records</p>
</div>
""", unsafe_allow_html=True)

df = pd.read_csv("train.csv")
st.write("Rows loaded:", len(df))
st.dataframe(df.head(20))

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Space Mono, monospace", color="#f8fafc", size=18),
    transition=dict(duration=900, easing="cubic-in-out"),
)

st.markdown('<div class="block-head head-breakdown reveal">Customer Breakdown</div>', unsafe_allow_html=True)

country_counts = df["country"].value_counts().reset_index()
country_counts.columns = ["country", "count"]
fig1 = px.pie(country_counts, names="country", values="count", color="country", color_discrete_sequence=PALETTE, height=460, hole=0.45)
fig1.update_traces(textfont_size=20, pull=[0.06, 0, 0])
fig1.update_layout(**LAYOUT)
st.markdown('<div class="chart-card card-spin reveal">', unsafe_allow_html=True)
st.plotly_chart(fig1, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

fig2 = px.histogram(df, x="credit_score", nbins=30, color_discrete_sequence=[PALETTE[0]], height=460)
fig2.update_traces(marker_line_width=3, marker_line_color="#05030f", marker_color=PALETTE[0])
fig2.update_layout(bargap=0.25, **LAYOUT)
fig2.update_xaxes(title_font_size=22, tickfont_size=18)
fig2.update_yaxes(title_font_size=22, tickfont_size=18)
st.markdown('<div class="chart-card card-flip reveal">', unsafe_allow_html=True)
st.plotly_chart(fig2, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

fig3 = px.histogram(df, x="acc_balance", nbins=30, color_discrete_sequence=[PALETTE[1]], height=460)
fig3.update_traces(marker_line_width=3, marker_line_color="#05030f", marker_color=PALETTE[1])
fig3.update_layout(bargap=0.25, **LAYOUT)
fig3.update_xaxes(title_font_size=22, tickfont_size=18)
fig3.update_yaxes(title_font_size=22, tickfont_size=18)
st.markdown('<div class="chart-card card-bounce reveal">', unsafe_allow_html=True)
st.plotly_chart(fig3, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

fig4 = px.histogram(df, x="estimated_salary", nbins=30, color_discrete_sequence=[PALETTE[2]], height=460)
fig4.update_traces(marker_line_width=3, marker_line_color="#05030f", marker_color=PALETTE[2])
fig4.update_layout(bargap=0.25, **LAYOUT)
fig4.update_xaxes(title_font_size=22, tickfont_size=18)
fig4.update_yaxes(title_font_size=22, tickfont_size=18)
st.markdown('<div class="chart-card card-slide reveal">', unsafe_allow_html=True)
st.plotly_chart(fig4, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="block-head head-churn reveal">Churn by Country</div>', unsafe_allow_html=True)
churn_by_country = df.groupby("country")["exit_status"].mean().reset_index()
churn_by_country["churn_rate"] = churn_by_country["exit_status"] * 100
fig5 = px.bar(churn_by_country, x="country", y="churn_rate", color="country", color_discrete_sequence=PALETTE, height=460)
fig5.update_layout(**LAYOUT, showlegend=False)
st.markdown('<div class="chart-card card-zoom reveal">', unsafe_allow_html=True)
st.plotly_chart(fig5, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="block-head head-unusual reveal">Unusual Customers</div>', unsafe_allow_html=True)
features = df[["acc_balance", "estimated_salary", "age"]]
model = IsolationForest(contamination=0.01, random_state=42)
df["anomaly"] = model.fit_predict(features)
anomalies = df[df["anomaly"] == -1]
st.write("Flagged customers:", len(anomalies))
st.markdown('<div class="table-wrap reveal">', unsafe_allow_html=True)
st.dataframe(anomalies[["customer_id", "country", "acc_balance", "estimated_salary", "age"]])
st.markdown('</div>', unsafe_allow_html=True)
csv = anomalies.to_csv(index=False).encode("utf-8")
st.download_button("Download flagged customers", csv, "flagged_customers.csv", "text/csv")

components.html("""
<script>
const doc = window.parent.document;
function reveal() {
  const items = doc.querySelectorAll('.reveal');
  const trigger = window.parent.innerHeight * 0.9;
  items.forEach(el => {
    if (el.getBoundingClientRect().top < trigger) el.classList.add('visible');
  });
}
doc.addEventListener('scroll', reveal, true);
setInterval(reveal, 300);
</script>
""", height=0)