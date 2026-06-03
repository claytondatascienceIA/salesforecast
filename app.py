"""
SalesForecast — Previsão de Vendas com Série Temporal
Autor: Clayton Dias Santos | Cientista de Dados Sênior
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="SalesForecast", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a0f1e,#0e1525);min-width:270px!important;max-width:270px!important}
[data-testid="stSidebar"] *{color:#e0e0e0!important}
.stRadio label[data-baseweb="radio"]{background:rgba(255,255,255,0.05)!important;border-radius:10px!important;padding:12px 16px!important;margin:0!important;border:1px solid rgba(255,255,255,0.07)!important;display:flex!important;align-items:center!important}
.stRadio label[aria-checked="true"][data-baseweb="radio"]{background:linear-gradient(135deg,rgba(239,159,39,0.25),rgba(216,90,48,0.15))!important;border-color:#EF9F27!important}
.stRadio label[data-baseweb="radio"]>div:first-child{display:none!important}
.stRadio label[data-baseweb="radio"] p{font-size:14px!important;font-weight:600!important}
.stRadio div[role="radiogroup"]{gap:5px!important;display:flex!important;flex-direction:column!important;padding:0 12px!important}
.metric-card{background:#0c1220;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:1rem 1.2rem;text-align:center}
.metric-label{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
.metric-value{font-size:26px;font-weight:700}
#MainMenu,footer{visibility:hidden}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Treinando modelo...")
def train():
    np.random.seed(42)
    n_dias = 730
    datas = pd.date_range("2022-01-01", periods=n_dias, freq="D")
    tendencia   = np.linspace(50000, 90000, n_dias)
    sazonal_sem = 8000 * np.sin(2*np.pi*np.arange(n_dias)/7)
    sazonal_ano = 15000 * np.sin(2*np.pi*np.arange(n_dias)/365 - np.pi/2)
    ruido       = np.random.normal(0, 3000, n_dias)
    vendas = np.clip(tendencia+sazonal_sem+sazonal_ano+ruido, 0, None)

    df = pd.DataFrame({"data":datas,"vendas":vendas.round(2)})
    df["dia_semana"] = df["data"].dt.dayofweek
    df["mes"]        = df["data"].dt.month
    df["trimestre"]  = df["data"].dt.quarter
    df["dia_ano"]    = df["data"].dt.dayofyear
    df["fim_semana"] = (df["dia_semana"]>=5).astype(int)
    df["media_7d"]   = df["vendas"].rolling(7).mean()
    df["media_30d"]  = df["vendas"].rolling(30).mean()
    df["lag_1"]      = df["vendas"].shift(1)
    df["lag_7"]      = df["vendas"].shift(7)
    df.dropna(inplace=True)

    FEATURES = ["dia_semana","mes","trimestre","dia_ano","fim_semana","media_7d","media_30d","lag_1","lag_7"]
    split = int(len(df)*0.8)
    model = GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=5,random_state=42)
    model.fit(df.iloc[:split][FEATURES], df.iloc[:split]["vendas"])

    y_pred = model.predict(df.iloc[split:][FEATURES])
    y_test = df.iloc[split:]["vendas"]
    mae  = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test-y_pred)/y_test))*100
    rmse = np.sqrt(mean_squared_error(y_test,y_pred))

    return model, df, FEATURES, mae, mape, rmse

model, df, FEATURES, mae, mape, rmse = train()

def forecast(n_days):
    df_work = df.copy()
    preds = []
    for _ in range(n_days):
        last = df_work.iloc[-1]
        nd = last["data"] + pd.Timedelta(days=1)
        row = {"data":nd,"dia_semana":nd.dayofweek,"mes":nd.month,"trimestre":nd.quarter,
               "dia_ano":nd.dayofyear,"fim_semana":int(nd.dayofweek>=5),
               "media_7d":df_work["vendas"].iloc[-7:].mean(),
               "media_30d":df_work["vendas"].iloc[-30:].mean(),
               "lag_1":df_work["vendas"].iloc[-1],"lag_7":df_work["vendas"].iloc[-7]}
        pred = model.predict(pd.DataFrame([row])[FEATURES])[0]
        row["vendas"] = pred
        preds.append({"Data":nd.strftime("%d/%m/%Y"),"Previsão de Vendas":f"R$ {pred:,.0f}"})
        df_work = pd.concat([df_work, pd.DataFrame([row])], ignore_index=True)
    return pd.DataFrame(preds)

with st.sidebar:
    st.markdown("<div style='padding:24px 20px 16px;border-bottom:1px solid rgba(255,255,255,0.07)'><div style='font-size:22px;font-weight:700;color:#fff'>📈 SalesForecast</div><div style='font-size:12px;color:#6b7280;margin-top:4px'>Clayton Dias Santos</div></div>", unsafe_allow_html=True)
    st.markdown("<div style='padding:16px 16px 4px;font-size:10px;color:#4b5563;letter-spacing:.1em;text-transform:uppercase'>Navegação</div>", unsafe_allow_html=True)
    pagina = st.radio("", ["🏠  Home","🔮  Previsão","📊  Painel Analítico","🤖  Métricas"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"""<div style='padding:4px 20px 12px'>
    <div style='background:rgba(239,159,39,0.12);border:1px solid rgba(239,159,39,0.25);border-radius:10px;padding:10px 14px;margin-bottom:10px'>
        <div style='font-size:10px;color:#6b7280'>MAPE</div>
        <div style='font-size:22px;font-weight:700;color:#EF9F27'>{mape:.2f}%</div>
        <div style='font-size:10px;color:#4b5563'>MAE: R$ {mae:,.0f}</div>
    </div></div>""", unsafe_allow_html=True)

if pagina == "🏠  Home":
    st.markdown("# 📈 SalesForecast")
    st.markdown("Previsão de vendas diárias para rede de varejo com **Gradient Boosting** e features de série temporal — sazonalidade semanal, mensal e lags históricos.")
    st.markdown("---")
    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f"""<div class='metric-card'><div class='metric-label'>MAPE</div><div class='metric-value' style='color:#EF9F27'>{mape:.2f}%</div></div>""",unsafe_allow_html=True)
    c2.markdown(f"""<div class='metric-card'><div class='metric-label'>MAE</div><div class='metric-value' style='color:#378ADD'>R$ {mae:,.0f}</div></div>""",unsafe_allow_html=True)
    c3.markdown(f"""<div class='metric-card'><div class='metric-label'>RMSE</div><div class='metric-value'>R$ {rmse:,.0f}</div></div>""",unsafe_allow_html=True)
    c4.markdown("""<div class='metric-card'><div class='metric-label'>Histórico</div><div class='metric-value'>730 dias</div></div>""",unsafe_allow_html=True)

elif pagina == "🔮  Previsão":
    st.markdown("# 🔮 Previsão de Vendas")
    n_days = st.slider("Quantos dias prever?", 7, 30, 14)
    if st.button("Gerar previsão"):
        fc = forecast(n_days)
        st.dataframe(fc, use_container_width=True, hide_index=True)

elif pagina == "📊  Painel Analítico":
    st.markdown("# 📊 Painel Analítico")
    ultimos = df.tail(90)
    fig,ax = plt.subplots(figsize=(12,4))
    ax.plot(ultimos["data"], ultimos["vendas"], color="#EF9F27", linewidth=1.5, alpha=0.9)
    ax.fill_between(ultimos["data"], ultimos["vendas"], alpha=0.1, color="#EF9F27")
    ax.set_facecolor("#0c1220"); fig.patch.set_facecolor("#0c1220")
    ax.tick_params(colors="white"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333"); ax.spines["bottom"].set_color("#333")
    ax.set_title("Vendas diárias — últimos 90 dias", color="white", pad=12)
    st.pyplot(fig); plt.close()

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### Vendas por dia da semana")
        dias = ["Seg","Ter","Qua","Qui","Sex","Sáb","Dom"]
        med = df.groupby("dia_semana")["vendas"].mean().values
        fig,ax = plt.subplots(figsize=(6,3.5))
        ax.bar(dias, med, color=["#378ADD"]*5+["#1D9E75"]*2, edgecolor="none", width=0.6)
        ax.set_facecolor("#0c1220"); fig.patch.set_facecolor("#0c1220")
        ax.tick_params(colors="white"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        st.pyplot(fig); plt.close()
    with c2:
        st.markdown("#### Vendas por mês")
        meses = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
        med_m = df.groupby("mes")["vendas"].mean().values
        fig,ax = plt.subplots(figsize=(6,3.5))
        ax.bar(meses[:len(med_m)], med_m, color="#D85A30", edgecolor="none", width=0.6)
        ax.set_facecolor("#0c1220"); fig.patch.set_facecolor("#0c1220")
        ax.tick_params(colors="white",labelrotation=30); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        st.pyplot(fig); plt.close()

elif pagina == "🤖  Métricas":
    st.markdown("# 🤖 Métricas do Modelo")
    c1,c2,c3 = st.columns(3)
    c1.markdown(f"""<div class='metric-card'><div class='metric-label'>MAPE</div><div class='metric-value' style='color:#EF9F27'>{mape:.2f}%</div></div>""",unsafe_allow_html=True)
    c2.markdown(f"""<div class='metric-card'><div class='metric-label'>MAE</div><div class='metric-value' style='color:#378ADD'>R$ {mae:,.0f}</div></div>""",unsafe_allow_html=True)
    c3.markdown(f"""<div class='metric-card'><div class='metric-label'>RMSE</div><div class='metric-value'>R$ {rmse:,.0f}</div></div>""",unsafe_allow_html=True)
    st.markdown("---")
    fi = pd.DataFrame({"Feature":FEATURES,"Importância":model.feature_importances_}).sort_values("Importância",ascending=False)
    fig,ax = plt.subplots(figsize=(8,4))
    ax.barh(fi["Feature"][::-1], fi["Importância"][::-1]*100, color="#EF9F27", edgecolor="none", height=0.6)
    ax.set_xlabel("Importância (%)",color="white"); ax.set_facecolor("#0c1220"); fig.patch.set_facecolor("#0c1220")
    ax.tick_params(colors="white"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig); plt.close()
