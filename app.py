"""
SalesForecast — Previsão de Vendas com Série Temporal
Autor: Clayton Dias Santos | Cientista de Dados Sênior
Identidade visual: Laranja/Vermelho — performance e crescimento
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

P1  = "#FF6B35"  # laranja principal
P2  = "#E85D04"  # laranja escuro
P3  = "#FFD166"  # amarelo destaque
BG  = "#0f0900"
BG2 = "#150d00"
BG3 = "#1c1200"

st.set_page_config(page_title="SalesForecast", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{{font-family:'Space Grotesk',sans-serif!important}}
[data-testid="stSidebar"]{{background:linear-gradient(180deg,{BG},{BG2})!important;min-width:275px!important;max-width:275px!important;border-right:1px solid rgba(255,107,53,0.12)!important}}
[data-testid="stSidebar"] *{{color:#e8c9a0!important}}
.stRadio div[role="radiogroup"]{{gap:5px!important;display:flex!important;flex-direction:column!important;padding:0 12px!important}}
.stRadio label[data-baseweb="radio"]{{background:rgba(255,107,53,0.05)!important;border-radius:10px!important;padding:13px 16px!important;margin:0!important;border:1px solid rgba(255,107,53,0.1)!important;display:flex!important;align-items:center!important;transition:all 0.2s!important}}
.stRadio label[data-baseweb="radio"]:hover{{background:rgba(255,107,53,0.12)!important;border-color:rgba(255,107,53,0.35)!important;transform:translateX(3px)!important}}
.stRadio label[aria-checked="true"][data-baseweb="radio"]{{background:linear-gradient(135deg,rgba(255,107,53,0.2),rgba(232,93,4,0.1))!important;border-color:{P1}!important;box-shadow:0 0 10px rgba(255,107,53,0.2)!important;transform:translateX(3px)!important}}
.stRadio label[data-baseweb="radio"]>div:first-child{{display:none!important}}
.stRadio label[data-baseweb="radio"] p{{font-size:14px!important;font-weight:600!important;color:#e8c9a0!important}}
.kpi{{background:{BG3};border:1px solid rgba(255,107,53,0.12);border-radius:14px;padding:1.1rem 1.3rem;text-align:center}}
.kpi-label{{font-size:10px;color:#7a4a2a;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px;font-family:'JetBrains Mono',monospace}}
.kpi-value{{font-size:26px;font-weight:700}}
#MainMenu,footer{{visibility:hidden}}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Treinando SalesForecast...")
def train():
    np.random.seed(42); n=730
    datas=pd.date_range("2022-01-01",periods=n,freq="D")
    tendencia=np.linspace(50000,90000,n)
    sazonal_sem=8000*np.sin(2*np.pi*np.arange(n)/7)
    sazonal_ano=15000*np.sin(2*np.pi*np.arange(n)/365-np.pi/2)
    ruido=np.random.normal(0,3000,n)
    vendas=np.clip(tendencia+sazonal_sem+sazonal_ano+ruido,0,None)
    df=pd.DataFrame({"data":datas,"vendas":vendas.round(2)})
    df["dia_semana"]=df["data"].dt.dayofweek; df["mes"]=df["data"].dt.month
    df["trimestre"]=df["data"].dt.quarter;    df["dia_ano"]=df["data"].dt.dayofyear
    df["fim_semana"]=(df["dia_semana"]>=5).astype(int)
    df["media_7d"]=df["vendas"].rolling(7).mean(); df["media_30d"]=df["vendas"].rolling(30).mean()
    df["lag_1"]=df["vendas"].shift(1); df["lag_7"]=df["vendas"].shift(7)
    df.dropna(inplace=True)
    FEATS=["dia_semana","mes","trimestre","dia_ano","fim_semana","media_7d","media_30d","lag_1","lag_7"]
    split=int(len(df)*0.8)
    model=GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=5,random_state=42)
    model.fit(df.iloc[:split][FEATS],df.iloc[:split]["vendas"])
    yp=model.predict(df.iloc[split:][FEATS]); yt=df.iloc[split:]["vendas"]
    mae=mean_absolute_error(yt,yp); mape=np.mean(np.abs((yt-yp)/yt))*100
    rmse=np.sqrt(mean_squared_error(yt,yp))
    return model,df,FEATS,mae,mape,rmse

model,df,FEATS,mae,mape,rmse=train()

def fig_style(fig,ax):
    ax.set_facecolor(BG3); fig.patch.set_facecolor(BG2)
    ax.tick_params(colors="#c48a60",labelsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2a1800"); ax.spines["bottom"].set_color("#2a1800")

def forecast(n_days):
    df_w=df.copy(); preds=[]
    for _ in range(n_days):
        last=df_w.iloc[-1]; nd=last["data"]+pd.Timedelta(days=1)
        row={"data":nd,"dia_semana":nd.dayofweek,"mes":nd.month,"trimestre":nd.quarter,
             "dia_ano":nd.dayofyear,"fim_semana":int(nd.dayofweek>=5),
             "media_7d":df_w["vendas"].iloc[-7:].mean(),"media_30d":df_w["vendas"].iloc[-30:].mean(),
             "lag_1":df_w["vendas"].iloc[-1],"lag_7":df_w["vendas"].iloc[-7]}
        pred=model.predict(pd.DataFrame([row])[FEATS])[0]
        row["vendas"]=pred
        preds.append({"Data":nd.strftime("%d/%m/%Y"),"Dia":["Seg","Ter","Qua","Qui","Sex","Sáb","Dom"][nd.dayofweek],"Previsão":f"R$ {pred:,.0f}"})
        df_w=pd.concat([df_w,pd.DataFrame([row])],ignore_index=True)
    return pd.DataFrame(preds)

with st.sidebar:
    st.markdown(f"""<div style='padding:28px 20px 18px;border-bottom:1px solid rgba(255,107,53,0.12)'>
        <div style='display:flex;align-items:center;gap:10px;margin-bottom:6px'>
            <span style='font-size:26px'>📈</span>
            <span style='font-size:19px;font-weight:700;color:#fff;letter-spacing:-0.3px'>SalesForecast</span>
        </div>
        <div style='font-size:11px;color:#7a4a2a;padding-left:36px'>Clayton Dias Santos</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("<div style='padding:16px 16px 4px;font-size:10px;color:#4a2a10;letter-spacing:.12em;text-transform:uppercase;font-family:monospace'>Navegação</div>", unsafe_allow_html=True)
    pagina=st.radio("",["🏠  Home","🔮  Previsão","📊  Painel Analítico","🤖  Métricas"],label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"""<div style='padding:4px 18px 16px'>
      <div style='background:rgba(255,107,53,0.1);border:1px solid rgba(255,107,53,0.25);border-radius:12px;padding:12px 14px;margin-bottom:10px'>
        <div style='font-size:10px;color:#7a4a2a;font-family:monospace;margin-bottom:3px'>MAPE</div>
        <div style='font-size:24px;font-weight:700;color:{P1}'>{mape:.2f}%</div>
        <div style='font-size:10px;color:#4a2a10;font-family:monospace'>MAE: R$ {mae:,.0f}</div>
      </div>
      <div style='display:grid;grid-template-columns:1fr 1fr;gap:8px'>
        <div style='background:rgba(255,255,255,0.03);border:1px solid rgba(255,107,53,0.08);border-radius:10px;padding:10px 12px'>
          <div style='font-size:10px;color:#7a4a2a'>Histórico</div>
          <div style='font-size:18px;font-weight:700;color:#e8c9a0'>730d</div>
        </div>
        <div style='background:rgba(255,255,255,0.03);border:1px solid rgba(255,107,53,0.08);border-radius:10px;padding:10px 12px'>
          <div style='font-size:10px;color:#7a4a2a'>Modelo</div>
          <div style='font-size:13px;font-weight:700;color:#e8c9a0'>GBM</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

if pagina=="🏠  Home":
    st.markdown("<h1 style='font-size:2.2rem;font-weight:700;color:#fff'>📈 SalesForecast</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#c48a60;font-size:16px;margin-bottom:2rem'>Previsão de vendas diárias com <b style='color:{P1}'>Gradient Boosting</b> e features de série temporal — sazonalidade semanal, mensal e lags históricos.</p>", unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    for col,label,val,color in [(c1,"MAPE",f"{mape:.2f}%",P1),(c2,"MAE",f"R$ {mae:,.0f}","#c48a60"),(c3,"RMSE",f"R$ {rmse:,.0f}","#e8c9a0"),(c4,"Histórico","730 dias","#e8c9a0")]:
        col.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value' style='color:{color};font-size:{"20px" if len(val)>8 else "26px"}'>{val}</div></div>",unsafe_allow_html=True)

elif pagina=="🔮  Previsão":
    st.markdown("# 🔮 Previsão de Vendas")
    n_days=st.slider("Quantos dias prever?",7,30,14)
    if st.button(f"Gerar previsão para {n_days} dias →"):
        fc=forecast(n_days)
        # Gráfico da previsão
        vals=[float(v.replace("R$ ","").replace(",","")) for v in fc["Previsão"]]
        fig,ax=plt.subplots(figsize=(12,3.5))
        ax.plot(range(len(vals)),vals,color=P1,linewidth=2.5,marker="o",markersize=5,markerfacecolor=P3)
        ax.fill_between(range(len(vals)),vals,alpha=0.15,color=P1)
        for i,v in enumerate(vals):
            if i%3==0: ax.text(i,v+500,f"R${v/1000:.0f}k",ha="center",fontsize=8,color=P3)
        ax.set_xticks(range(len(fc))); ax.set_xticklabels(fc["Data"],rotation=35,ha="right",fontsize=8)
        ax.set_ylabel("Vendas (R$)",color="#c48a60"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"R${x/1000:.0f}k"))
        fig_style(fig,ax); st.pyplot(fig); plt.close()
        st.dataframe(fc,use_container_width=True,hide_index=True)

elif pagina=="📊  Painel Analítico":
    st.markdown("# 📊 Painel Analítico")
    ultimos=df.tail(90)
    fig,ax=plt.subplots(figsize=(12,3.5))
    ax.plot(ultimos["data"],ultimos["vendas"],color=P1,linewidth=1.8,alpha=0.9)
    ax.fill_between(ultimos["data"],ultimos["vendas"],alpha=0.12,color=P1)
    ax.set_title("Vendas diárias — últimos 90 dias",color="white",pad=12,fontsize=13)
    ax.set_ylabel("R$",color="#c48a60"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"R${x/1000:.0f}k"))
    fig_style(fig,ax); st.pyplot(fig); plt.close()

    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### Média de vendas por dia da semana")
        dias=["Seg","Ter","Qua","Qui","Sex","Sáb","Dom"]
        med=df.groupby("dia_semana")["vendas"].mean().values
        fig,ax=plt.subplots(figsize=(6,3.5))
        colors=[P1]*5+[P3]*2
        bars=ax.bar(dias,med,color=colors,edgecolor="none",width=0.6)
        for bar,v in zip(bars,med):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+300,f"R${v/1000:.0f}k",ha="center",fontsize=9,color="#fff",fontweight="bold")
        ax.set_ylabel("R$",color="#c48a60"); ax.set_ylim(0,max(med)*1.2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"R${x/1000:.0f}k"))
        fig_style(fig,ax); st.pyplot(fig); plt.close()
    with c2:
        st.markdown("#### Média de vendas por mês")
        meses_label=["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
        med_m=df.groupby("mes")["vendas"].mean()
        fig,ax=plt.subplots(figsize=(6,3.5))
        bars=ax.bar([meses_label[i-1] for i in med_m.index],med_m.values,color=P1,edgecolor="none",width=0.6)
        for bar,v in zip(bars,med_m.values):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+300,f"R${v/1000:.0f}k",ha="center",fontsize=9,color="#fff",fontweight="bold")
        ax.set_ylabel("R$",color="#c48a60"); ax.set_ylim(0,max(med_m.values)*1.2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"R${x/1000:.0f}k"))
        ax.tick_params(labelrotation=30)
        fig_style(fig,ax); st.pyplot(fig); plt.close()

elif pagina=="🤖  Métricas":
    st.markdown("# 🤖 Métricas do Modelo")
    c1,c2,c3=st.columns(3)
    for col,label,val,color in [(c1,"MAPE",f"{mape:.2f}%",P1),(c2,"MAE",f"R$ {mae:,.0f}","#c48a60"),(c3,"RMSE",f"R$ {rmse:,.0f}","#e8c9a0")]:
        col.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value' style='color:{color};font-size:{"20px" if len(val)>8 else "26px"}'>{val}</div></div>",unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Importância das features")
    fi=pd.DataFrame({"Feature":FEATS,"Importância":model.feature_importances_}).sort_values("Importância",ascending=False)
    fig,ax=plt.subplots(figsize=(9,4))
    bars=ax.barh(fi["Feature"][::-1],fi["Importância"][::-1]*100,color=P1,edgecolor="none",height=0.6)
    for bar,v in zip(bars,fi["Importância"][::-1]*100):
        ax.text(v+0.3,bar.get_y()+bar.get_height()/2,f"{v:.1f}%",va="center",fontsize=10,color="#fff",fontweight="bold")
    ax.set_xlabel("Importância (%)",color="#c48a60"); ax.set_xlim(0,max(fi["Importância"]*100)*1.2)
    fig_style(fig,ax); st.pyplot(fig); plt.close()
