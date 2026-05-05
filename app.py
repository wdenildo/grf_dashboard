"""
GRF | Centro de Inteligência Logística
Grupo Raymundo da Fonte — Dashboard Sênior
Analista: Wdenildo Filho
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
#  CONFIG DA PÁGINA
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GRF | Logística Sênior",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────
#  CSS GLOBAL — mobile-first, tema escuro refinado
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700;800&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace !important;
}
.stApp {
    background: #070B0F;
    color: #E2EAF0;
}
.block-container {
    padding: 0.5rem 1rem 2rem 1rem !important;
    max-width: 100% !important;
}

/* ── Esconder elementos padrão Streamlit ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Header customizado ── */
.grf-header {
    background: #0E1318;
    border-bottom: 1px solid #1E2D3D;
    padding: 14px 20px;
    margin: -0.5rem -1rem 1.2rem -1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
.grf-logo {
    font-size: 1.3rem;
    font-weight: 900;
    color: #00D4C8;
    letter-spacing: -0.5px;
}
.grf-subtitle {
    font-size: 0.65rem;
    color: #64748B;
    letter-spacing: 2px;
}
.grf-timestamp {
    font-size: 0.7rem;
    color: #00D4C8;
}

/* ── Status bar ── */
.status-bar {
    background: #141B24;
    border: 1px solid #1E2D3D;
    border-radius: 6px;
    padding: 8px 14px;
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.65rem;
    color: #64748B;
    letter-spacing: 0.8px;
}
.status-ok   { color: #22C55E; }
.status-warn { color: #F59E0B; }
.status-err  { color: #EF4444; }

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
    gap: 10px;
    margin-bottom: 1.2rem;
}
.kpi-card {
    background: #0E1318;
    border: 1px solid #1E2D3D;
    border-radius: 8px;
    padding: 14px 16px 16px;
    position: relative;
    overflow: hidden;
}
.kpi-label {
    font-size: 0.6rem;
    color: #64748B;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 1.6rem;
    font-weight: 800;
    line-height: 1;
}
.kpi-unit  { font-size: 0.75rem; color: #64748B; margin-left: 3px; }
.kpi-delta { font-size: 0.65rem; margin-top: 5px; }
.kpi-sub   { font-size: 0.58rem; color: #64748B; margin-top: 4px; font-style: italic; }
.kpi-bar   {
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 0 0 8px 8px;
}

/* ── Section header ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 1.4rem 0 0.8rem;
}
.section-accent { width: 3px; height: 18px; border-radius: 2px; flex-shrink: 0; }
.section-title  { font-size: 0.68rem; font-weight: 700; color: #E2EAF0; letter-spacing: 1.8px; }
.section-sub    { font-size: 0.6rem; color: #64748B; margin-top: 2px; }

/* ── Panel ── */
.panel {
    background: #0E1318;
    border: 1px solid #1E2D3D;
    border-radius: 8px;
    padding: 18px;
    margin-bottom: 12px;
}

/* ── Tabela de risco ── */
.risk-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.65rem;
    margin-top: 10px;
}
.risk-table th {
    color: #64748B;
    text-align: left;
    padding: 5px 8px;
    border-bottom: 1px solid #1E2D3D;
    font-weight: 500;
    letter-spacing: 0.5px;
}
.risk-table td {
    padding: 6px 8px;
    border-bottom: 1px solid #0E1318;
    color: #E2EAF0;
}
.risk-table tr:hover td { background: #141B24; }

/* ── Rodapé ── */
.grf-footer {
    border-top: 1px solid #1E2D3D;
    padding: 12px 0 4px;
    font-size: 0.58rem;
    color: #64748B;
    letter-spacing: 0.8px;
    text-align: center;
    margin-top: 1rem;
}

/* ── Plotly responsivo ── */
.js-plotly-plot { border-radius: 6px; }

/* ── Mobile tweaks ── */
@media (max-width: 640px) {
    .block-container { padding: 0.3rem 0.6rem 2rem !important; }
    .grf-header { padding: 10px 14px; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .kpi-value { font-size: 1.3rem; }
    .grf-logo { font-size: 1.1rem; }
    .status-bar { gap: 8px; font-size: 0.6rem; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
#  DADOS & CÁLCULOS (cacheados)
# ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def build_data():
    np.random.seed(2025)
    N = 90
    datas = pd.date_range(end=datetime.today(), periods=N, freq="D")

    # OTIF com tendência + sazonalidade semanal + anomalias
    trend        = np.linspace(91.5, 95.2, N)
    sazonalidade = 1.2 * np.sin(2 * np.pi * np.arange(N) / 7)
    otif         = np.clip(trend + sazonalidade + np.random.normal(0, 1.0, N), 82, 99.5)
    anomaly_idx  = [12, 34, 57, 78]
    anomaly_map  = {12: "Paralisação transportadora", 34: "Ruptura Linha Detergente",
                    57: "Greve parcial expedição",    78: "Falha WMS"}
    for i in anomaly_idx:
        otif[i] -= np.random.uniform(5, 11)

    pedidos   = (450 + 30 * np.sin(2 * np.pi * np.arange(N) / 30)
                 + np.random.randint(-40, 40, N)).astype(int)
    entregues = (pedidos * (otif / 100)).astype(int)
    atrasados = pedidos - entregues
    devolvidos= np.maximum(0, np.random.randint(2,18,N) + (atrasados * 0.08).astype(int))

    TRANSP = ["Jadlog", "TNT", "J&T", "Própria"]
    lead_times = {
        "Jadlog":  np.random.normal(2.1, 0.4, N),
        "TNT":     np.random.normal(1.8, 0.3, N),
        "J&T":     np.random.normal(2.6, 0.7, N),
        "Própria": np.random.normal(1.2, 0.2, N),
    }

    semanas = pd.date_range(end=datetime.today(), periods=52, freq="W")
    custo_frete = 41.5 + np.random.normal(0, 1.8, 52) + np.linspace(0, 3.2, 52)
    ocupacao    = np.clip(87 + np.random.normal(0, 2.5, 52), 75, 98)

    LINHAS = ["Água Sanitária", "Detergente Líq.", "Sabão em Pó", "Vinagre", "Higiene Pessoal"]
    LINHAS_MIN = {"Água Sanitária":3000,"Detergente Líq.":2000,"Sabão em Pó":4000,"Vinagre":1500,"Higiene Pessoal":2000}
    LINHAS_MAX = {"Água Sanitária":15000,"Detergente Líq.":10000,"Sabão em Pó":20000,"Vinagre":7000,"Higiene Pessoal":9000}
    estoques = {
        "Água Sanitária":   np.clip(np.random.normal(8500,800,N)+np.linspace(0,1200,N),3000,15000),
        "Detergente Líq.":  np.clip(np.random.normal(5200,600,N)-np.linspace(0,800,N),2000,10000),
        "Sabão em Pó":      np.clip(np.random.normal(11000,1200,N)+np.sin(np.arange(N)/10)*1500,4000,20000),
        "Vinagre":          np.clip(np.random.normal(3200,500,N),1500,7000),
        "Higiene Pessoal":  np.clip(np.random.normal(4800,700,N)+np.linspace(0,600,N),2000,9000),
    }

    TURNOS = ["A (06-14h)", "B (14-22h)", "C (22-06h)"]
    prod_turnos = {
        "A (06-14h)": np.clip(np.random.normal(26000,2200,N),18000,34000),
        "B (14-22h)": np.clip(np.random.normal(24500,2500,N),16000,32000),
        "C (22-06h)": np.clip(np.random.normal(22000,2800,N),14000,30000),
    }

    # SPC
    mu    = np.mean(otif[:30]);  sigma = np.std(otif[:30])
    ucl   = mu + 3*sigma;        lcl   = mu - 3*sigma
    med   = np.median(otif);     mad   = np.median(np.abs(otif - med))
    z_rob = 0.6745*(otif - med)/(mad + 1e-9)
    anomalies_bool = np.abs(z_rob) > 2.5

    # Previsão 14d
    X   = np.arange(N).reshape(-1,1)
    reg = LinearRegression().fit(X, otif)
    X_fc= np.arange(N, N+14).reshape(-1,1)
    fc  = reg.predict(X_fc)
    trend_coef = reg.coef_[0]
    datas_fc   = pd.date_range(start=datas[-1]+timedelta(days=1), periods=14, freq="D")

    # Cp / Cpk
    sigma_o = np.std(otif); mu_o = np.mean(otif)
    cp  = (95 - 90) / (6*sigma_o)
    cpk = min((95-mu_o)/(3*sigma_o), (mu_o-90)/(3*sigma_o))

    # Score de ruptura
    def ruptura(serie, mn, mx):
        atual = serie[-1]
        zona  = (atual-mn)/(mx-mn)*100
        tend  = np.polyfit(range(14), serie[-14:], 1)[0]
        days  = int((atual-mn)/max(-tend,0.01)) if tend<0 else 999
        return round(zona,1), round(tend,1), min(days,999)

    ruptura_scores = {l: ruptura(estoques[l], LINHAS_MIN[l], LINHAS_MAX[l]) for l in LINHAS}
    ruptura_critica = sum(1 for l in LINHAS if ruptura_scores[l][0] < 30)

    # Correlação
    lead_med = np.mean([lead_times[t] for t in TRANSP], axis=0)
    corr_r, corr_p = stats.pearsonr(lead_med, otif)

    # Pareto
    causas = {"Transportadora":38,"Ruptura Estoque":24,"Erro Separação":16,
              "Divergência NF":11,"Problema Embalagem":7,"Outros":4}
    sorted_c = sorted(causas.items(), key=lambda x:-x[1])
    p_labels = [x[0] for x in sorted_c]
    p_vals   = [x[1] for x in sorted_c]
    p_cum    = np.cumsum(p_vals)/sum(p_vals)*100

    # CV móvel
    roll_mean = pd.Series(otif).rolling(7).mean()
    roll_std  = pd.Series(otif).rolling(7).std()
    cv_movel  = (roll_std / roll_mean * 100).values

    return dict(
        N=N, datas=datas, otif=otif, anomalies_bool=anomalies_bool,
        anomaly_idx=anomaly_idx, anomaly_map=anomaly_map,
        pedidos=pedidos, atrasados=atrasados, devolvidos=devolvidos,
        lead_times=lead_times, TRANSP=TRANSP,
        custo_frete=custo_frete, ocupacao=ocupacao, semanas=semanas,
        estoques=estoques, LINHAS=LINHAS, LINHAS_MIN=LINHAS_MIN, LINHAS_MAX=LINHAS_MAX,
        prod_turnos=prod_turnos, TURNOS=TURNOS,
        mu=mu, ucl=ucl, lcl=lcl,
        anomaly_count=int(np.sum(anomalies_bool)),
        fc=fc, datas_fc=datas_fc, trend_coef=trend_coef,
        otif_smooth=savgol_filter(otif,7,2),
        cp=cp, cpk=cpk, mu_o=mu_o, sigma_o=sigma_o,
        ruptura_scores=ruptura_scores, ruptura_critica=ruptura_critica,
        corr_r=corr_r, corr_p=corr_p,
        p_labels=p_labels, p_vals=p_vals, p_cum=p_cum,
        cv_movel=cv_movel,
    )

d = build_data()

# ─────────────────────────────────────────────────────────────────
#  TEMA PLOTLY
# ─────────────────────────────────────────────────────────────────
BG     = "rgba(0,0,0,0)"
SURF   = "#141B24"
BORDER = "#1E2D3D"
TEAL   = "#00D4C8"
TEAL2  = "#007A74"
AMBER  = "#F59E0B"
RED    = "#EF4444"
GREEN  = "#22C55E"
BLUE   = "#3B82F6"
PURPLE = "#A855F7"
TEXT   = "#E2EAF0"
SUB    = "#64748B"
FONT   = "JetBrains Mono, monospace"

BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG,
    font=dict(family=FONT, color=SUB, size=10),
    margin=dict(l=4, r=4, t=20, b=30),
    xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zeroline=False, tickfont=dict(size=9)),
    yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zeroline=False, tickfont=dict(size=9)),
    legend=dict(bgcolor=BG, font=dict(size=9), orientation="h", yanchor="bottom", y=1.02),
    hoverlabel=dict(bgcolor=SURF, bordercolor=BORDER, font=dict(family=FONT, size=11, color=TEXT)),
)

def pconfig(title=""):
    return {"displayModeBar": False, "responsive": True}

# ─────────────────────────────────────────────────────────────────
#  HELPERS HTML
# ─────────────────────────────────────────────────────────────────
def section(title, sub="", color=TEAL):
    return st.markdown(f"""
    <div class="section-header">
        <div class="section-accent" style="background:{color}"></div>
        <div>
            <div class="section-title">{title}</div>
            {'<div class="section-sub">'+sub+'</div>' if sub else ''}
        </div>
    </div>""", unsafe_allow_html=True)

def kpi(label, value, unit="", delta=None, delta_txt="", color=TEAL, alert=False, sub=""):
    bc     = RED if alert else color
    d_html = ""
    if delta is not None:
        dc = GREEN if delta >= 0 else RED
        ar = "▲" if delta >= 0 else "▼"
        d_html = f'<div class="kpi-delta" style="color:{dc}">{ar} {abs(delta):.1f}{"%" if "%" in unit else ""} {delta_txt}</div>'
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div>
            <span class="kpi-value" style="color:{bc}">{value}</span>
            <span class="kpi-unit">{unit}</span>
        </div>
        {d_html}{sub_html}
        <div class="kpi-bar" style="background:linear-gradient(90deg,{bc},transparent)"></div>
    </div>"""

# ─────────────────────────────────────────────────────────────────
#  FIGURAS
# ─────────────────────────────────────────────────────────────────
def fig_spc():
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    fig = go.Figure()
    # Banda UCL/LCL
    fig.add_trace(go.Scatter(x=ds, y=[d["ucl"]]*d["N"], mode="lines",
        line=dict(color=RED,width=1,dash="dash"), name=f"UCL {d['ucl']:.1f}%"))
    fig.add_trace(go.Scatter(x=ds, y=[d["lcl"]]*d["N"], mode="lines",
        line=dict(color=RED,width=1,dash="dash"), name=f"LCL {d['lcl']:.1f}%",
        fill="tonexty", fillcolor="rgba(239,68,68,0.05)"))
    fig.add_trace(go.Scatter(x=ds, y=[d["mu"]]*d["N"], mode="lines",
        line=dict(color=BLUE,width=1,dash="dot"), name=f"Média {d['mu']:.1f}%"))
    fig.add_trace(go.Scatter(x=ds, y=[95.0]*d["N"], mode="lines",
        line=dict(color=GREEN,width=1.5,dash="dot"), name="Meta 95%"))
    # Suavização SG
    fig.add_trace(go.Scatter(x=ds, y=d["otif_smooth"], mode="lines",
        line=dict(color=TEAL2,width=1), name="Tendência SG"))
    # Série real
    cores = [RED if a else TEAL for a in d["anomalies_bool"]]
    sizes = [8 if a else 4 for a in d["anomalies_bool"]]
    fig.add_trace(go.Scatter(x=ds, y=d["otif"], mode="lines+markers",
        line=dict(color=TEAL,width=1.5),
        marker=dict(size=sizes, color=cores, line=dict(color="#070B0F",width=1)),
        name="OTIF Real",
        hovertemplate="<b>%{x}</b><br>OTIF: %{y:.1f}%<extra></extra>"))
    # Anotações de anomalias
    for i in d["anomaly_idx"]:
        if i < d["N"]:
            fig.add_annotation(x=ds[i], y=d["otif"][i],
                text=d["anomaly_map"][i][:22], showarrow=True, arrowhead=2,
                arrowcolor=RED, font=dict(size=8,color=RED),
                bgcolor=SURF, bordercolor=RED, borderwidth=1, ax=35, ay=-32)
    # Previsão
    ds_fc = [x.strftime("%d/%m") for x in d["datas_fc"]]
    fig.add_trace(go.Scatter(x=ds_fc, y=d["fc"], mode="lines+markers",
        line=dict(color=AMBER,width=1.5,dash="dash"),
        marker=dict(size=4,color=AMBER), name="Previsão 14d"))
    fig.update_layout(**BASE, height=300)
    fig.update_xaxes(nticks=15, tickangle=-45)
    fig.update_yaxes(range=[78,101], ticksuffix="%")
    return fig

def fig_cv():
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ds, y=d["cv_movel"], mode="lines",
        fill="tozeroy", fillcolor="rgba(0,212,200,0.07)",
        line=dict(color=TEAL,width=1.5), name="CV 7d",
        hovertemplate="%{x}<br>CV: %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=2.0, line_dash="dash", line_color=AMBER, line_width=1,
        annotation_text="Limite 2%", annotation_font_size=9)
    fig.update_layout(**BASE, height=180)
    fig.update_xaxes(nticks=12, tickangle=-45)
    fig.update_yaxes(ticksuffix="%")
    return fig

def fig_pareto():
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    cores = [TEAL if i<3 else TEAL2 for i in range(len(d["p_labels"]))]
    fig.add_trace(go.Bar(x=d["p_labels"], y=d["p_vals"], name="Freq.",
        marker_color=cores, marker_line_color=BORDER, marker_line_width=1,
        hovertemplate="%{x}<br>%{y} ocorrências<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=d["p_labels"], y=d["p_cum"], mode="lines+markers",
        name="% Acum.", line=dict(color=AMBER,width=2),
        marker=dict(size=6,color=AMBER),
        hovertemplate="%{x}<br>Acum: %{y:.1f}%<extra></extra>"), secondary_y=True)
    fig.add_hline(y=80, line_dash="dot", line_color=RED, line_width=1,
        annotation_text="80%", annotation_font_size=9, secondary_y=True)
    layout = {**BASE}
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout, height=240)
    fig.update_yaxes(secondary_y=False, gridcolor=BORDER, tickfont=dict(size=9))
    fig.update_yaxes(secondary_y=True, range=[0,105], ticksuffix="%", tickfont=dict(size=9))
    fig.update_xaxes(tickfont=dict(size=8), gridcolor=BORDER)
    return fig

def fig_boxplot():
    cores = [TEAL, BLUE, AMBER, PURPLE]
    fig = go.Figure()
    for i, t in enumerate(d["TRANSP"]):
        r, g, b_ = int(cores[i][1:3],16), int(cores[i][3:5],16), int(cores[i][5:7],16)
        fig.add_trace(go.Box(y=d["lead_times"][t], name=t,
            marker_color=cores[i], line_color=cores[i],
            fillcolor=f"rgba({r},{g},{b_},0.15)",
            boxpoints="outliers", jitter=0.3,
            hovertemplate=f"{t}<br>%{{y:.2f}}d<extra></extra>"))
    fig.update_layout(**BASE, height=240)
    fig.update_yaxes(title_text="Dias", tickfont=dict(size=9))
    return fig

def fig_estoque():
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    cores_l = [TEAL, BLUE, AMBER, GREEN, PURPLE]
    fig = go.Figure()
    for i, linha in enumerate(d["LINHAS"]):
        fig.add_trace(go.Scatter(x=ds, y=d["estoques"][linha], mode="lines",
            name=linha, line=dict(color=cores_l[i],width=1.5),
            hovertemplate=f"{linha}<br>%{{x}}: %{{y:,.0f}} un<extra></extra>"))
        fig.add_hline(y=d["LINHAS_MIN"][linha], line_dash="dot",
            line_color=cores_l[i], line_width=0.5, opacity=0.4)
    fig.update_layout(**BASE, height=260)
    fig.update_xaxes(nticks=12, tickangle=-45)
    fig.update_yaxes(tickformat=",")
    return fig

def fig_heatmap():
    sem_labels = [f"S{i+1}" for i in range(13)]
    z = []
    for turno in d["TURNOS"]:
        row = []
        for s in range(13):
            sl = slice(s*7, min(s*7+7, d["N"]))
            row.append(round(np.mean(d["prod_turnos"][turno][sl]) / 25000 * 100, 1))
        z.append(row)
    text = [[f"{v:.0f}%" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=sem_labels, y=d["TURNOS"], text=text, texttemplate="%{text}",
        colorscale=[[0,RED],[0.5,AMBER],[1,GREEN]], zmin=70, zmax=115,
        colorbar=dict(ticksuffix="%", tickfont=dict(size=9), len=0.9),
        textfont=dict(size=9),
        hovertemplate="Turno %{y}<br>%{x}: %{z:.1f}% meta<extra></extra>"))
    fig.update_layout(**BASE, height=180)
    return fig

def fig_scatter_corr():
    c24 = d["custo_frete"][-24:]; o24 = d["ocupacao"][-24:]
    corr, _ = stats.pearsonr(o24, c24)
    m, b = np.polyfit(o24, c24, 1)
    xl = np.linspace(o24.min(), o24.max(), 50)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=o24, y=c24, mode="markers",
        marker=dict(size=7,color=TEAL,opacity=0.8,line=dict(color=TEAL2,width=1)),
        hovertemplate="Ocup: %{x:.1f}%<br>Custo: R$%{y:.2f}<extra></extra>", name="Semanas"))
    fig.add_trace(go.Scatter(x=xl, y=m*xl+b, mode="lines",
        line=dict(color=AMBER,width=1.5,dash="dash"), name=f"r={corr:.2f}"))
    fig.update_layout(**BASE, height=220)
    fig.update_xaxes(ticksuffix="%", title_text="Ocup. Veículo")
    fig.update_yaxes(tickprefix="R$", title_text="Custo/ton")
    return fig

def fig_hist_otif():
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=d["otif"], nbinsx=20, name="OTIF",
        marker_color=TEAL, opacity=0.6,
        hovertemplate="OTIF: %{x:.1f}%<br>Freq: %{y}<extra></extra>"))
    kde_x = np.linspace(d["otif"].min()-1, d["otif"].max()+1, 200)
    kde   = stats.gaussian_kde(d["otif"])
    scale = len(d["otif"]) * (d["otif"].max()-d["otif"].min()) / 20
    fig.add_trace(go.Scatter(x=kde_x, y=kde(kde_x)*scale, mode="lines",
        line=dict(color=AMBER,width=2), name="KDE"))
    fig.add_vline(x=95, line_dash="dash", line_color=GREEN, line_width=1.5,
        annotation_text="Meta", annotation_font_size=9)
    fig.add_vline(x=d["mu_o"], line_dash="dot", line_color=BLUE, line_width=1.5,
        annotation_text=f"μ={d['mu_o']:.1f}%", annotation_font_size=9)
    fig.update_layout(**BASE, height=220)
    fig.update_xaxes(ticksuffix="%")
    return fig

def fig_bubble_regiao():
    regioes  = ["Nordeste","Norte","Sudeste","Centro-Oeste","Sul"]
    ns_r     = [96.2, 93.8, 91.5, 94.0, 88.7]
    prazo_r  = [1.8, 3.2, 4.5, 3.9, 6.1]
    vol_r    = [18400, 6200, 9800, 3100, 1500]
    cores_r  = [TEAL, BLUE, AMBER, GREEN, PURPLE]
    fig = go.Figure(go.Scatter(
        x=ns_r, y=prazo_r, mode="markers+text",
        marker=dict(size=[v/350 for v in vol_r], color=cores_r, opacity=0.7,
                    line=dict(color=BORDER,width=2)),
        text=regioes, textposition="top center", textfont=dict(size=9,color=TEXT),
        hovertemplate="<b>%{text}</b><br>NS: %{x:.1f}%<br>Prazo: %{y:.1f}d<extra></extra>"))
    fig.add_hline(y=2.5, line_dash="dot", line_color=AMBER, line_width=1,
        annotation_text="Prazo alvo 2.5d", annotation_font_size=9)
    fig.add_vline(x=94, line_dash="dot", line_color=GREEN, line_width=1,
        annotation_text="NS mín 94%", annotation_font_size=9)
    fig.update_layout(**BASE, height=220)
    fig.update_xaxes(ticksuffix="%", title_text="Nível de Serviço")
    fig.update_yaxes(title_text="Prazo Médio (dias)")
    return fig

def fig_atrasados():
    ds = [x.strftime("%d/%m") for x in d["datas"][-21:]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ds, y=d["atrasados"][-21:], name="Atrasados",
        mode="lines+markers", line=dict(color=RED,width=2), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=ds, y=d["devolvidos"][-21:], name="Devolvidos",
        mode="lines+markers", line=dict(color=AMBER,width=2,dash="dot"), marker=dict(size=4)))
    fig.update_layout(**BASE, height=200)
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=9))
    return fig

# ─────────────────────────────────────────────────────────────────
#  LAYOUT PRINCIPAL
# ─────────────────────────────────────────────────────────────────
now = datetime.now()

# HEADER
st.markdown(f"""
<div class="grf-header">
    <div>
        <div class="grf-logo">GRF ──</div>
        <div class="grf-subtitle">CENTRO DE INTELIGÊNCIA LOGÍSTICA</div>
    </div>
    <div>
        <div class="grf-timestamp">{now.strftime('%d/%m/%Y  %H:%M')}</div>
        <div class="grf-subtitle" style="text-align:right">PAULISTA/PE</div>
    </div>
</div>
""", unsafe_allow_html=True)

# STATUS BAR
rc = d["ruptura_critica"]
at = d["anomaly_count"]
tc = d["trend_coef"]
st.markdown(f"""
<div class="status-bar">
    <span><span class="status-ok">◉</span> SISTEMA ONLINE</span>
    <span><span class="status-err">⚠</span> {at} ANOMALIAS (90d)</span>
    <span><span class="{'status-err' if rc>0 else 'status-ok'}">●</span> {rc} LINHA(S) CRÍTICA(S)</span>
    <span><span class="status-warn">{'▲' if tc>0 else '▼'}</span> TENDÊNCIA OTIF: {abs(tc):.3f}%/dia</span>
    <span>Cp={d['cp']:.2f} | Cpk={d['cpk']:.2f}</span>
</div>
""", unsafe_allow_html=True)

# ── KPI CARDS ─────────────────────────────────────────────────────
section("INDICADORES DE PERFORMANCE", f"Referência: {d['N']} dias")
mu_otif   = round(float(np.mean(d["otif"])), 1)
otif_7    = round(float(np.mean(d["otif"][-7:])), 1)
delta_7   = round(float(np.mean(d["otif"][-7:])) - float(np.mean(d["otif"][-14:-7])), 1)
lead_pr   = round(float(np.mean(d["lead_times"]["Própria"])), 2)

cards_html = "".join([
    kpi("OTIF (90d)",       f"{mu_otif}",     "%",  delta=delta_7, delta_txt="vs sem.ant.",
        color=GREEN if mu_otif>=95 else AMBER),
    kpi("OTIF SEMANA",      f"{otif_7}",      "%",
        color=GREEN if otif_7>=95 else RED,
        sub=f"Prev. 14d: {d['fc'][-1]:.1f}%"),
    kpi("FILL RATE",        "97.8",           "%",  delta=0.5, delta_txt="m/m", color=GREEN),
    kpi("LEAD TIME Própria",f"{lead_pr}",     "d",
        sub=f"Jadlog: {round(float(np.mean(d['lead_times']['Jadlog'])),1)}d"),
    kpi("ANOMALIAS",        f"{at}",          "ev", color=RED, alert=True, sub="Z-score MAD"),
    kpi("Cp",               f"{d['cp']:.2f}", "",
        color=GREEN if d['cp']>=1.33 else (AMBER if d['cp']>=1.0 else RED),
        sub="Cp≥1.33 = capaz"),
    kpi("Cpk",              f"{d['cpk']:.2f}","",
        color=GREEN if d['cpk']>=1.0 else RED, sub="Cpk<1 = descentrado"),
    kpi("LINHAS CRÍTICAS",  f"{rc}",          "lin",
        color=RED if rc>0 else GREEN, alert=rc>0, sub="Estoque <30% cap."),
])
st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

# ── SPC ───────────────────────────────────────────────────────────
section("CONTROLE ESTATÍSTICO DE PROCESSO (CEP/SPC)",
        "OTIF — Gráfico de Controle com Detecção de Anomalias + Previsão 14d")
st.plotly_chart(fig_spc(), use_container_width=True, config=pconfig())

# CV Móvel
section("ESTABILIDADE DO PROCESSO",
        "Coeficiente de Variação Móvel 7 dias — processo estável: CV < 2%", color=BLUE)
st.plotly_chart(fig_cv(), use_container_width=True, config=pconfig())

# ── PARETO + BOXPLOT ──────────────────────────────────────────────
section("ANÁLISE DE CAUSA RAIZ & TRANSPORTADORAS")
col1, col2 = st.columns([1, 1])
with col1:
    st.markdown("**Pareto — Causas de Atraso**", help="80% dos atrasos vêm de 20% das causas")
    st.plotly_chart(fig_pareto(), use_container_width=True, config=pconfig())
with col2:
    st.markdown("**Lead Time por Transportadora**", help="Distribuição boxplot — mediana + outliers")
    st.plotly_chart(fig_boxplot(), use_container_width=True, config=pconfig())

# ── ESTOQUE ───────────────────────────────────────────────────────
section("GESTÃO DE ESTOQUE",
        "Série temporal + Score de Risco de Ruptura por Linha")
st.plotly_chart(fig_estoque(), use_container_width=True, config=pconfig())

# Tabela de risco
st.markdown("""<div class="panel">
<div style="font-size:0.65rem;color:#64748B;letter-spacing:2px;margin-bottom:10px">
SCORE DE RISCO DE RUPTURA
</div>""", unsafe_allow_html=True)

rows = ""
for linha in d["LINHAS"]:
    zona, tend, days = d["ruptura_scores"][linha]
    cor_zona = RED if zona<30 else (AMBER if zona<50 else GREEN)
    cor_tend = RED if tend<-20 else TEXT
    dias_txt = f"{days}d" if days<999 else "Estável"
    cor_days = RED if days<7 else TEXT
    status   = ("🔴 CRÍTICO" if zona<30 else "🟡 ATENÇÃO" if zona<50 else "🟢 OK")
    rows += f"""<tr>
        <td>{linha}</td>
        <td style="text-align:center;color:{cor_zona}">{zona}%</td>
        <td style="text-align:center;color:{cor_tend}">{'▼' if tend<0 else '▲'} {abs(tend):.1f} un/d</td>
        <td style="text-align:center;color:{cor_days}">{dias_txt}</td>
        <td style="text-align:center">{status}</td>
    </tr>"""

st.markdown(f"""
<table class="risk-table">
    <thead><tr>
        <th>LINHA</th><th style="text-align:center">ZONA %</th>
        <th style="text-align:center">TEND./DIA</th>
        <th style="text-align:center">DIAS ATÉ MÍN.</th>
        <th style="text-align:center">STATUS</th>
    </tr></thead>
    <tbody>{rows}</tbody>
</table></div>
""", unsafe_allow_html=True)

# ── HEATMAP PRODUÇÃO ──────────────────────────────────────────────
section("EFICIÊNCIA PRODUTIVA POR TURNO",
        "% atingimento da meta de 25.000 un/turno — visão semanal")
st.plotly_chart(fig_heatmap(), use_container_width=True, config=pconfig())

# ── CORRELAÇÕES ───────────────────────────────────────────────────
section("ANÁLISE DE CORRELAÇÕES OPERACIONAIS", color=PURPLE)
col3, col4, col5 = st.columns([1, 1, 1])
with col3:
    st.markdown(f"**Custo Frete vs Ocupação** `r={d['corr_r']:.3f}`")
    st.plotly_chart(fig_scatter_corr(), use_container_width=True, config=pconfig())
with col4:
    st.markdown(f"**Distribuição OTIF** `μ={d['mu_o']:.1f}% σ={d['sigma_o']:.2f}`")
    st.plotly_chart(fig_hist_otif(), use_container_width=True, config=pconfig())
with col5:
    st.markdown("**NS vs Prazo por Região** *(tamanho = volume)*")
    st.plotly_chart(fig_bubble_regiao(), use_container_width=True, config=pconfig())

# ── ATRASOS ───────────────────────────────────────────────────────
section("PEDIDOS ATRASADOS vs DEVOLVIDOS", "Últimos 21 dias")
st.plotly_chart(fig_atrasados(), use_container_width=True, config=pconfig())

# RODAPÉ
st.markdown(f"""
<div class="grf-footer">
    GRF | GRUPO RAYMUNDO DA FONTE — PAULISTA/PE | SUPERVISÃO DE LOGÍSTICA<br>
    Metodologias: SPC (3σ) · Z-score MAD · Savitzky-Golay · Regressão Linear · KDE · Pareto · Cpk<br>
    Wdenildo Filho — Analista de Dados | Python 3.12 + Streamlit + Plotly + SciPy
</div>
""", unsafe_allow_html=True)
