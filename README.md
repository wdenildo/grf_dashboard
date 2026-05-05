# GRF | Centro de Inteligência Logística
**Dashboard Sênior de Logística**

Analista: Wdenildo Junior | Python + Streamlit + Plotly + SciPy

## Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Como publicar no Streamlit Cloud (gratuito)

1. Crie uma conta em https://streamlit.io/cloud
2. Crie um repositório no GitHub com este projeto
3. No Streamlit Cloud, clique em "New app"
4. Selecione o repositório, branch `main` e arquivo `app.py`
5. Clique em Deploy — em ~2 minutos o link estará disponível

## Estrutura

```
grf_dashboard/
├── app.py            # Dashboard principal
├── requirements.txt  # Dependências
└── README.md
```

## Indicadores presentes

- OTIF, Fill Rate, Nível de Serviço, Lead Time
- CEP/SPC com UCL/LCL (3σ) + detecção de anomalias (Z-score MAD)
- Previsão 14 dias (regressão linear)
- Índices Cp e Cpk (capacidade de processo)
- Coeficiente de Variação Móvel (estabilidade)
- Diagrama de Pareto das causas de atraso
- Boxplot de lead time por transportadora
- Score de risco de ruptura de estoque por linha
- Heatmap de eficiência produtiva por turno
- Correlação custo frete vs ocupação de veículos
- Distribuição OTIF + KDE
- Bubble chart NS vs prazo por região
