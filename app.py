"""
BridgeCompliance Advisory — Market Validation Dashboard
=======================================================
Streamlit app with 4 tabs: Descriptive & Diagnostic · Predictive ·
Prescriptive · Business Recommendations.

The dataset ships bundled inside /data — no upload needed.

Every section follows the same 4-block structure:
  1. 🪜  Paso a paso (plain language, "para dummies")
  2. 🧠  Qué modelos aplican y por qué / cuál elegimos
  3. 📊  Un gráfico o tabla con el resultado del modelo
  4. 💡  Insight de negocio en palabras simples, cero técnico
"""

import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import analysis as A

# --------------------------------------------------------------------------- #
# Config & data                                                               #
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="BridgeCompliance — Market Validation",
                   page_icon="🧭", layout="wide")

DATASET_NAME = "BridgeCompliance_Preprocessed_Dataset.xlsx"


def _find_dataset():
    """Locate the bundled Excel wherever it ended up in the repo.

    Tries data/ first, then the repo root, then any .xlsx anywhere in the
    project. This makes deployment forgiving: drop the Excel anywhere in the
    GitHub repo and the app will still find it.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "data", DATASET_NAME),
        os.path.join(here, DATASET_NAME),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    hits = glob.glob(os.path.join(here, "**", "*.xlsx"), recursive=True)
    if hits:
        return sorted(hits)[0]
    return candidates[0]  # non-existent -> handled with a friendly message below


DATA_PATH = _find_dataset()

PRIMARY = "#2563EB"
GREEN = "#059669"
AMBER = "#D97706"
SLATE = "#334155"


@st.cache_data(show_spinner=False)
def get_data():
    return A.load_data(DATA_PATH)


def _dataset_guard():
    """Show a friendly, actionable message if the Excel isn't in the repo."""
    if not os.path.exists(DATA_PATH):
        st.error(
            "### ⚠️ No encuentro el archivo de datos\n\n"
            f"La app funciona, pero falta **`{DATASET_NAME}`** en el "
            "repositorio de GitHub. Al subir los archivos, la carpeta `data/` "
            "no se subió.\n\n"
            "**Solución (1 minuto):**\n"
            "1. Ve a tu repositorio en GitHub.\n"
            "2. **Add file → Upload files**.\n"
            f"3. Arrastra el archivo **`{DATASET_NAME}`** (o la carpeta `data` "
            "completa).\n"
            "4. **Commit changes**. La app se reinicia sola en ~1 min.\n\n"
            "El código busca el Excel en `data/`, en la raíz, o en cualquier "
            "carpeta — así que con subirlo a cualquier lugar del repo basta."
        )
        st.stop()


_dataset_guard()


# cache every heavy computation
@st.cache_data(show_spinner=False)
def c_market_summary(_df):      return A.market_summary(_df)
@st.cache_data(show_spinner=False)
def c_wtp_stage(_df):           return A.wtp_by_stage(_df)
@st.cache_data(show_spinner=False)
def c_spearman(_df):            return A.spearman_vs_wtp(_df)
@st.cache_data(show_spinner=False)
def c_clf_scores(_df):          return A.honest_classification_scores(_df)
@st.cache_data(show_spinner=False)
def c_leak(_df):                return A.leakage_demonstration(_df)
@st.cache_data(show_spinner=False)
def c_chain(_df):               return A.fit_classifier_chain(_df)
@st.cache_data(show_spinner=False)
def c_importance(_df):          return A.feature_importance_priority(_df)
@st.cache_data(show_spinner=False)
def c_reg(_df):                 return A.wtp_regression(_df)
@st.cache_data(show_spinner=False)
def c_cluster(_df):             return A.run_clustering(_df)
@st.cache_data(show_spinner=False)
def c_assoc(_df, s, l):         return A.association_rules_pain(_df, s, l)
@st.cache_data(show_spinner=False)
def c_leads(_df):               return A.lead_ranking(_df)


df = get_data()


# --------------------------------------------------------------------------- #
# Reusable UI helpers                                                         #
# --------------------------------------------------------------------------- #
def step_box(md: str):
    st.info("🪜 **Paso a paso (en simple)**\n\n" + md)

def model_box(md: str):
    st.markdown("🧠 **¿Qué modelos aplican y cuál elegimos (y por qué)?**")
    st.markdown(md)

def insight_box(md: str):
    st.success("💡 **Qué significa para el negocio**\n\n" + md)

def section(title: str):
    st.markdown(f"## {title}")


# --------------------------------------------------------------------------- #
# Header                                                                      #
# --------------------------------------------------------------------------- #
st.title("🧭 BridgeCompliance Advisory — Market Validation Dashboard")
st.caption("Cross-border legal & compliance advisory · Dubai (DIFC/ADGM) vs "
           "Singapore (MAS) · dataset sintético n = 1,190 (pre-cargado)")

with st.expander("ℹ️ Cómo leer este dashboard (léeme primero)"):
    st.markdown(
        "Este tablero responde 4 preguntas de negocio: **(1) ¿a qué cliente "
        "apunto?**, **(2) ¿cuánto puede pagar?**, **(3) ¿cómo compra?** y "
        "**(4) ¿qué producto le recomiendo?**. Recorre las pestañas en orden: "
        "primero miramos qué dice la data (descriptivo), luego predecimos, "
        "después decidimos acciones (prescriptivo) y cerramos con las "
        "recomendaciones de negocio. En cada bloque verás: *qué hacemos* → "
        "*qué modelo elegimos y por qué* → *un gráfico* → *qué significa*.\n\n"
        "⚠️ **Nota honesta:** la data es **sintética** y las etiquetas objetivo "
        "(intención, pago, prioridad) fueron construidas a partir de las mismas "
        "preguntas de la encuesta. Por eso reportamos siempre el desempeño "
        "**sin trampa (sin *leakage*)**, que es más bajo pero real."
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "1 · Descriptivo & Diagnóstico",
    "2 · Predictivo",
    "3 · Prescriptivo",
    "4 · Recomendaciones de Negocio",
])

# =========================================================================== #
# TAB 1 — DESCRIPTIVE & DIAGNOSTIC                                             #
# =========================================================================== #
with tab1:
    section("📊 ¿Qué dice la data por sí sola?")
    step_box(
        "Antes de predecir nada, miramos la **foto actual**: comparamos los dos "
        "mercados (Dubai vs Singapur) en cuatro señales de demanda — tasa de "
        "intención, cuánto están dispuestos a pagar, urgencia y probabilidad de "
        "contratar. Esto responde *“¿qué está pasando?”* antes de preguntarnos "
        "*“¿por qué?”*."
    )
    model_box(
        "- En esta etapa **no se usa ningún modelo predictivo**: usamos "
        "**estadística descriptiva** (promedios y conteos). Es el punto de "
        "partido correcto — validar la señal antes de modelar.\n"
        "- Para el **diagnóstico** (qué se relaciona con el pago) elegimos "
        "**correlación de Spearman** en vez de Pearson, porque nuestros datos "
        "mezclan escalas 1–10, banderas sí/no y tramos de precio. Spearman no "
        "asume relaciones en línea recta ni datos normales; solo mira si *cuando "
        "una sube, la otra tiende a subir*."
    )

    ms = c_market_summary(df).reset_index()
    cols = st.columns(4)
    dubai = ms[ms["Q1_Market"].str.contains("Dubai")].iloc[0]
    sing = ms[ms["Q1_Market"].str.contains("Singapore")].iloc[0]
    cols[0].metric("Intención — Dubai", f"{dubai['Intent_Rate']*100:.1f}%")
    cols[1].metric("Intención — Singapur", f"{sing['Intent_Rate']*100:.1f}%")
    cols[2].metric("WTP prom. — Dubai", f"SGD {dubai['Avg_WTP_SGD']:,.0f}")
    cols[3].metric("WTP prom. — Singapur", f"SGD {sing['Avg_WTP_SGD']:,.0f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Disposición a pagar (WTP) por etapa de la startup**")
        ws = c_wtp_stage(df).reset_index()
        ws.columns = ["Etapa", "WTP_SGD"]
        fig = px.bar(ws, x="Etapa", y="WTP_SGD", text="WTP_SGD",
                     color_discrete_sequence=[PRIMARY])
        fig.update_traces(texttemplate="SGD %{text:,.0f}", textposition="outside")
        fig.update_layout(height=380, yaxis_title="WTP (SGD/mes)", showlegend=False,
                          margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**¿Qué se relaciona con pagar más? (Spearman ρ vs WTP)**")
        sp = c_spearman(df)
        fig = px.bar(sp, x="Spearman_rho", y="Driver", orientation="h",
                     color="Spearman_rho", color_continuous_scale="Blues")
        fig.update_layout(height=380, yaxis={'categoryorder': 'total ascending'},
                          xaxis_title="Correlación de Spearman", margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    top_driver = c_spearman(df).iloc[0]
    insight_box(
        f"Los **dos mercados están casi empatados** en las cuatro señales "
        f"(Dubai {dubai['Intent_Rate']*100:.1f}% vs Singapur "
        f"{sing['Intent_Rate']*100:.1f}% de intención). Traducción: **elegir "
        f"mercado por el promedio general sería un error** — la diferencia real "
        f"está en el *tipo* de cliente, no en la ciudad.\n\n"
        f"Lo que sí manda el bolsillo es la **etapa de la startup**: el gráfico "
        f"muestra que el pago sube limpio y parejo de Pre-seed a Series C+ "
        f"(≈SGD 2,000 → 5,300). Es el factor con mayor correlación "
        f"(ρ = {top_driver['Spearman_rho']}). En cristiano: **una startup más "
        f"madura paga más, sin importar en qué ciudad esté.**"
    )

# =========================================================================== #
# TAB 2 — PREDICTIVE                                                           #
# =========================================================================== #
with tab2:
    section("🔮 Predecir: ¿quién quiere, quién puede pagar, quién es prioridad?")
    step_box(
        "Queremos que el modelo, viendo solo el **perfil de una startup** "
        "(industria, etapa, mercado, dolores regulatorios, urgencia), adivine "
        "tres cosas encadenadas: **¿quiere** el servicio? → **¿puede pagar?** → "
        "**¿es prioridad** para el equipo comercial? Y además, **¿cuánto** "
        "pagaría en dólares.\n\n"
        "Lo importante: **quitamos las preguntas ‘tramposas’**. La etiqueta de "
        "‘alta intención’ se había fabricado a partir de la pregunta de "
        "probabilidad; si la dejamos dentro, el modelo ‘adivina’ al 100% porque "
        "ya tiene la respuesta escondida. Eso no es predecir, es hacer trampa."
    )
    model_box(
        "- **Clasificación** (no regresión) porque la pregunta es sí/no. "
        "Probamos **Árbol de decisión, Random Forest y Gradient Boosting** en "
        "vez de Regresión Logística, porque los árboles capturan *saltos* "
        "(p.ej. la urgencia importa mucho a partir de cierto punto) y manejan "
        "sin problema la mezcla de variables. Elegimos **Gradient Boosting** "
        "como motor y dejamos Logística como referencia interpretable.\n"
        "- **‘Chains’ (Classifier Chain)** — esto es lo que mencionó el "
        "profesor. Como las tres respuestas están **encadenadas** (prioridad = "
        "querer **Y** poder pagar), el modelo predice en cadena: usa la "
        "predicción de ‘quiere’ para ayudar a predecir ‘puede pagar’, y ambas "
        "para ‘prioridad’. Modelarlas por separado tiraría a la basura esa "
        "dependencia.\n"
        "- Para **‘¿cuánto paga?’** usamos **regresión regularizada "
        "(Ridge / Lasso)** porque urgencia y probabilidad van de la mano "
        "(colinealidad) y Ridge estabiliza; Lasso además elige solo las "
        "variables que de verdad importan."
    )

    # --- Leakage contrast ---
    st.markdown("### ⚠️ La prueba de honestidad: con trampa vs sin trampa")
    leak = c_leak(df)
    lc1, lc2, lc3 = st.columns(3)
    lc1.metric("Con trampa (leakage)", f"{leak['leaked_acc']*100:.0f}%",
               help="Incluye la pregunta que se usó para fabricar la etiqueta.")
    lc2.metric("Sin trampa (honesto)", f"{leak['honest_acc']*100:.0f}%")
    lc3.metric("Puro azar (baseline)", f"{leak['baseline']*100:.0f}%")
    st.caption("El 100% no es un buen modelo — es el modelo copiando la "
               "respuesta. El número honesto, más bajo, es el que sirve para "
               "decidir en la vida real.")

    # --- Honest scores table ---
    st.markdown("### Desempeño honesto de la cadena (validación cruzada 5-fold)")
    scores = c_clf_scores(df)
    st.dataframe(scores, use_container_width=True, hide_index=True)

    chain = c_chain(df)
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        st.markdown("**Aciertos de la cadena por eslabón (test set)**")
        pl = pd.DataFrame({"Eslabón": list(chain["per_label_acc"].keys()),
                           "Acierto": list(chain["per_label_acc"].values())})
        fig = px.bar(pl, x="Acierto", y="Eslabón", orientation="h", text="Acierto",
                     color_discrete_sequence=[GREEN])
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside")
        fig.update_layout(height=300, xaxis_tickformat=".0%",
                          xaxis_range=[0, 1], margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        st.markdown("**¿En qué se equivoca? Matriz de confusión (Prioridad)**")
        cm = chain["priority_cm"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicho", y="Real", color="Casos"),
                        x=["No prioridad", "Prioridad"],
                        y=["No prioridad", "Prioridad"])
        fig.update_layout(height=300, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # --- feature importance + regression ---
    fi1, fi2 = st.columns(2)
    with fi1:
        st.markdown("**¿Qué pesa más para ser cliente prioritario?**")
        imp = c_importance(df).head(7)
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Blues")
        fig.update_layout(height=360, yaxis={'categoryorder': 'total ascending'},
                          coloraxis_showscale=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with fi2:
        st.markdown("**¿Cuánto pagará? Real vs Predicho (regresión Ridge)**")
        reg = c_reg(df)
        sc = pd.DataFrame({"Real": reg["actual"], "Predicho": reg["pred"]})
        fig = px.scatter(sc, x="Real", y="Predicho", opacity=0.4,
                         color_discrete_sequence=[PRIMARY])
        lo, hi = sc["Real"].min(), sc["Real"].max()
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 line=dict(dash="dash", color=AMBER),
                                 name="Ajuste perfecto"))
        fig.update_layout(height=360, margin=dict(t=10),
                          xaxis_title="WTP real (SGD)", yaxis_title="WTP predicho (SGD)")
        st.plotly_chart(fig, use_container_width=True)

    reg = c_reg(df)
    r2 = reg["metrics"]["Ridge"]["R2_test"]
    mae = reg["metrics"]["Ridge"]["MAE_SGD"]
    insight_box(
        f"**Sin trampa, el poder de predicción es modesto — y eso es la verdad.** "
        f"Con solo el perfil de la startup acertamos la prioridad alrededor del "
        f"{max(chain['per_label_acc'].values())*100:.0f}%, por encima del azar "
        f"pero lejos del 100% de fantasía. En la práctica sirve para "
        f"**pre-calificar leads antes de la primera llamada**, no para decidir a "
        f"ciegas.\n\n"
        f"Lo que más pesa para ser cliente prioritario es la **etapa de la "
        f"startup** y luego la **urgencia**. Y en dinero, el modelo predice el "
        f"WTP con un error típico de ±SGD {mae:,} (R² ≈ {r2}): estima el rango "
        f"correcto, pero no el número exacto — útil para **poner precio de "
        f"arranque**, no para firmar cifras. La regla comercial: **la madurez "
        f"dice cuánto puede pagar; la urgencia dice si compra ya.**"
    )

# =========================================================================== #
# TAB 3 — PRESCRIPTIVE                                                         #
# =========================================================================== #
with tab3:
    section("🎯 Prescribir: a quién, qué producto y a qué precio")
    step_box(
        "Ya sabemos predecir; ahora **decidimos acciones**. Hacemos cuatro "
        "cosas: (1) agrupamos los clientes en **segmentos** parecidos entre sí; "
        "(2) descubrimos qué servicios se **necesitan juntos** para armar "
        "paquetes; (3) armamos una **lista priorizada** de a quién llamar "
        "primero; y (4) proponemos una **estructura de precios** por segmento."
    )
    model_box(
        "- **Segmentación con K-Prototypes** (no K-Means). K-Means mide "
        "distancias en línea recta, lo cual **no tiene sentido con categorías** "
        "(‘Fintech’ no está ‘más lejos’ de ‘Crypto’ que de ‘Pagos’). "
        "K-Prototypes combina números y categorías correctamente.\n"
        "- **Reglas de asociación (Apriori)** sobre los 5 dolores regulatorios "
        "(datos sí/no, la estructura exacta que este método necesita). Nos dice "
        "**qué dolores aparecen juntos** → qué servicios empaquetar.\n"
        "- **Ranking por valor esperado** = probabilidad de ser prioritario × "
        "cuánto pagaría. Así el equipo comercial ataca **primero lo que más "
        "vale**, no solo lo más probable."
    )

    prof = c_cluster(df)
    st.markdown("### 👥 Segmentos de clientes")
    show = prof.rename(columns={
        "WTP_SGD": "WTP (SGD)", "Priority_Rate": "% Prioritarios", "Pain_Count": "Nº Dolores"})
    st.dataframe(show[["Segment", "Perfil", "Urgency", "Likelihood", "WTP (SGD)",
                       "Nº Dolores", "% Prioritarios", "N"]],
                 use_container_width=True, hide_index=True)

    sc1, sc2 = st.columns([1, 1])
    with sc1:
        st.markdown("**Radar de segmentos (perfil normalizado)**")
        radar_axes = ["Urgency", "Likelihood", "WTP_SGD", "Stage", "Pain_Count"]
        norm = prof.copy()
        for a in radar_axes:
            mn, mx = prof[a].min(), prof[a].max()
            norm[a] = (prof[a] - mn) / (mx - mn + 1e-9)
        fig = go.Figure()
        for _, r in norm.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[r[a] for a in radar_axes] + [r[radar_axes[0]]],
                theta=["Urgencia", "Probabilidad", "WTP", "Etapa", "Dolores", "Urgencia"],
                fill="toself", name=f"S{int(r['Segment'])} · {r['Perfil']}"))
        fig.update_layout(height=380, margin=dict(t=20),
                          polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
        st.plotly_chart(fig, use_container_width=True)
    with sc2:
        st.markdown("**Paquetes de servicio — reglas de asociación (Apriori)**")
        s = st.slider("Soporte mínimo", 0.05, 0.40, 0.15, 0.05, key="sup")
        l = st.slider("Lift mínimo", 1.0, 1.5, 1.0, 0.05, key="lift")
        rules = c_assoc(df, s, l)
        if rules.empty:
            st.warning("No hay reglas con esos umbrales — baja el soporte o el lift.")
        else:
            st.dataframe(rules, use_container_width=True, hide_index=True)
        st.caption("Lift > 1 = esos dolores aparecen juntos **más** de lo que "
                   "esperaría el azar → candidatos a venderse en un mismo paquete.")

    st.markdown("### 📞 Lista priorizada de leads (a quién llamar primero)")
    st.dataframe(c_leads(df), use_container_width=True, hide_index=True)

    st.markdown("### 💵 Estructura de precios sugerida por segmento")
    st.dataframe(A.pricing_tiers(), use_container_width=True, hide_index=True)

    best = prof.iloc[0]
    insight_box(
        f"Hay un **segmento claramente ganador**: el ‘{best['Perfil']}’ "
        f"(Segmento {int(best['Segment'])}) combina la mayor urgencia, la mayor "
        f"disposición a pagar (SGD {best['WTP_SGD']:,.0f}) y una tasa de "
        f"prioridad del {best['Priority_Rate']*100:.0f}%. **Ahí va el esfuerzo "
        f"comercial directo.**\n\n"
        f"Sobre **qué vender**: los datos muestran que quien necesita **AML/CFT "
        f"y Licencias** casi siempre necesita también **Protección de Datos** → "
        f"no los vendas sueltos, **arma un paquete**. Sobre **el precio**: "
        f"cobra por etapa (Starter/Growth/Scale), pero el gatillo para subir de "
        f"tier es la **urgencia**, no el tamaño: una Pre-seed urgente convierte "
        f"mejor que una Series B tibia. La lista de leads ya está ordenada por "
        f"**cuánto vale cada uno**, no solo por probabilidad."
    )

# =========================================================================== #
# TAB 4 — BUSINESS RECOMMENDATIONS                                             #
# =========================================================================== #
with tab4:
    section("📌 Recomendaciones de negocio")
    st.markdown("Sin gráficos ni modelos nuevos: aquí traducimos **todo** lo "
                "anterior en decisiones. Tres partes: **(A)** ¿alcanza la data?, "
                "**(B)** ¿qué dicen los modelos?, **(C)** ¿cómo lo cuidamos en la "
                "vida real?")

    # --- A. Data sufficiency ---
    st.markdown("### A · ¿Es suficiente la data? (y cómo recolectarla en la vida real)")
    step_box(
        "Antes de creerle al modelo hay que preguntarse si la data da para "
        "sostener las conclusiones. La respuesta corta: **el tamaño alcanza "
        "(1,190 filas), pero la calidad no**, porque es **sintética** y las "
        "respuestas se fabricaron a partir de las mismas preguntas."
    )
    suf = pd.DataFrame([
        {"Modelo": "Clasificación (chains)", "¿Alcanza?": "✅ Sí (n)",
         "Advertencia": "Etiquetas fabricadas → medir conversión real luego"},
        {"Modelo": "Segmentación (K-Prototypes)", "¿Alcanza?": "✅ Sí",
         "Advertencia": "Mezcla de tipos bien manejada; validar con silueta"},
        {"Modelo": "Regresión (Ridge/Lasso)", "¿Alcanza?": "✅ Sí",
         "Advertencia": "WTP real en 3 tramos → conviene precio con más detalle"},
        {"Modelo": "Asociación (Apriori)", "¿Alcanza?": "⚠️ Parcial",
         "Advertencia": "Solo 5 dolores binarios → pocas reglas, lift moderado"},
    ])
    st.dataframe(suf, use_container_width=True, hide_index=True)
    st.markdown(
        "**Recomendaciones de recolección para cuando esto sea real:**\n"
        "1. **Mide el resultado de verdad y por separado:** ¿firmó contrato?, "
        "¿cuánto pagó? — no lo deduzcas de la encuesta. Eso rompe la ‘trampa’.\n"
        "2. **Piloto de 20–30 clientes reales** para saber cuántos de los "
        "‘interesados’ realmente firman (ratio intención→contrato).\n"
        "3. **Agrega demográficos y firmográficos reales** (rol del decisor, "
        "tamaño de empresa, presupuesto de compliance).\n"
        "4. **Estudio de precio con opciones reales** (conjoint) en lugar de "
        "tramos abstractos.\n"
        "5. **Fecha en cada registro** para poder validar el modelo contra el "
        "futuro, no contra el pasado."
    )

    # --- B. What models say ---
    st.markdown("### B · ¿Qué nos dicen los modelos? (síntesis accionable)")
    recos = pd.DataFrame([
        {"Decisión": "Mercado de entrada",
         "Qué dice la data": "Dubai y Singapur empatados en promedio → decidir por perfil de cliente, no por ciudad",
         "Acción": "Entrar donde esté el perfil ideal, no ‘apostar’ a una ciudad"},
        {"Decisión": "Cliente ideal",
         "Qué dice la data": "Seed→Series A-B, Fintech/Crypto, urgencia ≥7, 2–4 dolores, WTP Growth+",
         "Acción": "Outreach directo a ese perfil; el resto, nurturing"},
        {"Decisión": "Qué vender",
         "Qué dice la data": "AML/CFT + Licencias + Protección de Datos se necesitan juntos",
         "Acción": "Paquete integrado, no add-ons sueltos"},
        {"Decisión": "Precio",
         "Qué dice la data": "Paga por etapa; el disparador de upsell es la urgencia",
         "Acción": "3 tiers (Starter/Growth/Scale); preguntar urgencia en la venta"},
        {"Decisión": "Posicionamiento",
         "Qué dice la data": "El factor decisivo más citado es ‘expertise por jurisdicción’",
         "Acción": "Ancla de marca: casos DIFC/ADGM/MAS, no ‘compliance genérico’"},
    ])
    st.dataframe(recos, use_container_width=True, hide_index=True)
    insight_box(
        "El hallazgo estrella: **‘querer’ y ‘poder pagar’ casi no se "
        "correlacionan** (ρ ≈ 0.21). Es decir, el cliente más entusiasmado no es "
        "el que más paga. Eso obliga a **dos jugadas distintas**: a los que "
        "quieren-pero-no-pagan, un producto de entrada barato/self-serve; a los "
        "que pueden-pero-no-urgen, nutrirlos hasta que aparezca el disparador. "
        "La ciudad importa menos que el **perfil**."
    )

    # --- C. Real life: hyperparameters + monitoring (managerial) ---
    st.markdown("### C · En la vida real: cómo mantener el modelo ‘afinado’ y confiable")
    step_box(
        "Un modelo no se entrena una vez y listo — se **opera**. En una etapa "
        "temprana un error sale carísimo en marca, confianza y recursos, así que "
        "el modelo **sugiere y prioriza, pero la persona decide**. Aquí está el "
        "plan, sin tecnicismos."
    )
    st.markdown(
        "**‘Afinar’ el modelo (hyperparameters), en simple:** cada modelo tiene "
        "‘perillas’ (qué tan complejo, qué tan estricto). Afinarlas es como "
        "**calibrar una balanza**: se prueban combinaciones y se elige la que "
        "acierta más — pero con una regla de oro: **la calibración se hace en un "
        "grupo de datos aparte del que usamos para medir**, si no, el número "
        "‘bueno’ es mentira. Y no afinamos para ‘acertar en general’, sino para "
        "**no perder al cliente valioso** (un ‘no’ equivocado cuesta un cliente; "
        "un ‘sí’ de más cuesta un email).\n\n"
        "**El contraste que importa:** siempre comparamos el modelo nuevo contra "
        "el que ya teníamos (‘campeón vs retador’). El retador **solo entra si "
        "gana con datos reales**, y primero en un grupo pequeño de clientes; si "
        "falla, se revierte en minutos."
    )
    monit = pd.DataFrame([
        {"Qué vigilar": "¿Cambió el tipo de cliente que llega?",
         "Por qué importa": "Si entran startups muy distintas, el modelo se desactualiza",
         "Qué hacer": "Revisar mensual; si cambia mucho, re-entrenar"},
        {"Qué vigilar": "¿El modelo acierta menos que antes?",
         "Por qué importa": "La ley regulatoria cambia → lo que predecía deja de servir",
         "Qué hacer": "Comparar predicción vs resultado real y re-entrenar"},
        {"Qué vigilar": "¿Sus ‘70% seguro’ pasan de verdad el 70%?",
         "Por qué importa": "Si el modelo exagera confianza, decidimos mal el precio",
         "Qué hacer": "Recalibrar las probabilidades"},
        {"Qué vigilar": "Casos dudosos (zona gris)",
         "Por qué importa": "Ahí es donde más caro sale equivocarse",
         "Qué hacer": "Que los revise una persona, no el modelo solo"},
    ])
    st.dataframe(monit, use_container_width=True, hide_index=True)
    insight_box(
        "En una frase: **la confianza en el modelo se gana con datos reales, no "
        "se asume.** Empezamos con el modelo como copiloto (todo lo revisa un "
        "humano), medimos si de verdad acierta con clientes reales, y solo "
        "entonces le damos más autonomía — y solo en los casos donde demostró "
        "que acierta. En marca y compliance, es mejor un modelo honesto al 65% "
        "que uno ‘perfecto’ que no podemos explicar."
    )

st.divider()
st.caption("BridgeCompliance Advisory · Angie Ximena Lozano Rincón · "
           "Data Analytics Term 2 · SP Jain Global School of Management")
