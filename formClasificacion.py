import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import aviso_coherencia, COLOR_AZUL, COLOR_ROJO, cargar_modelos, factores_de_riesgo, formulario, tarjeta

modelos, metricas, mejor = cargar_modelos("clasificacion")

st.title("🩸 Diagnóstico de anemia")
st.write(
    "Completa los datos del niño o niña y presiona **Predecir**. El modelo estima si **tiene anemia** "
    f"sin usar un análisis de sangre. Se usa el **{mejor}**, el modelo con mejor desempeño según las métricas."
)

enviado, X, datos, nombre = formulario("clf")

if enviado:
    prob = modelos[mejor].predict_proba(X)[0, 1]
    quien = nombre or "El niño o niña"

    st.divider()
    aviso_coherencia(datos)
    if prob >= 0.5:
        nivel = "alto" if prob >= 0.75 else "moderado"
        tarjeta(
            f"Resultado: con anemia (riesgo {nivel})",
            f"{quien} tiene una probabilidad de <b>{prob:.0%}</b> de tener anemia. Se recomienda acudir al "
            "establecimiento de salud para un dosaje de hemoglobina, iniciar o continuar la suplementación con "
            "hierro y aumentar el consumo de alimentos de origen animal ricos en hierro (sangrecita, hígado, bazo).",
            COLOR_ROJO,
        )
    else:
        tarjeta(
            "Resultado: sin anemia",
            f"{quien} tiene una probabilidad de <b>{prob:.0%}</b> de tener anemia (riesgo bajo). Mantener la "
            "alimentación rica en hierro, la suplementación preventiva y los controles CRED al día.",
            "#30A46C",
        )
    st.caption(f"Modelo usado: {mejor} (el mejor según las métricas).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Probabilidad de cada categoría**")
        fig = go.Figure(go.Bar(
            x=[(1 - prob) * 100, prob * 100], y=["Sin anemia", "Con anemia"], orientation="h",
            marker_color=[COLOR_AZUL, COLOR_ROJO],
            text=[f"{(1 - prob):.1%}", f"{prob:.1%}"], textposition="auto",
        ))
        fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(range=[0, 100], title="%"))
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.markdown("**Comparación con los demás modelos**")
        filas = []
        for n, m in modelos.items():
            p = m.predict_proba(X)[0, 1]
            filas.append({"Modelo": n + (" ⭐" if n == mejor else ""),
                          "Predicción": "Con anemia" if p >= 0.5 else "Sin anemia",
                          "Prob. de anemia": f"{p:.1%}"})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

    riesgos = factores_de_riesgo(datos)
    with st.container(border=True):
        st.markdown(f"**⚠️ Factores de riesgo identificados ({len(riesgos)})**")
        if riesgos:
            for r in riesgos:
                st.markdown(f"- {r}")
        else:
            st.write("No se identificaron factores de riesgo importantes. ✅")
