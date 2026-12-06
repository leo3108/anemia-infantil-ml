import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import aviso_coherencia, ajuste_altitud, cargar_modelos, formulario, severidad_anemia, tarjeta

modelos, metricas, mejor = cargar_modelos("regresion")

st.title("📈 Nivel de hemoglobina")
st.write(
    "Completa los datos y presiona **Predecir**. El modelo estima la **hemoglobina en g/dL**. Luego se le "
    "resta el **ajuste por altitud** (en altura el cuerpo produce más hemoglobina) y con ese valor se "
    f"determina si hay anemia y su severidad. Se usa el **{mejor}**, el modelo con menor error."
)

enviado, X, datos, nombre = formulario("reg")

if enviado:
    hb = float(modelos[mejor].predict(X)[0])
    ajuste = ajuste_altitud(datos["altitud_msnm"])
    hb_aj = hb - ajuste
    nivel, color, mensaje = severidad_anemia(hb_aj)
    quien = nombre or "El niño o niña"

    st.divider()
    aviso_coherencia(datos)
    tarjeta(f"Resultado: {nivel}", f"{quien}: hemoglobina ajustada estimada de <b>{hb_aj:.1f} g/dL</b>. {mensaje}",
            color)
    st.caption(f"Modelo usado: {mejor} (el mejor según las métricas). "
               f"Error promedio del modelo: ±{metricas.loc[metricas['Seleccionado'], 'MAE'].iloc[0]:.2f} g/dL.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Hemoglobina medida estimada", f"{hb:.2f} g/dL")
    m2.metric("Ajuste por altitud", f"−{ajuste:.1f} g/dL", help=f"Por vivir a {datos['altitud_msnm']} m s. n. m.")
    m3.metric("Hemoglobina ajustada", f"{hb_aj:.2f} g/dL", delta=f"{hb_aj - 11:+.2f} vs. 11 g/dL",
              delta_color="normal")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**¿Dónde se ubica la hemoglobina ajustada?**")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=round(hb_aj, 2), number={"suffix": " g/dL"},
            gauge={
                "axis": {"range": [5, 15]},
                "bar": {"color": "#ECEDEE", "thickness": 0.25},
                "steps": [
                    {"range": [5, 7], "color": "#A5002A"},
                    {"range": [7, 10], "color": "#E5484D"},
                    {"range": [10, 11], "color": "#F5A524"},
                    {"range": [11, 15], "color": "#30A46C"},
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "value": 11},
            },
        ))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("🟥 Severa < 7 · 🟥 Moderada 7–9.9 · 🟧 Leve 10–10.9 · 🟩 Normal ≥ 11 g/dL (OMS)")

    with c2:
        st.markdown("**Comparación con los demás modelos**")
        filas = []
        for n, m in modelos.items():
            h = float(m.predict(X)[0])
            filas.append({"Modelo": n + (" ⭐" if n == mejor else ""),
                          "Hb medida": f"{h:.2f}",
                          "Hb ajustada": f"{h - ajuste:.2f}",
                          "Resultado": severidad_anemia(h - ajuste)[0]})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
