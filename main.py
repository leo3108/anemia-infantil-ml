import streamlit as st

from utils import estilos

st.set_page_config(page_title="Anemia Infantil ML", page_icon="🩸", layout="wide")
estilos()

pg = st.navigation([
    st.Page("inicio.py", title="Inicio", icon="🏠", default=True),
    st.Page("formClasificacion.py", title="Diagnóstico de anemia", icon="🩸"),
    st.Page("formRegresion.py", title="Nivel de hemoglobina", icon="📈"),
    st.Page("metricas.py", title="Métricas y justificación", icon="📊"),
])

with st.sidebar:
    st.caption(
        "Proyecto Final de Machine Learning: predicción de la anemia en niños de 6 a 35 meses "
        "en el Perú a partir de datos del hogar, la madre y la alimentación."
    )
    st.caption("⚠️ Herramienta académica de tamizaje. No reemplaza el dosaje de hemoglobina ni la consulta médica.")

pg.run()
