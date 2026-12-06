import pandas as pd
import streamlit as st

from utils import BASE, kpi

st.title("🩸 Anemia Infantil en el Perú")
st.markdown(
    "#### Predicción con Machine Learning del riesgo de anemia y del nivel de hemoglobina en niños de 6 a 35 meses"
)

st.write(
    "La anemia es uno de los principales problemas de salud pública del país. En los primeros años de vida "
    "afecta el desarrollo del cerebro, el aprendizaje y el crecimiento, y parte de ese daño es permanente. "
    "Esta aplicación usa modelos de Machine Learning para **identificar a los niños con mayor riesgo** a partir "
    "de información fácil de recoger en una visita domiciliaria, **sin necesidad de un análisis de sangre**."
)

st.markdown("##### La situación según la ENDES 2025 (INEI)")
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi("43,4 %", "de niños de 6 a 35 meses tiene anemia (metodología OMS)")
with c2:
    kpi("50,4 %", "en el área rural, frente al 40,5 % del área urbana")
with c3:
    kpi("66,0 %", "en bebés de 6 a 8 meses, la edad más afectada")
with c4:
    kpi("75,4 %", "en Puno, el departamento con la cifra más alta")
st.caption("Fuente: INEI, Encuesta Demográfica y de Salud Familiar (ENDES) 2025.")

st.divider()
st.markdown("##### ¿Qué puedes hacer en esta app?")
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    st.markdown("#### 🩸 Diagnóstico de anemia")
    st.write("**Modelo de clasificación.** Predice si el niño o niña **tiene anemia (Sí / No)** y con qué "
             "probabilidad. Compara Regresión Logística, Árbol de Decisión y Random Forest.")
    st.page_link("formClasificacion.py", label="Ir al diagnóstico", icon="➡️")
with c2, st.container(border=True):
    st.markdown("#### 📈 Nivel de hemoglobina")
    st.write("**Modelo de regresión.** Estima la **hemoglobina en g/dL**, la ajusta según la altitud "
             "e indica la severidad: leve, moderada o severa.")
    st.page_link("formRegresion.py", label="Estimar hemoglobina", icon="➡️")
with c3, st.container(border=True):
    st.markdown("#### 📊 Métricas")
    st.write("Resultados de cada modelo (Accuracy, F1, ROC-AUC, MAE, RMSE, R²), gráficos y la "
             "**justificación** del modelo seleccionado.")
    st.page_link("metricas.py", label="Ver métricas", icon="➡️")

st.divider()
with st.expander("📁 Ver el dataset utilizado"):
    df = pd.read_csv(BASE / "Data" / "anemia_infantil_peru.csv")
    st.write(f"**{len(df):,} registros** y **{df.shape[1]} variables**. Variables objetivo: "
             "`anemia` (clasificación) y `hemoglobina_g_dl` (regresión).")
    st.dataframe(df.head(50), width="stretch", hide_index=True)
    st.caption("Datos simulados con las variables de la ENDES y calibrados con sus resultados de 2025 "
               "(ver Data/generar_dataset.py).")
