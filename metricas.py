import plotly.express as px
import streamlit as st

from utils import CARPETA_IMAGENES, cargar_modelos

_, met_clf, mejor_clf = cargar_modelos("clasificacion")
_, met_reg, mejor_reg = cargar_modelos("regresion")


def tabla(df, columnas):
    t = df[["Modelo", *columnas]].copy()
    t["Modelo"] = t["Modelo"] + df["Seleccionado"].map({True: " ⭐", False: ""})
    st.dataframe(t.style.format({c: "{:.3f}" for c in columnas}), hide_index=True, width="stretch")


def barras(df, columnas, titulo, rango=None):
    largo = df.melt(id_vars="Modelo", value_vars=columnas, var_name="Métrica", value_name="Valor")
    fig = px.bar(largo, x="Métrica", y="Valor", color="Modelo", barmode="group", text_auto=".3f",
                 title=titulo, color_discrete_sequence=["#E5484D", "#4EA8DE", "#F5A524"])
    fig.update_layout(height=380, yaxis_range=rango, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


def imagen(archivo, titulo):
    ruta = CARPETA_IMAGENES / archivo
    if ruta.exists():
        st.image(str(ruta), caption=titulo, width="stretch")


st.title("📊 Métricas y justificación")
st.write("Cada modelo se entrenó con el 80 % de los datos y se evaluó con el 20 % restante (datos que el "
         "modelo nunca vio). También se aplicó validación cruzada de 5 particiones.")

tab1, tab2 = st.tabs(["🩸 Clasificación (¿tiene anemia?)", "📈 Regresión (hemoglobina g/dL)"])

with tab1:
    tabla(met_clf, ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "F1_CV_media"])
    barras(met_clf, ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"], "Comparación de métricas", [0, 1])

    st.success(f"**Modelo seleccionado: {mejor_clf}**")
    st.markdown("""
- Tiene el **mejor F1 (0.698), Accuracy (0.728), Precision (0.661) y ROC-AUC (0.822)** en el conjunto de prueba.
- También tiene el **mejor F1 en validación cruzada (0.721 ± 0.009)**: su rendimiento es **estable**.
- El Árbol de Decisión tiene el Recall más alto (0.786), pero con una Precision baja (0.576): produce muchas **falsas alarmas**.
- El Random Forest queda muy cerca, pero es más pesado y menos interpretable. **Con un rendimiento parecido se prefiere el modelo más simple.**
- Detecta al **74 % de los niños con anemia** (Recall), que es lo más importante en un tamizaje de salud.
""")
    imagen("clf_07_matrices_confusion.png", "Matrices de confusión (conjunto de prueba)")
    c1, c2 = st.columns(2)
    with c1:
        imagen("clf_08_curvas_roc.png", "Curvas ROC")
    with c2:
        imagen("clf_09_importancia_variables.png", "Variables más importantes")

with tab2:
    tabla(met_reg, ["MAE", "RMSE", "R2", "R2_CV_media"])
    c1, c2 = st.columns(2)
    with c1:
        barras(met_reg, ["MAE", "RMSE"], "Errores en g/dL (menor es mejor)")
    with c2:
        barras(met_reg, ["R2", "R2_CV_media"], "R² (mayor es mejor)", [0, 1])

    st.success(f"**Modelo seleccionado: {mejor_reg}**")
    st.markdown("""
- Tiene el **menor MAE (0.499 g/dL) y RMSE (0.624 g/dL)** y el **mayor R² (0.738)** en el conjunto de prueba.
- Captura relaciones **no lineales**: la altitud aumenta la hemoglobina por tramos y el efecto de la edad es curvo.
- El Árbol de Decisión individual se **sobreajusta** (R² 0.659); el Random Forest combina 200 árboles y reduce ese error.
- Sus residuos están centrados en 0, así que **no tiene sesgo**.
- La Regresión Lineal queda muy cerca (R² en validación cruzada 0.742) y es una buena alternativa más liviana.
""")
    imagen("reg_05_real_vs_predicho.png", "Valores reales vs predichos (conjunto de prueba)")
    imagen("reg_07_residuos.png", "Residuos del modelo seleccionado")
    c1, _ = st.columns([3, 2])
    with c1:
        imagen("reg_06_importancia_variables.png", "Variables más importantes")
