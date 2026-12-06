"""Funciones compartidas por todas las páginas de la app."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

BASE = Path(__file__).parent
CARPETA_MODELOS = BASE / "Modelos"
CARPETA_IMAGENES = BASE / "Imagenes"

COLOR_ROJO = "#E5484D"
COLOR_AZUL = "#4EA8DE"


# ----------------------------------------------------------------- modelos
@st.cache_resource
def cargar_modelos(tipo: str):
    """Carga los modelos de 'clasificacion' o 'regresion' y su tabla de métricas.

    Devuelve (diccionario nombre -> modelo, DataFrame de métricas, nombre del mejor modelo).
    """
    metricas = pd.read_csv(CARPETA_MODELOS / f"metricas_{tipo}.csv")
    modelos = {fila.Modelo: load(CARPETA_MODELOS / fila.Archivo) for fila in metricas.itertuples()}
    mejor = metricas.loc[metricas["Seleccionado"], "Modelo"].iloc[0]
    return modelos, metricas, mejor


# ----------------------------------------------------------------- lógica de anemia
def ajuste_altitud(altitud_msnm: float) -> float:
    """g/dL que se restan a la hemoglobina según la altitud (tabla OMS 2011)."""
    cortes = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]
    ajustes = [0.0, 0.2, 0.5, 0.8, 1.3, 1.9, 2.7, 3.5, 4.5]
    return float(np.array(ajustes)[np.searchsorted(cortes, altitud_msnm, side="right")])


def severidad_anemia(hb_ajustada: float):
    """Clasificación de la OMS para niños de 6 a 59 meses. Devuelve (nivel, color, mensaje)."""
    if hb_ajustada >= 11.0:
        return ("Sin anemia", "#30A46C",
                "La hemoglobina estimada está dentro del rango normal (11 g/dL o más). "
                "Mantener la alimentación rica en hierro y los controles CRED al día.")
    if hb_ajustada >= 10.0:
        return ("Anemia leve", "#F5A524",
                "Hemoglobina entre 10.0 y 10.9 g/dL. Se recomienda acudir al establecimiento de salud "
                "para confirmar con un dosaje de hemoglobina e iniciar suplementación con hierro.")
    if hb_ajustada >= 7.0:
        return ("Anemia moderada", "#E5484D",
                "Hemoglobina entre 7.0 y 9.9 g/dL. Requiere atención en el establecimiento de salud, "
                "tratamiento con hierro y seguimiento cercano.")
    return ("Anemia severa", "#A5002A",
            "Hemoglobina menor a 7.0 g/dL. Requiere evaluación médica urgente.")


def factores_de_riesgo(d: dict) -> list[str]:
    """Lista legible de los factores de riesgo presentes en los datos ingresados."""
    f = []
    if d["edad_meses"] <= 11:
        f.append("Tiene entre 6 y 11 meses (edad de mayor riesgo)")
    if d["recibe_suplemento_hierro"] == "No":
        f.append("No recibe suplemento de hierro")
    if d["madre_con_anemia"] == "Sí":
        f.append("La madre tiene anemia")
    if d["consumo_alimentos_hierro_semana"] < 3:
        f.append("Consume pocos alimentos ricos en hierro (menos de 3 veces por semana)")
    if d["diarrea_ultimas_2_semanas"] == "Sí":
        f.append("Tuvo diarrea en las últimas 2 semanas")
    if d["quintil_riqueza"] <= 2:
        f.append("Hogar en los quintiles de menor riqueza")
    if d["agua_potable"] == "No":
        f.append("El hogar no tiene agua potable de red pública")
    if d["controles_cred_completos"] == "No":
        f.append("Controles CRED incompletos")
    if d["peso_al_nacer_kg"] < 2.5:
        f.append("Bajo peso al nacer (menos de 2.5 kg)")
    if d["area_residencia"] == "Rural":
        f.append("Vive en zona rural")
    return f


def aviso_coherencia(d: dict):
    """Muestra un aviso si la altitud no corresponde a la región elegida."""
    rangos = {"Lima Metropolitana": (0, 1000), "Resto Costa": (0, 1500),
              "Sierra": (1500, 5000), "Selva": (0, 2500)}
    minimo, maximo = rangos[d["region_natural"]]
    if not minimo <= d["altitud_msnm"] <= maximo:
        st.warning(f"La altitud ingresada ({d['altitud_msnm']} m s. n. m.) no es habitual para la región "
                   f"**{d['region_natural']}**. Revisa los datos: la predicción podría no ser confiable.")


# ----------------------------------------------------------------- interfaz
def estilos():
    st.markdown(
        """
        <style>
        .tarjeta {padding: 1.3rem 1.5rem; border-radius: 14px; margin: 0.4rem 0 1rem 0;
                  border: 1px solid rgba(255,255,255,0.08);}
        .tarjeta h2 {margin: 0 0 0.4rem 0; font-size: 1.7rem;}
        .tarjeta p {margin: 0; font-size: 1.02rem; line-height: 1.5;}
        .kpi {background: #1D2028; border-radius: 14px; padding: 1rem 1.2rem;
              border: 1px solid rgba(255,255,255,0.06); height: 100%;}
        .kpi .valor {font-size: 2.1rem; font-weight: 700; color: #E5484D; line-height: 1.1;}
        .kpi .texto {font-size: 0.92rem; opacity: 0.85;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def tarjeta(titulo: str, texto: str, color: str):
    st.markdown(
        f"""<div class="tarjeta" style="background:{color}22; border-left: 6px solid {color};">
              <h2 style="color:{color};">{titulo}</h2><p>{texto}</p></div>""",
        unsafe_allow_html=True,
    )


def kpi(valor: str, texto: str):
    st.markdown(f'<div class="kpi"><div class="valor">{valor}</div><div class="texto">{texto}</div></div>',
                unsafe_allow_html=True)


def formulario(prefijo: str):
    """Dibuja el formulario de datos del niño. Devuelve (se_envio, DataFrame de 1 fila, dict)."""
    si_no = ["Sí", "No"]
    with st.form(f"form_{prefijo}"):
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("**👶 Datos del niño o niña**")
                nombre = st.text_input("Nombre (opcional)", key=f"{prefijo}_nombre")
                a, b = st.columns(2)
                edad = a.number_input("Edad (meses)", 6, 35, 12, key=f"{prefijo}_edad",
                                      help="El modelo fue entrenado con niños de 6 a 35 meses.")
                sexo = b.selectbox("Sexo", ["Masculino", "Femenino"], key=f"{prefijo}_sexo")
                a, b = st.columns(2)
                peso = a.number_input("Peso al nacer (kg)", 1.0, 5.0, 3.2, 0.05, key=f"{prefijo}_peso")
                lact = b.selectbox("Lactancia materna exclusiva (6 meses)", si_no, key=f"{prefijo}_lact")
            with st.container(border=True):
                st.markdown("**🏠 Hogar y ubicación**")
                a, b = st.columns(2)
                region = a.selectbox("Región natural", ["Lima Metropolitana", "Resto Costa", "Sierra", "Selva"],
                                     key=f"{prefijo}_region")
                area = b.selectbox("Área de residencia", ["Urbana", "Rural"], key=f"{prefijo}_area")
                a, b = st.columns(2)
                altitud = a.number_input(
                    "Altitud (m s. n. m.)", 0, 5000, 150, 10, key=f"{prefijo}_alt",
                    help="Referencias: Lima 150 · Arequipa 2335 · Huancayo 3259 · Cusco 3399 · "
                         "Puno 3827 · Iquitos 106 · Tarapoto 356")
                quintil = b.select_slider("Quintil de riqueza", [1, 2, 3, 4, 5], 3, key=f"{prefijo}_quintil",
                                          help="1 = hogares más pobres · 5 = hogares más ricos")
                agua = st.radio("¿El hogar tiene agua potable de red pública?", si_no, horizontal=True,
                                key=f"{prefijo}_agua")
        with c2:
            with st.container(border=True):
                st.markdown("**👩 Datos de la madre**")
                a, b = st.columns(2)
                edad_madre = a.number_input("Edad de la madre", 15, 49, 28, key=f"{prefijo}_edadm")
                educ = b.selectbox("Nivel educativo", ["Sin educación", "Primaria", "Secundaria", "Superior"],
                                   index=2, key=f"{prefijo}_educ")
                madre_anemia = st.radio("¿La madre tiene anemia?", si_no, index=1, horizontal=True,
                                        key=f"{prefijo}_madre")
            with st.container(border=True):
                st.markdown("**🍲 Salud y alimentación**")
                suplemento = st.radio("¿Recibe suplemento de hierro (gotas o jarabe)?", si_no, horizontal=True,
                                      key=f"{prefijo}_sup")
                consumo = st.slider("Veces por semana que come sangrecita, hígado, bazo o carnes", 0, 7, 3,
                                    key=f"{prefijo}_consumo")
                diarrea = st.radio("¿Tuvo diarrea en las últimas 2 semanas?", si_no, index=1, horizontal=True,
                                   key=f"{prefijo}_diarrea")
                cred = st.radio("¿Tiene sus controles CRED completos?", si_no, horizontal=True,
                                key=f"{prefijo}_cred")
        enviado = st.form_submit_button("Predecir", type="primary", width="stretch")

    datos = {
        "edad_meses": int(edad), "sexo": sexo, "region_natural": region, "area_residencia": area,
        "altitud_msnm": int(altitud), "quintil_riqueza": int(quintil), "educacion_madre": educ,
        "edad_madre": int(edad_madre), "madre_con_anemia": madre_anemia, "lactancia_materna_exclusiva": lact,
        "recibe_suplemento_hierro": suplemento, "consumo_alimentos_hierro_semana": float(consumo),
        "diarrea_ultimas_2_semanas": diarrea, "peso_al_nacer_kg": float(peso),
        "controles_cred_completos": cred, "agua_potable": agua,
    }
    return enviado, pd.DataFrame([datos]), datos, nombre.strip()
