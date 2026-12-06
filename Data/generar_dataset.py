"""
Generador del dataset "anemia_infantil_peru.csv".

Los datos son SIMULADOS, pero se construyeron con las mismas variables que
recoge la Encuesta Demografica y de Salud Familiar (ENDES - INEI) para ninos
de 6 a 35 meses, y calibrados para reproducir los patrones que reporta la
ENDES 2025:
  - Prevalencia nacional de anemia cercana al 43 % (metodologia OMS).
  - Mayor anemia en zona rural que urbana.
  - Mayor anemia en el quintil de riqueza mas bajo.
  - Prevalencia mas alta en los ninos de 6 a 8 meses.

La hemoglobina "medida" incluye el efecto de la altitud: los ninos que viven
en altura tienen mas hemoglobina en sangre, por eso para diagnosticar anemia
se le resta un ajuste por altitud (tabla OMS 2011) y se compara con 11 g/dL.

Ejecutar:  python Data/generar_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
N = 4000

rng = np.random.default_rng(SEMILLA)


def ajuste_altitud(altitud_msnm):
    """Ajuste de hemoglobina por altitud (g/dL) segun la tabla de la OMS (2011)."""
    cortes = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]
    ajustes = [0.0, 0.2, 0.5, 0.8, 1.3, 1.9, 2.7, 3.5, 4.5]
    return np.array(ajustes)[np.searchsorted(cortes, altitud_msnm, side="right")]


# ---------------------------------------------------------------- variables
edad_meses = rng.integers(6, 36, N)
sexo = rng.choice(["Masculino", "Femenino"], N)

region = rng.choice(
    ["Lima Metropolitana", "Resto Costa", "Sierra", "Selva"],
    N,
    p=[0.30, 0.24, 0.29, 0.17],
)

prob_rural = pd.Series(region).map(
    {"Lima Metropolitana": 0.0, "Resto Costa": 0.18, "Sierra": 0.52, "Selva": 0.45}
).to_numpy()
rural = rng.random(N) < prob_rural
area = np.where(rural, "Rural", "Urbana")

altitud = np.select(
    [region == "Lima Metropolitana", region == "Resto Costa", region == "Sierra"],
    [
        rng.integers(0, 350, N),
        rng.integers(0, 900, N),
        np.clip(rng.normal(3300, 550, N), 2000, 4600).astype(int),
    ],
    default=rng.integers(150, 1600, N),  # Selva
)

# Quintil de riqueza (1 = mas pobre). Lo rural y la sierra/selva son mas pobres.
base_quintil = 3.2 - 1.3 * rural + 0.5 * (region == "Lima Metropolitana")
quintil = np.clip(np.round(base_quintil + rng.normal(0, 1.1, N)), 1, 5).astype(int)

# Educacion de la madre, relacionada con el quintil
puntaje_edu = quintil + rng.normal(0, 1.0, N)
educacion_madre = np.select(
    [puntaje_edu < 1.2, puntaje_edu < 2.6, puntaje_edu < 4.2],
    ["Sin educación", "Primaria", "Secundaria"],
    default="Superior",
)

edad_madre = np.clip(rng.normal(28, 6.5, N), 15, 49).astype(int)
madre_anemia = rng.random(N) < (0.22 + 0.05 * rural)
lactancia = rng.random(N) < 0.68
suplemento = rng.random(N) < (0.30 + 0.04 * quintil / 5 + 0.05 * rural)
consumo_hierro = np.clip(rng.poisson(2.2 + 0.35 * quintil), 0, 7)
diarrea = rng.random(N) < (0.10 + 0.06 * rural)
peso_nacer = np.round(np.clip(rng.normal(3.15, 0.45, N), 1.4, 4.8), 2)
cred = rng.random(N) < (0.55 + 0.05 * quintil)
agua = rng.random(N) < np.where(rural, 0.55, 0.92)

# ------------------------------------------- hemoglobina (equivalente a nivel del mar)
efecto_edad = -0.85 * np.exp(-(edad_meses - 6) / 6) + 0.012 * (edad_meses - 6)
efecto_edu = pd.Series(educacion_madre).map(
    {"Sin educación": -0.15, "Primaria": -0.08, "Secundaria": 0.0, "Superior": 0.08}
).to_numpy()
efecto_region = pd.Series(region).map(
    {"Lima Metropolitana": 0.0, "Resto Costa": -0.05, "Sierra": -0.15, "Selva": -0.25}
).to_numpy()

hb_ajustada = (
    10.97
    + efecto_edad
    + 0.05 * (quintil - 3)
    + efecto_edu
    + efecto_region
    - 0.15 * (altitud > 3500)  # sobreajuste en gran altura (patron de Puno)
    - 0.45 * madre_anemia
    + 0.45 * suplemento * (1 + 0.4 * rural)
    + 0.11 * (consumo_hierro - 3)
    - 0.35 * diarrea
    + 0.35 * (peso_nacer - 3.15)
    + 0.15 * cred
    + 0.10 * agua
    - 0.05 * rural
    + 0.10 * lactancia * (edad_meses <= 12)
    + 0.06 * (sexo == "Femenino")
    + rng.normal(0, 0.55, N)
)

hemoglobina = np.round(hb_ajustada + ajuste_altitud(altitud), 1)
anemia = np.where(hemoglobina - ajuste_altitud(altitud) < 11.0, "Sí", "No")

si_no = lambda x: np.where(x, "Sí", "No")  # noqa: E731

df = pd.DataFrame(
    {
        "edad_meses": edad_meses,
        "sexo": sexo,
        "region_natural": region,
        "area_residencia": area,
        "altitud_msnm": altitud,
        "quintil_riqueza": quintil,
        "educacion_madre": educacion_madre,
        "edad_madre": edad_madre,
        "madre_con_anemia": si_no(madre_anemia),
        "lactancia_materna_exclusiva": si_no(lactancia),
        "recibe_suplemento_hierro": si_no(suplemento),
        "consumo_alimentos_hierro_semana": consumo_hierro,
        "diarrea_ultimas_2_semanas": si_no(diarrea),
        "peso_al_nacer_kg": peso_nacer,
        "controles_cred_completos": si_no(cred),
        "agua_potable": si_no(agua),
        "hemoglobina_g_dl": hemoglobina,
        "anemia": anemia,
    }
)

# --------------------------- "suciedad" realista para la etapa de preprocesamiento
for col, frac in [
    ("peso_al_nacer_kg", 0.04),
    ("educacion_madre", 0.02),
    ("consumo_alimentos_hierro_semana", 0.03),
]:
    idx = rng.choice(N, int(N * frac), replace=False)
    df[col] = df[col].astype(object)
    df.loc[idx, col] = np.nan

df = pd.concat([df, df.sample(25, random_state=SEMILLA)], ignore_index=True)  # duplicados
df = df.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)

salida = Path(__file__).parent / "anemia_infantil_peru.csv"
df.to_csv(salida, index=False, encoding="utf-8")
print(f"Dataset guardado en {salida}  ({len(df)} filas)")
print(df["anemia"].value_counts(normalize=True).round(3))
