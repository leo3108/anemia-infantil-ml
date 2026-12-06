# 🩸 Anemia Infantil en el Perú: Machine Learning

Proyecto final de Machine Learning. Predice la **anemia en niños de 6 a 35 meses** a partir de datos del niño, del
hogar, de la madre y de su alimentación, **sin necesidad de un análisis de sangre**.

| Tipo | Pregunta | Modelos comparados | Modelo elegido |
|---|---|---|---|
| Clasificación | ¿El niño tiene anemia? (Sí / No) | Regresión Logística, Árbol de Decisión, Random Forest | **Regresión Logística** (F1 0.698, ROC-AUC 0.822) |
| Regresión | ¿Cuál es su hemoglobina (g/dL)? | Regresión Lineal, Árbol de Decisión, Random Forest | **Random Forest** (MAE 0.50 g/dL, R² 0.738) |

🌐 **App publicada:** `https://anemia-infantil-peru.streamlit.app` *(reemplazar con tu enlace después de desplegar)*

---

## 📁 Estructura del proyecto

```
anemia-infantil-ml/
├── .streamlit/config.toml       # Tema visual de la app (oscuro, color rojo)
├── Data/
│   ├── anemia_infantil_peru.csv # Dataset (4 025 registros)
│   └── generar_dataset.py       # Script que genera el dataset
├── Imagenes/                    # Gráficos generados por los notebooks (para el informe)
├── Modelos/
│   ├── Regresion_Logistica.joblib
│   ├── Arbol_Decision_Clasificador.joblib
│   ├── Random_Forest_Clasificador.joblib
│   ├── Regresion_Lineal.joblib
│   ├── Arbol_Decision_Regresor.joblib
│   ├── Random_Forest_Regresor.joblib
│   ├── metricas_clasificacion.csv
│   └── metricas_regresion.csv
├── 01_Clasificacion.ipynb       # EDA, preprocesamiento, entrenamiento y métricas (clasificación)
├── 02_Regresion.ipynb           # EDA, preprocesamiento, entrenamiento y métricas (regresión)
├── main.py                      # Archivo principal de la app (menú lateral)
├── inicio.py                    # Página de inicio
├── formClasificacion.py         # Formulario: diagnóstico de anemia
├── formRegresion.py             # Formulario: nivel de hemoglobina
├── metricas.py                  # Página de métricas y justificación
├── utils.py                     # Funciones compartidas (formulario, carga de modelos, estilos)
├── requirements.txt             # Dependencias
└── README.md
```

---

## 💻 1. Ejecutar en tu computadora (VS Code, Windows)

> Se necesita **Python 3.12 o 3.13**. Para ver tu versión: `python --version`

Abre la carpeta en VS Code y en la terminal (**Terminal → Nueva terminal**):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

Se abrirá la app en `http://localhost:8501`.

- Para **abrir los notebooks** en VS Code, selecciona el kernel `.venv` (arriba a la derecha). Si te pide instalar
  `ipykernel`, acepta.
- Si ejecutas los notebooks de nuevo, se vuelven a generar los modelos, las métricas y las imágenes (los resultados
  salen iguales porque se usa una semilla fija).
- Si `activate` da error de permisos en PowerShell, ejecuta una vez:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## 🐙 2. Subir el proyecto a GitHub

1. Entra a <https://github.com>, inicia sesión y haz clic en **New repository**.
2. Nombre: `anemia-infantil-ml` → **Public** → **no** marques "Add a README" → **Create repository**.
3. En la terminal de VS Code, dentro de la carpeta del proyecto (cambia `TU-USUARIO` por tu usuario):

```bash
git init
git add .
git commit -m "Proyecto final: anemia infantil con Machine Learning"
git branch -M main
git remote add origin https://github.com/TU-USUARIO/anemia-infantil-ml.git
git push -u origin main
```

> Si es la primera vez que usas git en tu PC, antes configura tu nombre y correo:
> `git config --global user.name "Tu Nombre"` y `git config --global user.email "tu@correo.com"`.
> Al hacer `push` se abrirá una ventana para iniciar sesión en GitHub.

La carpeta `.venv` **no se sube** (está en `.gitignore`).

---

## 🚀 3. Publicar en la web (Streamlit Community Cloud, gratis)

1. Entra a <https://share.streamlit.io> e inicia sesión **con tu cuenta de GitHub**.
2. Clic en **Create app** → **Deploy a public app from GitHub**.
3. Completa:
   - **Repository:** `TU-USUARIO/anemia-infantil-ml`
   - **Branch:** `main`
   - **Main file path:** `main.py`
   - **App URL:** por ejemplo `anemia-infantil-peru`
4. Abre **Advanced settings** y elige **Python 3.13** (o 3.12).
5. Clic en **Deploy** y espera unos minutos. Copia el enlace y pégalo arriba en este README.

Cada vez que hagas `git push`, la app se actualiza sola.

---

## 📊 Sobre los datos

El dataset tiene las **mismas variables que la Encuesta Demográfica y de Salud Familiar (ENDES) del INEI** para niños de
6 a 35 meses. Los registros son **simulados** con `Data/generar_dataset.py` y están calibrados para reproducir los
patrones de la ENDES 2025: alrededor de 43 % de anemia, más anemia en zona rural y en los hogares más pobres, y el
pico de anemia entre los 6 y 8 meses.

La hemoglobina medida incluye el efecto de la **altitud**. Para diagnosticar anemia se resta el ajuste por altitud
(tabla OMS 2011) y se compara con **11 g/dL**. Severidad (OMS): leve 10.0–10.9 · moderada 7.0–9.9 · severa < 7.0 g/dL.

⚠️ Herramienta **académica de tamizaje**: no reemplaza el dosaje de hemoglobina ni la consulta médica.

**Fuentes:** INEI, ENDES 2025 · OMS (2011), *Concentraciones de hemoglobina para diagnosticar la anemia y evaluar su gravedad*.
