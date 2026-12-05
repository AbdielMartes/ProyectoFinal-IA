
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import joblib


# ==========================================
# CONFIGURACIÓN
# ==========================================

st.set_page_config(
    page_title="ReqClass AI",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS = {
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest": "random_forest.joblib"
}

DESCRIPTIONS = {
    "Funcional": "Describe las funciones que debe realizar el sistema.",
    "Seguridad": "Describe mecanismos de protección y control de acceso.",
    "Rendimiento": "Describe restricciones de velocidad y eficiencia.",
    "Usabilidad": "Describe la facilidad de uso y accesibilidad."
}

ICONS = {
    "Funcional": "⚙️",
    "Seguridad": "🛡️",
    "Rendimiento": "⚡",
    "Usabilidad": "👥"
}


# ==========================================
# CARGA DE RECURSOS
# ==========================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_DIR / "requirements.csv")


@st.cache_data
def load_experiments():
    return pd.read_csv(RESULTS_DIR / "experiments.csv")


@st.cache_data
def load_metrics():
    return pd.read_csv(RESULTS_DIR / "final_metrics.csv")


@st.cache_data
def load_best_model():
    with open(
        RESULTS_DIR / "best_model.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


@st.cache_resource
def load_model(model_name):
    return joblib.load(
        MODELS_DIR / MODELS[model_name]
    )


# ==========================================
# MENÚ LATERAL
# ==========================================

st.sidebar.title("🧠 ReqClass AI")

st.sidebar.caption(
    "Clasificación inteligente de requisitos de software"
)

page = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Clasificador",
        "Dataset",
        "Experimentos",
        "Evaluación"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Proyecto académico de Inteligencia Artificial."
)


# ==========================================
# INICIO
# ==========================================

def show_home():

    st.title("🧠 ReqClass AI")

    st.subheader(
        "Clasificación automática de requisitos de software"
    )

    st.write(
        "Sistema basado en aprendizaje automático supervisado "
        "para identificar requisitos funcionales, de seguridad, "
        "rendimiento y usabilidad."
    )

    df = load_dataset()
    experiments = load_experiments()
    metrics = load_metrics()
    best = load_best_model()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Requisitos", len(df))
    col2.metric("Categorías", df["category"].nunique())
    col3.metric("Modelos", len(metrics))
    col4.metric("Experimentos", len(experiments))

    st.divider()

    st.subheader("Modelo seleccionado")

    st.success(
        f"{best['model']} — {best['parameters']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "F1 de validación",
        f"{best['validation_f1']:.2%}"
    )

    col2.metric(
        "Accuracy de prueba",
        f"{best['accuracy']:.2%}"
    )

    col3.metric(
        "F1 de prueba",
        f"{best['f1_macro']:.2%}"
    )

    st.divider()

    st.subheader("Categorías de requisitos")

    columns = st.columns(2)

    for index, (category, description) in enumerate(
        DESCRIPTIONS.items()
    ):

        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(
                    f"### {ICONS[category]} {category}"
                )
                st.write(description)


# ==========================================
# CLASIFICADOR
# ==========================================

def show_classifier():

    st.title("🔍 Clasificador de requisitos")

    st.write(
        "Introduce un requisito de software en inglés "
        "para identificar su categoría."
    )

    model_name = st.selectbox(
        "Selecciona un modelo",
        list(MODELS.keys())
    )

    examples = {
        "Escribir requisito": "",
        "Ejemplo funcional":
            "The system shall allow users to generate reports.",
        "Ejemplo de seguridad":
            "All passwords must be encrypted.",
        "Ejemplo de rendimiento":
            "The system shall respond within two seconds.",
        "Ejemplo de usabilidad":
            "The interface shall be easy to learn and use."
    }

    selected_example = st.selectbox(
        "Ejemplos disponibles",
        list(examples.keys())
    )

    requirement = st.text_area(
        "Requisito de software",
        value=examples[selected_example],
        height=150,
        placeholder="The system shall...",
        key=f"requirement_{selected_example}"
    )

    if st.button(
        "Clasificar requisito",
        type="primary",
        use_container_width=True
    ):

        if not requirement.strip():
            st.warning("Introduce un requisito válido.")
            return

        model = load_model(model_name)

        prediction = model.predict(
            [requirement]
        )[0]

        probabilities = model.predict_proba(
            [requirement]
        )[0]

        classes = model.classes_

        probability_df = pd.DataFrame({
            "Categoría": classes,
            "Probabilidad": probabilities
        })

        probability_df = probability_df.sort_values(
            "Probabilidad",
            ascending=False
        )

        st.divider()

        st.subheader("Resultado de la clasificación")

        st.success(
            f"{ICONS[prediction]} {prediction}"
        )

        st.write(DESCRIPTIONS[prediction])

        col1, col2 = st.columns(2)

        col1.metric(
            "Categoría predicha",
            prediction
        )

        col2.metric(
            "Probabilidad estimada",
            f"{max(probabilities):.2%}"
        )

        st.subheader("Probabilidades por categoría")

        for _, row in probability_df.iterrows():

            probability = float(row["Probabilidad"])

            st.write(
                f"{row['Categoría']}: {probability:.2%}"
            )

            st.progress(probability)

        st.bar_chart(
            probability_df.set_index("Categoría")
        )

        st.caption(
            "Las probabilidades son estimaciones del modelo, "
            "no garantías de que la clasificación sea correcta."
        )


# ==========================================
# DATASET
# ==========================================

def show_dataset():

    st.title("📁 Exploración del dataset")

    df = load_dataset()

    col1, col2, col3 = st.columns(3)

    col1.metric("Registros", len(df))
    col2.metric("Categorías", df["category"].nunique())
    col3.metric("Duplicados", int(df.duplicated().sum()))

    st.subheader("Distribución de categorías")

    distribution = df["category"].value_counts()

    st.bar_chart(distribution)

    st.subheader("Exploración de requisitos")

    categories = st.multiselect(
        "Filtrar por categoría",
        options=sorted(df["category"].unique()),
        default=sorted(df["category"].unique())
    )

    search = st.text_input(
        "Buscar palabras dentro de los requisitos"
    )

    filtered_df = df[
        df["category"].isin(categories)
    ]

    if search.strip():

        filtered_df = filtered_df[
            filtered_df["requirement"].str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Mostrando {len(filtered_df)} registros."
    )

    st.download_button(
        "Descargar dataset filtrado",
        data=filtered_df.to_csv(index=False),
        file_name="requirements_filtered.csv",
        mime="text/csv"
    )


# ==========================================
# EXPERIMENTOS
# ==========================================

def show_experiments():

    st.title("🧪 Resultados experimentales")

    df = load_experiments()

    st.write(
        "Resultados obtenidos mediante validación "
        "cruzada estratificada de cinco particiones."
    )

    st.dataframe(
        df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Comparación de configuraciones")

    st.image(
        str(
            RESULTS_DIR / "experiments_comparison.png"
        )
    )

    best = df.loc[df["f1_macro"].idxmax()]

    st.success(
        f"Mejor experimento: {best['experiment']} — "
        f"{best['model']} ({best['parameters']})"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "F1 macro",
        f"{best['f1_macro']:.2%}"
    )

    col2.metric(
        "Desviación estándar",
        f"{best['f1_std']:.4f}"
    )


# ==========================================
# EVALUACIÓN
# ==========================================

def show_evaluation():

    st.title("📊 Evaluación de modelos")

    metrics = load_metrics()

    st.write(
        "Resultados obtenidos sobre el conjunto "
        "independiente de prueba."
    )

    st.dataframe(
        metrics.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Comparación de métricas")

    st.image(
        str(RESULTS_DIR / "models_comparison.png")
    )

    st.subheader("Matrices de confusión")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Naive Bayes")

        st.image(
            str(
                RESULTS_DIR /
                "confusion_naive_bayes.png"
            )
        )

    with col2:

        st.markdown("### Random Forest")

        st.image(
            str(
                RESULTS_DIR /
                "confusion_random_forest.png"
            )
        )

    st.subheader("Reporte por categoría")

    model_name = st.selectbox(
        "Selecciona un clasificador",
        list(MODELS.keys())
    )

    filename = {
        "Naive Bayes": "report_naive_bayes.csv",
        "Random Forest": "report_random_forest.csv"
    }

    report = pd.read_csv(
        RESULTS_DIR / filename[model_name],
        index_col=0
    )

    st.dataframe(
        report.round(4),
        use_container_width=True
    )


# ==========================================
# NAVEGACIÓN
# ==========================================

pages = {
    "Inicio": show_home,
    "Clasificador": show_classifier,
    "Dataset": show_dataset,
    "Experimentos": show_experiments,
    "Evaluación": show_evaluation
}

pages[page]()
