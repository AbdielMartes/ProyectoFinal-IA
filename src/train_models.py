from pathlib import Path
import json

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "requirements.csv"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.20

CATEGORIES = [
    "Funcional",
    "Seguridad",
    "Rendimiento",
    "Usabilidad"
]

def load_data():
    """Carga el dataset procesado."""

    df = pd.read_csv(DATA_PATH)

    X = df["requirement"]
    y = df["category"]

    print("\n===== DATASET =====")
    print(f"Total de requisitos: {len(df)}")
    print(y.value_counts())

    return X, y


def split_data(X, y):
    """Divide los datos de manera estratificada."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n===== DIVISIÓN DE DATOS =====")
    print(f"Entrenamiento: {len(X_train)}")
    print(f"Prueba: {len(X_test)}")

    return X_train, X_test, y_train, y_test

def create_experiments():
    """Define los seis experimentos."""

    experiments = [
        {
            "id": "E1",
            "model": "Naive Bayes",
            "parameters": "alpha=0.1",
            "classifier": MultinomialNB(alpha=0.1)
        },
        {
            "id": "E2",
            "model": "Naive Bayes",
            "parameters": "alpha=0.5",
            "classifier": MultinomialNB(alpha=0.5)
        },
        {
            "id": "E3",
            "model": "Naive Bayes",
            "parameters": "alpha=1.0",
            "classifier": MultinomialNB(alpha=1.0)
        },
        {
            "id": "E4",
            "model": "Random Forest",
            "parameters": "n_estimators=50",
            "classifier": RandomForestClassifier(
                n_estimators=50,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        },
        {
            "id": "E5",
            "model": "Random Forest",
            "parameters": "n_estimators=100",
            "classifier": RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        },
        {
            "id": "E6",
            "model": "Random Forest",
            "parameters": "n_estimators=200",
            "classifier": RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        }
    ]

    return experiments


def create_pipeline(classifier):
    """Integra Bag of Words y el clasificador."""

    return Pipeline([
        (
            "vectorizer",
            CountVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 1)
            )
        ),
        ("classifier", classifier)
    ])


# ==========================================
# VALIDACIÓN CRUZADA
# ==========================================

def run_experiments(X_train, y_train):

    experiments = create_experiments()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_macro",
        "recall": "recall_macro",
        "f1": "f1_macro"
    }

    results = []
    pipelines = {}

    print("\n===== EXPERIMENTOS =====")

    for experiment in experiments:

        experiment_id = experiment["id"]

        print(
            f"\n{experiment_id}: "
            f"{experiment['model']} "
            f"({experiment['parameters']})"
        )

        pipeline = create_pipeline(
            experiment["classifier"]
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        result = {
            "experiment": experiment_id,
            "model": experiment["model"],
            "parameters": experiment["parameters"],
            "accuracy": scores["test_accuracy"].mean(),
            "precision_macro": scores["test_precision"].mean(),
            "recall_macro": scores["test_recall"].mean(),
            "f1_macro": scores["test_f1"].mean(),
            "f1_std": scores["test_f1"].std()
        }

        results.append(result)
        pipelines[experiment_id] = pipeline

        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"F1 macro: {result['f1_macro']:.4f}")
        print(f"Desviación estándar: {result['f1_std']:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "experiments.csv",
        index=False
    )

    return results_df, pipelines


# ==========================================
# MATRICES DE CONFUSIÓN
# ==========================================

def save_confusion_matrix(y_test, y_pred, model_name, filename):

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=CATEGORIES
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES
    )

    plt.title(f"Matriz de confusión - {model_name}")
    plt.xlabel("Categoría predicha")
    plt.ylabel("Categoría real")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# EVALUACIÓN FINAL
# ==========================================

def evaluate_best_models(
    results_df,
    pipelines,
    X_train,
    X_test,
    y_train,
    y_test
):

    final_results = []

    model_names = {
        "Naive Bayes": "naive_bayes",
        "Random Forest": "random_forest"
    }

    for model_name, filename in model_names.items():

        model_results = results_df[
            results_df["model"] == model_name
        ]

        # Seleccionar configuración por F1 de validación
        best = model_results.loc[
            model_results["f1_macro"].idxmax()
        ]

        pipeline = pipelines[best["experiment"]]

        # Entrenar con todos los datos de entrenamiento
        pipeline.fit(X_train, y_train)

        # Evaluar con datos independientes
        y_pred = pipeline.predict(X_test)

        metrics = {
            "model": model_name,
            "experiment": best["experiment"],
            "parameters": best["parameters"],
            "validation_f1": float(best["f1_macro"]),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0
            ),
            "recall_macro": recall_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0
            ),
            "f1_macro": f1_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0
            )
        }

        final_results.append(metrics)

        print(f"\n===== {model_name.upper()} =====")
        print(f"Mejor configuración: {best['parameters']}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 macro: {metrics['f1_macro']:.4f}")

        report = classification_report(
            y_test,
            y_pred,
            labels=CATEGORIES,
            zero_division=0
        )

        print(report)

        # Guardar reporte por categoría
        report_dict = classification_report(
            y_test,
            y_pred,
            labels=CATEGORIES,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report_dict).transpose().to_csv(
            RESULTS_DIR / f"report_{filename}.csv"
        )

        # Guardar modelo entrenado
        joblib.dump(
            pipeline,
            MODELS_DIR / f"{filename}.joblib"
        )

        # Guardar matriz de confusión
        save_confusion_matrix(
            y_test,
            y_pred,
            model_name,
            f"confusion_{filename}.png"
        )

    final_df = pd.DataFrame(final_results)

    final_df.to_csv(
        RESULTS_DIR / "final_metrics.csv",
        index=False
    )

    # Elegir modelo recomendado por validación cruzada
    winner = max(
        final_results,
        key=lambda result: result["validation_f1"]
    )

    with open(
        RESULTS_DIR / "best_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            winner,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n===== MODELO RECOMENDADO =====")
    print(winner["model"])
    print(winner["parameters"])

    return final_df


# ==========================================
# GRÁFICAS COMPARATIVAS
# ==========================================

def plot_experiments(results_df):

    plt.figure(figsize=(10, 6))

    plt.bar(
        results_df["experiment"],
        results_df["f1_macro"],
        yerr=results_df["f1_std"],
        capsize=5
    )

    plt.title("F1 macro por configuración experimental")
    plt.xlabel("Experimento")
    plt.ylabel("F1 macro")
    plt.ylim(0, 1.1)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "experiments_comparison.png",
        dpi=300
    )

    plt.close()


def plot_final_metrics(final_df):

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    plot_df = final_df.set_index("model")[metrics]

    ax = plot_df.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    ax.set_title("Comparación final de clasificadores")
    ax.set_ylabel("Puntuación")
    ax.set_xlabel("Modelo")
    ax.set_ylim(0, 1.1)

    plt.legend([
        "Accuracy",
        "Precision macro",
        "Recall macro",
        "F1 macro"
    ])

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "models_comparison.png",
        dpi=300
    )

    plt.close()


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    results_df, pipelines = run_experiments(
        X_train,
        y_train
    )

    final_df = evaluate_best_models(
        results_df,
        pipelines,
        X_train,
        X_test,
        y_train,
        y_test
    )

    plot_experiments(results_df)
    plot_final_metrics(final_df)

    print("\n===== ENTRENAMIENTO FINALIZADO =====")
    print(f"Modelos guardados en: {MODELS_DIR}")
    print(f"Resultados guardados en: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
