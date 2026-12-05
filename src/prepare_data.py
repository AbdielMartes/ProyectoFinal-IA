
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA = BASE_DIR / "data" / "raw" / "nfr.txt"
PROCESSED_DATA = BASE_DIR / "data" / "processed" / "requirements.csv"

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 40

LABELS = {
    "F": "Funcional",
    "SE": "Seguridad",
    "PE": "Rendimiento",
    "US": "Usabilidad"
}


def load_dataset(file_path):
    """Lee el archivo original y separa etiquetas y requisitos."""

    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if ":" not in line:
                continue

            label, requirement = line.split(":", 1)

            records.append({
                "label": label.strip(),
                "requirement": requirement.strip()
            })

    return pd.DataFrame(records)


def analyze_dataset(df):
    """Muestra las características iniciales del dataset."""

    print("\n===== DATASET ORIGINAL =====")
    print(f"Total de registros: {len(df)}")

    print("\nDistribución de categorías:")
    print(df["label"].value_counts())

    print("\nValores nulos:")
    print(df.isnull().sum())

    print("\nRequisitos vacíos:")
    print(df["requirement"].eq("").sum())

    print("\nRegistros duplicados:")
    print(df.duplicated().sum())

    print("\nCaracteres de reemplazo:")
    print(df["requirement"].str.contains("\ufffd").sum())


def clean_dataset(df):
    """Limpia los datos y elimina inconsistencias."""

    df = df.copy()

    # Eliminar registros vacíos
    df = df.dropna()
    df = df[df["requirement"].str.strip() != ""]

    # Normalizar espacios
    df["requirement"] = (
        df["requirement"]
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Clave normalizada para detectar duplicados
    df["normalized"] = df["requirement"].str.lower()

    # Eliminar duplicados de una misma categoría
    df = df.drop_duplicates(
        subset=["label", "normalized"]
    )

    # Detectar textos iguales con etiquetas diferentes
    conflicts = (
        df.groupby("normalized")["label"]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1].index

    print(f"\nTextos con etiquetas contradictorias: {len(conflicts)}")

    # Excluir registros ambiguos
    df = df[~df["normalized"].isin(conflicts)]

    # Seleccionar las cuatro categorías
    df = df[df["label"].isin(LABELS.keys())].copy()

    # Asignar nombres descriptivos
    df["category"] = df["label"].map(LABELS)

    df = df.drop(columns=["normalized"])

    return df.reset_index(drop=True)


def balance_dataset(df):
    """Selecciona la misma cantidad de requisitos por categoría."""

    counts = df["category"].value_counts()

    samples = min(
        SAMPLES_PER_CLASS,
        int(counts.min())
    )

    groups = []

    for category in LABELS.values():
        group = df[df["category"] == category]

        selected = group.sample(
            n=samples,
            random_state=RANDOM_STATE
        )

        groups.append(selected)

    balanced_df = pd.concat(
        groups,
        ignore_index=True
    )

    # Mezclar los registros
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    return balanced_df


def save_dataset(df):
    """Exporta el dataset procesado a un archivo CSV."""

    PROCESSED_DATA.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_DATA,
        index=False,
        encoding="utf-8"
    )

    print(f"\nArchivo guardado en:\n{PROCESSED_DATA}")


def main():

    # 1. Cargar datos originales
    df = load_dataset(RAW_DATA)

    # 2. Analizar datos originales
    analyze_dataset(df)

    # 3. Limpiar los datos
    clean_df = clean_dataset(df)

    print("\n===== DATASET LIMPIO =====")
    print(f"Total de registros: {len(clean_df)}")
    print(clean_df["category"].value_counts())

    # 4. Balancear las categorías
    balanced_df = balance_dataset(clean_df)

    print("\n===== DATASET FINAL =====")
    print(f"Total de registros: {len(balanced_df)}")
    print(balanced_df["category"].value_counts())

    print("\nPrimeros cinco registros:")
    print(balanced_df.head())

    # 5. Guardar el resultado
    save_dataset(balanced_df)


if __name__ == "__main__":
    main()
