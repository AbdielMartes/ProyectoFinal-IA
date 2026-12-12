# ReqClass AI

### Clasificación automática de requisitos de software mediante Multinomial Naive Bayes y Random Forest

ReqClass AI es un proyecto académico de Inteligencia Artificial orientado a la clasificación automática de requisitos de software mediante técnicas de procesamiento de lenguaje natural y aprendizaje automático supervisado.

El sistema permite analizar requisitos escritos en inglés, identificar su categoría y comparar el desempeño de dos algoritmos de clasificación mediante una interfaz web interactiva.

## Objetivo

Desarrollar y evaluar un sistema capaz de clasificar requisitos de software en cuatro categorías, utilizando técnicas de representación textual y algoritmos de aprendizaje automático supervisado.

| Categoría | Descripción |
|---|---|
| Funcional (F) | Funciones y comportamientos del sistema. |
| Seguridad (SE) | Protección de información y control de acceso. |
| Rendimiento (PE) | Tiempos de respuesta y eficiencia del sistema. |
| Usabilidad (US) | Facilidad de uso e interacción con el usuario. |

## Funcionalidades

- Clasificación automática de requisitos escritos en inglés.
- Selección entre Multinomial Naive Bayes y Random Forest.
- Visualización de las probabilidades estimadas por categoría.
- Exploración, filtrado y descarga del conjunto de datos.
- Consulta de configuraciones y resultados experimentales.
- Visualización de métricas de evaluación y matrices de confusión.
- Interfaz web interactiva desarrollada con Streamlit.

## Tecnologías utilizadas

| Tecnología | Propósito |
|---|---|
| Python | Lenguaje de programación principal. |
| Scikit-learn | Entrenamiento y evaluación de modelos. |
| Pandas | Procesamiento y análisis de datos. |
| NumPy | Operaciones numéricas. |
| Matplotlib | Generación de gráficas. |
| Seaborn | Visualización de resultados. |
| Joblib | Persistencia de modelos entrenados. |
| Streamlit | Desarrollo de la interfaz web. |
| Google Colab | Reproducción de los experimentos. |
| PyCharm | Entorno de desarrollo. |

## Conjunto de datos

El proyecto utiliza un conjunto de datos de requisitos de software basado en el archivo `nfr.txt`.

A partir de los 556 registros originales, se seleccionó un subconjunto balanceado de 160 requisitos correspondientes a las cuatro categorías de interés.

| Categoría | Registros |
|---|---:|
| Funcional | 40 |
| Seguridad | 40 |
| Rendimiento | 40 |
| Usabilidad | 40 |
| **Total** | **160** |

La distribución experimental fue del 80 % para entrenamiento y 20 % para prueba.

- Entrenamiento: 128 requisitos.
- Prueba independiente: 32 requisitos.
- Semilla aleatoria: 42.

## Metodología

El proceso de clasificación se divide en las siguientes etapas:

1. Carga y análisis del conjunto de datos.
2. Limpieza y selección de requisitos.
3. Representación textual mediante Bag of Words y CountVectorizer.
4. Entrenamiento de los modelos supervisados.
5. Validación cruzada estratificada de cinco particiones.
6. Evaluación sobre un conjunto de prueba independiente.
7. Integración de los modelos en la aplicación web.

Se utilizaron pipelines de Scikit-learn para evitar que la vectorización incorporara información del conjunto de validación o prueba durante el entrenamiento.

## Diseño experimental

Se evaluaron seis configuraciones experimentales, modificando los hiperparámetros de ambos algoritmos.

| Experimento | Modelo | Hiperparámetro | F1 macro de validación |
|---|---|---|---:|
| E1 | Multinomial Naive Bayes | alpha = 0.1 | 78.21 % |
| E2 | Multinomial Naive Bayes | alpha = 0.5 | 75.74 % |
| E3 | Multinomial Naive Bayes | alpha = 1.0 | 74.14 % |
| E4 | Random Forest | 50 árboles | 73.19 % |
| E5 | Random Forest | 100 árboles | 73.76 % |
| E6 | Random Forest | 200 árboles | 73.03 % |

La métrica principal para seleccionar la mejor configuración fue F1 macro.

## Resultados

Los modelos seleccionados fueron evaluados utilizando los 32 requisitos del conjunto de prueba independiente.

| Métrica | Naive Bayes | Random Forest |
|---|---:|---:|
| Accuracy | 78.13 % | 78.13 % |
| Precision macro | 81.38 % | 80.64 % |
| Recall macro | 78.13 % | 78.13 % |
| F1 macro | 77.06 % | 78.39 % |
| Predicciones correctas | 25/32 | 25/32 |

Multinomial Naive Bayes fue seleccionado como modelo principal debido a su mejor desempeño durante la validación cruzada, con un F1 macro de 78.21 %.

Aunque Random Forest obtuvo un F1 macro ligeramente superior en el conjunto de prueba, la selección del modelo se realizó con base en los resultados de validación.

## Estructura del proyecto

```text
ReqClass-AI/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/
│   │   └── nfr.txt
│   └── processed/
│       └── requirements.csv
├── models/
│   ├── naive_bayes.joblib
│   └── random_forest.joblib
├── notebooks/
├── results/
│   ├── experiments.csv
│   ├── final_metrics.csv
│   ├── best_model.json
│   ├── confusion_naive_bayes.png
│   ├── confusion_random_forest.png
│   ├── experiments_comparison.png
│   └── models_comparison.png
├── src/
│   ├── prepare_data.py
│   └── train_models.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd ReqClass-AI
```

### 2. Crear un entorno virtual

```bash
python -m venv .venv
```

Activar el entorno en macOS o Linux:

```bash
source .venv/bin/activate
```

En Windows:

```bash
.venv\Scripts\activate
```

### 3. Instalar las dependencias

```bash
pip install -r requirements.txt
```

### 4. Preparar los datos

```bash
python src/prepare_data.py
```

### 5. Entrenar los modelos

```bash
python src/train_models.py
```

### 6. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación estará disponible en:

http://localhost:8501

## Uso de la aplicación

1. Acceder a la sección Clasificador.
2. Introducir un requisito de software en inglés.
3. Seleccionar el modelo de clasificación.
4. Ejecutar la clasificación.
5. Consultar la categoría predicha y sus probabilidades estimadas.

Ejemplos de requisitos:

| Requisito | Categoría esperada |
|---|---|
| The system shall allow users to create an account. | Funcional |
| The system shall encrypt all user passwords. | Seguridad |
| The system shall respond within two seconds. | Rendimiento |
| The interface shall be easy to navigate. | Usabilidad |

## Reproducibilidad

El proyecto cuenta con un notebook de Google Colab que contiene el proceso de preparación de datos, entrenamiento, validación y evaluación de los modelos.

El notebook incorpora el conjunto de datos original, permitiendo ejecutar los experimentos sin cargar manualmente el archivo `nfr.txt`.

https://colab.research.google.com/drive/1bTIfo0itqz2kYtzZi3aCggjx0awNNXbJ?usp=sharing

## Demostración

El siguiente video presenta el funcionamiento de la aplicación, incluyendo la clasificación de requisitos, la exploración del conjunto de datos y la consulta de resultados experimentales.

https://youtu.be/MFTRfa-6FdQ

## Limitaciones y trabajo futuro

- Tamaño reducido del conjunto de datos experimental.
- Clasificación limitada a cuatro categorías.
- Posible ambigüedad semántica entre requisitos.
- Representación textual basada en frecuencia de palabras.
- Balanceo del subconjunto realizado antes de la división experimental.

Como trabajo futuro, se propone ampliar el conjunto de datos, evaluar técnicas como TF-IDF, incorporar modelos con representación semántica y aplicar estrategias de balanceo exclusivamente sobre los datos de entrenamiento.

## Autores

- Héctor Abdiel Pérez Mar
- Uri Abdiel Masin Campechano

**Universidad Veracruzana**  
Facultad de Estadística e Informática  
Experiencia educativa: Inteligencia Artificial  
2026
