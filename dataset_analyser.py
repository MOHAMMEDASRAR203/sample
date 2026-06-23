import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

def load_dataset(path, target_column=None, drop_columns=None):
    df = pd.read_csv(path)
    if target_column is None:
        target_column = df.columns[-1]
    if drop_columns is None:
        drop_columns = []
    X = df.drop(columns=[target_column] + drop_columns)
    y = df[target_column]
    return X, y

def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor

def benchmark_models(X_train, y_train):
    pipelines = {
        "logistic": Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", LogisticRegression(max_iter=200)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", RandomForestClassifier()),
        ]),
        "gradient_boosting": Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", GradientBoostingClassifier()),
        ]),
        "svc": Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", SVC(probability=True)),
        ]),
    }

    param_grids = {
        "logistic": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        },
        "random_forest": {
            "model__n_estimators": [50, 100],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
        },
        "gradient_boosting": {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.01, 0.1],
            "model__max_depth": [3, 5],
        },
        "svc": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["rbf"],
            "model__gamma": ["scale", "auto"],
        },
    }

    best_models = {}
    for name, pipeline in pipelines.items():
        grid = GridSearchCV(
            pipeline,
            param_grid=param_grids[name],
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        best_models[name] = grid.best_estimator_
    return best_models

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)

    score = {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba) if y_proba is not None else None,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }
    return score

def compare_models(results):
    metrics = []
    for name, res in results.items():
        metrics.append({
            "model": name,
            "accuracy": res["accuracy"],
            "roc_auc": res["roc_auc"] if res["roc_auc"] is not None else np.nan,
        })
    df = pd.DataFrame(metrics)
    df_melted = df.melt(id_vars=["model"], value_vars=["accuracy", "roc_auc"],
                        var_name="metric", value_name="score")
    sns.barplot(data=df_melted, x="model", y="score", hue="metric")
    plt.title("Model comparison")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"{name}\nAccuracy {res['accuracy']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.show()

def main(path, target_column=None, drop_columns=None, test_size=0.2, random_state=42):
    X, y = load_dataset(path, target_column, drop_columns)
    stratify = y if len(y.unique()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    best_models = benchmark_models(X_train, y_train)
    results = {name: evaluate_model(model, X_test, y_test)
               for name, model in best_models.items()}

    compare_models(results)
    plot_confusion_matrices(results)

    for name, res in results.items():
        print(f"=== {name} ===")
        print(res["report"])
        print(f"Accuracy: {res['accuracy']:.4f}")
        if res["roc_auc"] is not None:
            print(f"ROC AUC: {res['roc_auc']:.4f}")
        print()
    return best_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optimize classification models and deliver comparison visualizations for a dataset."
    )
    parser.add_argument("csv_path", help="Path to the dataset CSV file.")
    parser.add_argument("--target", help="Target column name. Defaults to last column.")
    parser.add_argument("--drop", nargs="*", default=[], help="Columns to drop before modeling.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set proportion.")
    args = parser.parse_args()
    main(args.csv_path, args.target, args.drop, args.test_size)
