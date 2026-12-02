from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
)

LABELS = list(range(6))
RISK_THRESHOLD = 3  # 0, 1, 2 = non-risky; 3, 4, 5 = risky
human_label_name = "virginie_label"
llm_label_name = "llm_label"

def load_labels(path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the human and model labels from a TSV file."""
    df = pd.read_csv(path, sep="\t")
    required = {human_label_name, llm_label_name}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    labels = df[[human_label_name, llm_label_name]]
    if labels.isna().any().any():
        counts = labels.isna().sum().to_dict()
        raise ValueError(f"{path.name}: missing label values: {counts}")

    human = labels[human_label_name].to_numpy()
    model = labels[llm_label_name].to_numpy()

    for name, values in ((human_label_name, human), (llm_label_name, model)):
        if not np.all(np.equal(values, values.astype(int))):
            raise ValueError(f"{path.name}: {name} contains non-integer values")
        invalid = sorted(set(values.astype(int)).difference(LABELS))
        if invalid:
            raise ValueError(f"{path.name}: {name} contains invalid labels: {invalid}")

    return human.astype(int), model.astype(int)


def evaluate(human: np.ndarray, model: np.ndarray) -> dict[str, float | int]:
    """Compute six-class ordinal metrics and binary metrics."""
    differences = np.abs(human - model)
    human_binary = (human >= RISK_THRESHOLD).astype(int)
    model_binary = (model >= RISK_THRESHOLD).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        human_binary,
        model_binary,
        average="binary",
        zero_division=0,
    )

    return {
        "n": len(human),
        "kappa_unweighted": cohen_kappa_score(human, model, labels=LABELS),
        "kappa_linear": cohen_kappa_score(
            human, model, labels=LABELS, weights="linear"
        ),
        "kappa_quadratic": cohen_kappa_score(
            human, model, labels=LABELS, weights="quadratic"
        ),
        "rmse": float(np.sqrt(mean_squared_error(human, model))),
        "mae": mean_absolute_error(human, model),
        "exact_agreement": accuracy_score(human, model),
        "within_one_level": float(np.mean(differences <= 1)),
        "binary_kappa": cohen_kappa_score(
            human_binary, model_binary, labels=[0, 1]
        ),
        "binary_disagreement": float(np.mean(human_binary != model_binary)),
        "binary_balanced_accuracy": balanced_accuracy_score(
            human_binary, model_binary
        ),
        "binary_precision": precision,
        "binary_recall": recall,
        "binary_f1": f1,
    }


def main() -> None:
    data_dir = "agreement_evaluation"
    df_name = "labeled_sampled_synthetic_dataset_new_version.tsv"  # "labeled_real_gab_posts_human_evaluation.tsv"
    path = os.path.join(data_dir, df_name)

    rows = {}
    human, model = load_labels(path)
    rows["synthetic"] = evaluate(human, model)

    results = pd.DataFrame.from_dict(rows, orient="index")
    with pd.option_context("display.max_columns", None, "display.width", 180):
        print(results.round(4))


if __name__ == "__main__":
    main()
