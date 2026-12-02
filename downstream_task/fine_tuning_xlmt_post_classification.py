import logging
import os
import shutil
import yaml
import numpy as np
import pandas as pd
import torch
from argparse import ArgumentParser
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)
SEED = 42
VALIDATION_SIZE = 0.2  # Fraction of training posts reserved for validation.


def split_training_validation(train_df, label_column, validation_size=VALIDATION_SIZE):
    """Stratify posts, preserving every observed label in both partitions.

    Class proportions are approximated subject to at least one post per label
    in each partition. Users may appear in both. The test fold is not involved.
    """
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1")
    labels = train_df[label_column]
    counts = labels.value_counts(sort=False)
    if counts.empty or counts.lt(2).any():
        raise ValueError(
            "Every post label needs at least two training posts to appear in "
            f"both partitions. Label counts: {counts.to_dict()}"
        )
    n_validation = int(np.ceil(len(train_df) * validation_size))
    if min(n_validation, len(train_df) - n_validation) < len(counts):
        raise ValueError("Training and validation sizes must each fit all post labels; "
                         "adjust VALIDATION_SIZE or add more training posts")

    # Constrained proportional allocation also protects rare labels that ordinary
    # stratified rounding can otherwise omit from the smaller partition.
    targets = counts.to_numpy() * n_validation / len(train_df)
    upper = counts.to_numpy() - 1
    allocation = np.clip(np.floor(targets).astype(int), 1, upper)
    while allocation.sum() < n_validation:
        deficits = np.where(allocation < upper, targets - allocation, -np.inf)
        allocation[np.argmax(deficits)] += 1
    while allocation.sum() > n_validation:
        excess = np.where(allocation > 1, allocation - targets, -np.inf)
        allocation[np.argmax(excess)] -= 1

    rng = np.random.default_rng(SEED)
    fit_indices, validation_indices = [], []
    for label, amount in zip(counts.index, allocation):
        indices = rng.permutation(np.flatnonzero(labels.to_numpy() == label))
        validation_indices.extend(indices[:amount])
        fit_indices.extend(indices[amount:])
    rng.shuffle(fit_indices)
    rng.shuffle(validation_indices)
    return train_df.iloc[fit_indices].copy(), train_df.iloc[validation_indices].copy()


def load_data(path: str, text_column, label_column, post_id_column, user_id_column) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df = df[[post_id_column, user_id_column, text_column, label_column]].dropna()
    df[label_column] = df[label_column].astype(int)
    df = df.reset_index(drop=True)
    logger.info("Loaded %d posts", len(df))
    return df


def to_dataset(df: pd.DataFrame, tokenizer, text_column, label_column, max_length, include_labels: bool = True) -> Dataset:
    if include_labels:
        cols = df.rename(columns={label_column: "label"})[[text_column, "label"]]
    else:
        cols = df[[text_column]]
    ds = Dataset.from_pandas(cols, preserve_index=False)
    return ds.map(
        lambda batch: tokenizer(batch[text_column], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=[text_column],
    )


def report_token_lengths(df: pd.DataFrame, tokenizer, text_column, max_length) -> None:
    lengths = [len(ids) for ids in tokenizer(df[text_column].tolist(), truncation=False)["input_ids"]]
    lengths = np.array(lengths)
    logger.info(
        "Token lengths (no truncation) - max: %d, mean: %.1f, p95: %.1f, p99: %.1f, over %d: %d/%d",
        lengths.max(),
        lengths.mean(),
        np.percentile(lengths, 95),
        np.percentile(lengths, 99),
        max_length,
        (lengths > max_length).sum(),
        len(lengths),
    )


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    mae = mean_absolute_error(labels, preds)
    rmse = root_mean_squared_error(labels, preds)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1,
        "precision_macro": precision,
        "recall_macro": recall,
        "mae": mae,
        "rmse": rmse,
    }


def _average_fold_metrics(fold_metrics: list) -> dict:
    keys = fold_metrics[0].keys()
    summary = {}
    for key in keys:
        values = np.array([m[key] for m in fold_metrics if key in m])
        summary[key] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def _average_classification_reports(fold_reports: list) -> dict:
    """Averages sklearn classification_report(output_dict=True) dicts across folds.
    Every fold's report must cover the same set of row keys (pass
    labels=np.arange(NUM_LABELS) to classification_report so folds where a class has
    zero support still get a row - otherwise per-class rows would go missing/misaligned
    across folds and this would KeyError).
    """
    summary = {}
    for key, value in fold_reports[0].items():
        if isinstance(value, dict):
            summary[key] = {
                metric: {
                    "mean": float(np.mean([r[key][metric] for r in fold_reports])),
                    "std": float(np.std([r[key][metric] for r in fold_reports])),
                }
                for metric in value
            }
        else:  # "accuracy" is a bare float, not a nested dict
            values = np.array([r[key] for r in fold_reports])
            summary[key] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def _format_classification_report_summary(summary: dict) -> str:
    rows = [k for k in summary if k != "accuracy"]
    lines = [f"{'':>15}{'precision':>16}{'recall':>16}{'f1-score':>16}"]
    for row in rows:
        cells = "".join(
            f"{summary[row][metric]['mean']:>9.2f} ± {summary[row][metric]['std']:<5.2f}"
            for metric in ("precision", "recall", "f1-score")
        )
        lines.append(f"{row:>15}{cells}")
    if "accuracy" in summary:
        acc = summary["accuracy"]
        lines.append(f"\n{'accuracy':>15}{acc['mean']:>9.2f} ± {acc['std']:<5.2f}")
    return "\n".join(lines)


def _save_classification_report_summaries(
    reports: dict, output_path: str, title: str, error_metrics: dict = None
) -> None:
    """Save one summary per sheet, with each metric in a mean ± std cell.

    error_metrics maps sheet names to optional MAE/RMSE summaries. Values are
    presentation strings (two decimals), matching the logged report.
    """
    workbook = Workbook()
    workbook.remove(workbook.active)
    side = Side(style="thin", color="000000")
    thin_border = Border(left=side, right=side, top=side, bottom=side)

    def format_metric(stats):
        return f"{stats['mean']:.2f} ± {stats['std']:.2f}"

    for sheet_name, summary in reports.items():
        sheet = workbook.create_sheet(sheet_name)
        sheet.append([title])
        sheet.merge_cells("A1:E1")
        sheet.append(["Class", "Precision", "Recall", "F1", "accuracy"])
        for label, metrics in summary.items():
            if label == "accuracy":
                continue
            sheet.append([label] + [
                format_metric(metrics[metric])
                for metric in ("precision", "recall", "f1-score")
            ])

        last_report_row = sheet.max_row
        if "accuracy" in summary:
            sheet.cell(3, 5, format_metric(summary["accuracy"]))
            if last_report_row > 3:
                sheet.merge_cells(start_row=3, start_column=5,
                                  end_row=last_report_row, end_column=5)

        for metric, stats in (error_metrics or {}).get(sheet_name, {}).items():
            sheet.append([metric, format_metric(stats)])
            sheet.merge_cells(start_row=sheet.max_row, start_column=2,
                              end_row=sheet.max_row, end_column=5)

        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = thin_border
                if cell.row <= 2 or cell.column == 1:
                    cell.font = Font(bold=True)
            sheet.row_dimensions[row[0].row].height = 22
        for column in "ABCDE":
            sheet.column_dimensions[column].width = 20
        sheet.freeze_panes = "B3"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    workbook.save(output_path)
    logger.info("Saved classification report summaries to %s", output_path)


def build_model(model_name, num_labels, mismatched_sizes=False) -> PreTrainedModel:
    if mismatched_sizes:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, device_map="auto",
                                                               ignore_mismatched_sizes=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, device_map="auto")
    print(model.device)
    return model


def model_exists(path: str) -> bool:
    weight_files = (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    )
    return os.path.isfile(os.path.join(path, "config.json")) and any(
        os.path.isfile(os.path.join(path, filename)) for filename in weight_files
    )


def load_trainer(model_path: str, tokenizer, data_collator, output_dir) -> Trainer:
    logger.info("Loaded fine-tuned model from %s", model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, device_map="auto")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=32,
        report_to="none",
    )

    return Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        processing_class=tokenizer,
    )


def run_kfold_cv(df: pd.DataFrame, tokenizer, data_collator, n_folds, train_on, output_dir, text_column,
                 label_column, max_length, model_name, num_labels, mismatched_sizes=False) -> None:
    """
    :param mismatched_sizes: If True, it means no training has to be done. This parameter is useful only when we use the model
    with 0% real data and 0% synthetic data
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    fold_metrics = []
    fold_reports = []
    fold_binary_reports = []
    maes = []
    rmses = []


    for fold, (train_idx, val_idx) in enumerate(skf.split(df, y=df[label_column]), start=1):
        logger.info(f"CURRENT FOLD: {fold}")
        if train_on in ["r", "rs"]:
            model_dir = os.path.join(output_dir, "models", f"fold_{fold}")
        else:
            model_dir = os.path.join(output_dir, "models", "model")
        os.makedirs(model_dir, exist_ok=True)
        dst_dir = os.path.join(output_dir, "cross_validation", f"fold_{fold}")
        os.makedirs(dst_dir, exist_ok=True)
        train_df_name = os.path.join(dst_dir, "train.tsv")
        test_df_name = os.path.join(dst_dir, "test.tsv")
        logger.info("TRAIN DF NAME {}".format(train_df_name))
        logger.info("TEST DF NAME {}".format(test_df_name))
        if train_on in ["r", "rs"]:
            if os.path.exists(train_df_name) and os.path.exists(test_df_name):
                train_df = pd.read_csv(train_df_name, sep="\t")
                if train_on == "rs":
                    pass
                    #train_df = pd.concat([train_df, synthetic_posts])
                test_df = pd.read_csv(test_df_name, sep="\t")
            else:
                train_df = df.iloc[train_idx]
                test_df = df.iloc[val_idx]
                train_df.to_csv(train_df_name, sep="\t", index=False)
                test_df.to_csv(test_df_name, sep="\t", index=False)
        else:
            # If we train only on synthetic, we use the synthetic df for training and test the model on the same folds used for the real or real+synthetic case
            train_df = df
            test_df = pd.read_csv(test_df_name, sep="\t")

        ####################
        # Check on datasets
        from numbers import Integral
        for name, checked_df in [("train", train_df), ("test", test_df)]:
            print(f"\n=== {name} ===", flush=True)
            print("Columns:", checked_df.columns.tolist(), flush=True)

            labels = checked_df[label_column]

            print("Label dtype:", labels.dtype, flush=True)
            print("Label types:",
                  labels.map(lambda x: type(x).__name__).value_counts().to_dict(),
                  flush=True)
            print("Label values:",
                  labels.map(repr).value_counts(dropna=False).head(30).to_dict(),
                  flush=True)

            bad = labels.map(
                lambda x: (
                        not isinstance(x, Integral)
                        or isinstance(x, bool)
                        or not 0 <= x < num_labels
                )
            )

            print("Invalid label count:", int(bad.sum()), flush=True)

            for position in bad.to_numpy().nonzero()[0][:20]:
                value = labels.iloc[position]
                print(
                    f"position={position}, index={checked_df.index[position]!r}, "
                    f"type={type(value).__name__}, value={value!r}",
                    flush=True,
                )
        ####################

        fit_df, validation_df = split_training_validation(train_df, label_column)
        fit_df.to_csv(os.path.join(dst_dir, "fit.tsv"), sep="\t", index=False)
        validation_df.to_csv(os.path.join(dst_dir, "validation.tsv"), sep="\t", index=False)
        logger.info("Fold %d: %d fitting posts, %d validation posts, %d test posts",
                    fold, len(fit_df), len(validation_df), len(test_df))
        train_dataset = to_dataset(fit_df, tokenizer, text_column=text_column, label_column=label_column, max_length=max_length)
        validation_dataset = to_dataset(validation_df, tokenizer, text_column=text_column, label_column=label_column, max_length=max_length)

        print(train_df.columns)
        print(test_df.columns)
        training_args = TrainingArguments(
            output_dir=f"{model_dir}",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            num_train_epochs=5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=50,
            seed=SEED,
            report_to="none",
        )

        logger.info("\n\n")
        logger.info(f"MODEL DIR: {model_dir}")
        prefix = "checkpoint-"
        matches = [name for name in os.listdir(model_dir) if name.startswith(prefix) and
                   name[len(prefix):].isdigit() and
                   os.path.isdir(os.path.join(model_dir, name))]
        logger.info(matches)
        if model_exists(model_dir):
            trainer = load_trainer(
                output_dir=model_dir, tokenizer=tokenizer,
                data_collator=data_collator, model_path=model_dir,
            )
        elif matches:
            ckp_value = max([int(m.split("-")[1]) for m in matches])
            logger.info(f"LOADED THE MODEL FROM CHECKPOINT {ckp_value}")
            model_path = os.path.join(model_dir, f"checkpoint-{ckp_value}")
            trainer = load_trainer(output_dir=model_dir, tokenizer=tokenizer, data_collator=data_collator, model_path=model_path)
            print(f"Trainer classes: {trainer.model.config.num_labels}")
        else:
            logger.info("TRAINING MODEL FROM SCRATCH")
            model = build_model(model_name, num_labels, mismatched_sizes=mismatched_sizes)
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=validation_dataset,
                data_collator=data_collator,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
            if not mismatched_sizes:
                trainer.train()

            # Persist the model held after training (the best checkpoint when
            # load_best_model_at_end=True), before deleting any checkpoints.
            trainer.save_model(model_dir)
            tokenizer.save_pretrained(model_dir)
            logger.info("Saved completed fold model to %s", model_dir)

            if not mismatched_sizes:
                #DELETE PREVIOUS CHECKPOINTS SINCE THEY ARE USELESS
                matches = [name for name in os.listdir(model_dir) if name.startswith(prefix) and
                           name[len(prefix):].isdigit() and
                           os.path.isdir(os.path.join(model_dir, name))]
                indexes = sorted([int(m.split("-")[1]) for m in matches])
                for index in indexes[:-1]:
                    shutil.rmtree(os.path.join(model_dir, f"checkpoint-{index}"))

        for partition, posts in (("train", train_df), ("test", test_df)):
            save_post_embeddings(trainer, tokenizer, posts, os.path.join(dst_dir, f"{partition}_embeddings.npz"),
                text_column, max_length,
            )

        test_dataset = to_dataset(test_df, tokenizer, text_column=text_column,
                                  label_column=label_column, max_length=max_length)
        predictions = trainer.predict(test_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)
        labels = predictions.label_ids

        logger.info("Fold %d report: %s", fold, predictions.metrics)
        fold_metrics.append(predictions.metrics)

        report = classification_report(predictions.label_ids, preds, labels=np.arange(num_labels), output_dict=True,
                                       zero_division=0)
        logger.info("Fold %d classification report:\n%s", fold, report)
        fold_reports.append(report)
        maes.append(mean_absolute_error(predictions.label_ids, preds))
        rmses.append(root_mean_squared_error(predictions.label_ids, preds))

        binary_preds = np.array([0 if p < 3 else 1 for p in preds])
        binary_true_values = np.array([0 if p < 3 else 1 for p in labels])
        binary_report = classification_report(binary_true_values, binary_preds, labels=np.array([0, 1]),
                                              output_dict=True, zero_division=0)
        logger.info("Fold %d binary classification report:\n%s", fold, binary_report)
        fold_binary_reports.append(binary_report)

    metric_names = [k for k in fold_metrics[0] if k.startswith("test_") and k != "test_model_preparation_time"]

    # print("Out-of-fold classification report")
    # print(classification_report(oof_labels, oof_preds, digits=4))

    summary = _average_fold_metrics(fold_metrics)
    logger.info("Cross-validation summary over %d folds: %s", n_folds, summary)

    reports_to_export = {}
    if fold_reports:
        report_summary = _average_classification_reports(fold_reports)
        reports_to_export["Multiclass"] = report_summary
        logger.info(
            "Cross-validation mean classification report over %d folds:\n%s",
            n_folds,
            _format_classification_report_summary(report_summary),
        )

    if fold_binary_reports:
        binary_report_summary = _average_classification_reports(fold_binary_reports)
        reports_to_export["Binary"] = binary_report_summary
        logger.info(
            "Cross-validation mean classification report over %d folds:\n%s",
            n_folds,
            _format_classification_report_summary(binary_report_summary),
        )
    logger.info(f"MAE: {np.array(maes).mean()} ± {np.array(maes).std()}")
    logger.info(f"RMSE: {np.array(rmses).mean()} ± {np.array(rmses).std()}")

    if reports_to_export:
        training_data = {"r": "REAL", "s": "SYNTHETIC", "rs": "REAL + SYNTHETIC"}.get(train_on, train_on)
        _save_classification_report_summaries(
            reports_to_export,
            os.path.join(output_dir, f"classification_report_summary_{train_on}.xlsx"),
            title=f"TRAIN {training_data} ({n_folds} folds)",
            error_metrics={"Multiclass": {
                "MAE": {"mean": float(np.mean(maes)), "std": float(np.std(maes))},
                "RMSE": {"mean": float(np.mean(rmses)), "std": float(np.std(rmses))},
            }},
        )

def train(train_df: pd.DataFrame, tokenizer, data_collator, text_column, label_column, output_dir, model_name,
          num_labels, mismatched_sizes=False) -> Trainer:
    """
    :param mismatched_sizes: If True, it means no training has to be done. This parameter is useful only when we use the model
    with 0% real data and 0% synthetic data
    """
    train_dataset = to_dataset(train_df, tokenizer, text_column, label_column, num_labels)

    model = build_model(model_name, num_labels, mismatched_sizes=mismatched_sizes)

    training_args = TrainingArguments(
        output_dir=output_dir,
        save_strategy="epoch",
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    if not mismatched_sizes:
        trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Saved fine-tuned model to %s", output_dir)

    return trainer


def save_post_embeddings(trainer, tokenizer, posts, output_path, text_column,
                         max_length, batch_size=32):
    """Save final-layer mean-pooled vectors and aligned IDs in a NumPy archive.

    Padding is excluded from pooling; special tokens are included. Row i in
    embeddings corresponds to row i in id and account_id. No labels are needed.
    """
    required = ["id", "account_id", text_column]
    missing = set(required) - set(posts.columns)
    if missing:
        raise ValueError(f"Missing embedding input columns: {sorted(missing)}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    posts = posts.dropna(subset=[text_column]).reset_index(drop=True)
    if posts[["id", "account_id"]].isna().any().any():
        raise ValueError("Embedding post IDs and account IDs must not be missing")

    model = trainer.model
    was_training = model.training
    vectors = []
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(posts), batch_size):
                batch = tokenizer(
                    posts[text_column].iloc[start:start + batch_size].tolist(),
                    padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt",
                )
                batch = {key: value.to(model.device) for key, value in batch.items()}
                hidden = model.base_model(**batch, return_dict=True).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(dtype=torch.float32)
                pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vectors.append(pooled.cpu().numpy())
    finally:
        model.train(was_training)

    embeddings = (np.concatenate(vectors, axis=0) if vectors else
                  np.empty((0, model.config.hidden_size), dtype=np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=embeddings,
        id=posts["id"].astype(str).to_numpy(dtype=str),
        account_id=posts["account_id"].astype(str).to_numpy(dtype=str),
    )
    logger.info("Saved %d post embeddings to %s", len(posts), output_path)


def predict_and_annotate(trainer: Trainer, tokenizer, predict_path: str, output_path: str, text_column, label_column, max_length) -> None:
    predict_df = pd.read_csv(predict_path, sep="\t")
    predict_df = predict_df.dropna(subset=[text_column]).reset_index(drop=True)

    save_post_embeddings(trainer, tokenizer, predict_df, os.path.splitext(output_path)[0] + "_embeddings.npz",
        text_column, max_length)

    predict_dataset = to_dataset(predict_df, tokenizer, text_column=text_column, label_column=label_column, max_length=max_length)
    predictions = trainer.predict(predict_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)

    labels = predictions.label_ids

    report = classification_report(predictions.label_ids, preds, labels=np.arange(num_labels), output_dict=True,
                                   zero_division=0)

    mae = mean_absolute_error(predictions.label_ids, preds)
    rmse = root_mean_squared_error(predictions.label_ids, preds)

    binary_preds = np.array([0 if p < 3 else 1 for p in preds])
    binary_true_values = np.array([0 if p < 3 else 1 for p in labels])
    binary_report = classification_report(binary_true_values, binary_preds, labels=np.array([0, 1]),
                                          output_dict=True, zero_division=0)
    logger.info("Binary classification report:\n%s",  binary_report)

    reports_to_export = {}
    report_summary = _average_classification_reports([report])
    reports_to_export["Multiclass"] = report_summary
    logger.info(
        "Cross-validation mean classification report over %d folds:\n%s",
        1,
        _format_classification_report_summary(report_summary),
    )

    binary_report_summary = _average_classification_reports([binary_report])
    reports_to_export["Binary"] = binary_report_summary
    logger.info(
        "Cross-validation mean classification report over %d folds:\n%s",
        n_folds,
        _format_classification_report_summary(binary_report_summary),
    )

    training_data = {"r": "REAL", "s": "SYNTHETIC", "rs": "REAL + SYNTHETIC"}.get(train_on, train_on)
    _save_classification_report_summaries(
        reports_to_export,
        os.path.join(output_dir, f"classification_report_summary_{train_on}.xlsx"),
        title=f"TRAIN {training_data} ({n_folds} folds)",
        error_metrics={"Multiclass": {
            "MAE": {"mean": mae, "std": 0},
            "RMSE": {"mean": rmse, "std": 0},
        }},
    )
    predict_df["predicted_by_xlmt"] = preds
    predict_df.to_csv(output_path, sep="\t", index=False)
    logger.info("Wrote %d predictions to %s", len(predict_df), output_path)


def main(model_name, data_poth, cross_validate, output_dir, predict_data_path, predict_output_path, text_column,
         label_column, max_length, n_folds, train_on, num_labels, mismatched_sizes) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_df = load_data(data_poth, text_column=text_column, label_column=label_column, post_id_column="id", user_id_column="account_id")

    if cross_validate:
        run_kfold_cv(train_df, tokenizer, data_collator, n_folds=n_folds, train_on=train_on, output_dir=output_dir,
                     text_column=text_column, label_column=label_column, max_length=max_length, model_name=model_name,
                     num_labels=num_labels, mismatched_sizes=mismatched_sizes)
    else:
        if model_exists(output_dir):
            print("LOADED THE MODEL")
            trainer = load_trainer(output_dir=output_dir, tokenizer=tokenizer, data_collator=data_collator, model_path=output_dir)
            print(f"Trainer classes: {trainer.model.config.num_labels}")
        else:
            trainer = train(train_df, tokenizer, data_collator, text_column=text_column, label_column=label_column,
                            output_dir=output_dir, model_name=model_name, num_labels=num_labels, mismatched_sizes=mismatched_sizes)

        predict_and_annotate(trainer, tokenizer, predict_data_path, predict_output_path, text_column=text_column,
                             label_column=label_column, max_length=max_length)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config_fname", type=str, required=True)
    args = parser.parse_args()


    PARAMETERS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters", args.config_fname)
    print(PARAMETERS_PATH)
    with open(PARAMETERS_PATH, "r") as f:
        config = yaml.safe_load(f)

    model_name = config["MODEL_NAME"]
    data_path = config["DATA_PATH"]
    text_column = config["TEXT_COLUMN"]
    label_column = config["LABEL_COLUMN"]
    prediction = config["PREDICTION_COLUMN"]
    num_labels = config["NUM_LABELS"]
    max_length = config["MAX_LENGTH"]
    n_folds = config["N_FOLDS"]
    cross_validate = config["CROSS_VALIDATE"]
    train_on = config["TRAIN_ON"]
    output_dir = config["OUTPUT_DIR"].format(train_on)
    # use if CROSS_VALIDATE:= False
    prdatapath = config["PREDICT_DATA_PATH"]
    proutput_path = config["PREDICT_OUTPUT_PATH"]
    perc = output_dir.split("/")[-1].split("_")[0]
    mismatched_sizes = False

    if perc == "00":
        mismatched_sizes = True
    logger.info(f"Mismatched sizes: {mismatched_sizes}")
    main(model_name=model_name, data_poth=data_path, output_dir=output_dir, text_column=text_column,
         label_column=label_column, max_length=max_length, num_labels=num_labels, cross_validate=cross_validate,
         predict_data_path=prdatapath, predict_output_path=proutput_path, n_folds=n_folds, train_on=train_on,
         mismatched_sizes=mismatched_sizes)
