# User classification with attention over posts

Fine-tune `cardiffnlp/twitter-xlm-roberta-base` end to end, aggregate each user's posts with learned attention, and predict one of six labels (0, 1, 2, 3, 4, 5). Run one already-prepared percentage/condition at a time. The program never combines datasets or creates outer cross-validation folds.

## Install

Use Python 3.10+ and an environment with CUDA-enabled PyTorch compatible with Leonardo's drivers/modules. Activate that environment before submitting the job, then install:

```bash
python -m pip install -r requirements.txt
```

The code targets **Transformers 4.49.0** and uses a custom PyTorch loop so attention over variable numbers of posts, weighted per-user losses, and independent fold scheduling are explicit. PyTorch 2.6+ is required. Avoid accidentally installing a CPU-only PyTorch build for a production run.

## Configure and run

Edit **config.yaml**. Every experiment path comes from YAML. Filesystem paths are resolved relative to the YAML file, regardless of the launch working directory. Absolute paths and `~` are supported; shell environment variables inside YAML paths are not expanded.

For example:

```yaml
paths:
  dataset_root: /your/data/real_data/1_perc
  output_dir: /your/results/real_1_perc
  model_name_or_path: cardiffnlp/twitter-xlm-roberta-base
  tokenizer_name_or_path: null
  cache_dir: /your/cache/huggingface
```

`dataset_root` normally contains `cross_validation/fold_1/train.tsv`, `cross_validation/fold_1/test.tsv`, ..., `fold_10/`. If it already points to the `cross_validation` directory, set `data.folds_subdir: ""`. Fold directories are sorted numerically. Ten folds are required by default; `data.expected_folds` can be changed for a smoke test.

Check the data without loading a model:

```bash
python train.py --config config.yaml --check-data
```

Train and produce the report:

```bash
python train.py --config config.yaml
```

For real plus synthetic, use another YAML file with `dataset_root` pointing to `synthetic_data/1_perc` and a different `output_dir`. That directory's training TSV already contains both real and synthetic users: the code uses it directly. Repeat for other percentages. Keep training, preprocessing and random seed settings identical when comparing conditions.

The output directory must be new or empty. Existing experiments are never overwritten. This implementation does not resume interrupted training: use a new output directory for a rerun. Best checkpoints are intended for evaluation/inference, rather than optimizer-state recovery.

## TSV contract

Required columns: `account_id`, `label`, `posts`; an extra saved dataframe index is ignored. Require one row per user, unique IDs within each TSV, and integer labels serialized as `0` through `5`. Real IDs begin with `r`; synthetic IDs begin with `s`. Training and test IDs must be disjoint within each fold, and test IDs must all be real.

`posts` is parsed with `ast.literal_eval`, never `eval`, and must be a Python list of strings. For example:

```python
['This phrase "build back better" is used by', 'hello world']
```

Use proper TSV quoting (for example, `df.to_csv(path, sep="\t", index=False)`) for embedded tabs, quotes or newlines. `[]` is supported and encoded as one empty post so pooling is defined. Missing fields or malformed/non-string lists fail with an account ID in the error message.

## Validation and model selection

Inside each outer training fold, hold out approximately 15% of **real users only**, separately for each class. Per-class hash ranking of account IDs gives reproducible selections independent of input row order or how many synthetic users were appended. Given the same real rows, fold ordering, seed and fraction, real-only and mixed conditions hold out the same real users. Validation fingerprints and ID manifests are written to allow this to be checked across runs.

At least one real user per represented class remains in fitting data. A class with only one real user stays in fitting data and is absent from validation, with a warning. A class with at least two real users contributes at least one validation user, so tiny folds can have a holdout fraction larger than requested. If no validation user can be selected, the program stops with a clear error. Missing validation classes still contribute zero to six-label macro F1; inspect validation class counts, particularly at 1% real data.

All synthetic rows remain in fitting data. The default checkpoint criterion is **unweighted, real-only validation macro F1 over all six classes**, evaluated once per epoch. Options are `macro_f1` (maximize), `mae` or `loss` (minimize). Validation loss is ordinary unweighted cross-entropy. Stop after `patience` epochs without an improvement larger than `min_delta`, up to `epochs`. The best checkpoint is restored before a single final test evaluation. No final refit on validation users is performed.

Test files are read during preflight only for integrity checks/counts; their performance is not used for model selection. Synthetic provenance must independently respect the outer test holdout. If synthetic texts were derived directly from the newly held-out validation users, ID-based separation alone cannot ensure an independent validation estimate.

## Architecture and memory

Each post is tokenized independently and passed through the trainable Transformer. Mean pooling over non-padding tokens gives a post vector; special tokens are included. Learned attention computes

`score_p = v^T tanh(W h_p + b)`

and a softmax over the user's valid posts. Their weighted sum is passed through dropout and a linear six-class head. Padded posts are masked before softmax. Predictions use `argmax`, so outputs are always discrete labels 0..5. The ordinal ordering is reflected in MAE/RMSE; cross-entropy itself does not model ordinal distances.

Defaults keep **all posts** (`max_posts: 0`), truncate each post to **128 tokens**, use **2 users per microbatch**, and accumulate **8 microbatches** (up to 16 users per optimizer update per fold). `post_chunk_size: 16` limits posts in each encoder call. Gradient checkpointing reduces saved activations; chunking alone does not release all training graphs. Full fine-tuning includes the multilingual embedding matrix and its optimizer state.

Leonardo Booster's official documentation lists four 64 GiB NVIDIA A100 GPUs per node. These are conservative starting settings, not a measured throughput or memory guarantee on your data. `precision: auto` selects BF16 when available, otherwise FP16, with loss scaling for FP16. CPU tests use FP32. Actual GPU name and memory are recorded per fold. For unusually prolific users, decrease batch size, reduce token length or explicitly cap posts. To change `max_length` to 256 or 512, keep it identical across compared conditions.

If a cap is enabled, `post_selection` is `random`, `first` or `last`. Random selection is reproducible and refreshed by training epoch; validation/test sampling is fixed. `last` means the end of the supplied list; chronology is never assumed or inferred. The model-card mention/URL normalization is enabled by default and can be disabled with `normalize_twitter: false`.

## Class weights

Weights are computed **after removing validation users**, from fitting users only:

- `class_weight_source: all` (default): use real and synthetic fitting users.
- `class_weight_source: real`: estimate frequencies from real fitting users only, then apply those weights to both real and synthetic fitting users.
- `class_weight_source: none`: every user has weight one.

For a reference set with N users, K present classes and class counts n_c, initial weights are `N / (K * n_c)`. They are rescaled by one common constant so the mean assigned weight over actual fitting users is one. Loss is `mean(weight[label] * cross_entropy_per_user)` and gradient accumulation is normalized by the actual users in each accumulation window, including the final partial window. This preserves instance weighting even with a microbatch of one user. It differs from renormalizing the weights independently inside each microbatch.

A class absent from all fitting data receives zero weight and is reported with all six labels at evaluation. With `real` weights, a class appearing only in synthetic fitting data has no estimable real frequency; the code stops and asks you to choose `all` or `none` instead of assigning an arbitrary weight. No oversampling is combined with weighting.

## Two concurrent folds on Leonardo

`runtime.devices: ["cuda:0", "cuda:1"]` schedules one independent fold per GPU, starting the next fold when a GPU becomes free. Each fold initializes a fresh pretrained encoder and attention/classifier head. This is independent fold concurrency; the same model is never replicated with DDP. Seeds depend on fold index, never GPU slot or completion order.

GPU indices are logical indices **within the GPUs Slurm exposes**. The program preserves `CUDA_VISIBLE_DEVICES`. Launch one parent task with two allocated GPUs. Do not launch two copies of `train.py`, since each parent would otherwise schedule the entire experiment.

Example submission template, from this code directory with the desired Python environment already activated:

```bash
sbatch --account=YOUR_PROJECT_ACCOUNT \
  --partition=boost_usr_prod \
  --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --gres=gpu:2 --mem=128G --time=24:00:00 \
  --wrap='srun --ntasks=1 python -u train.py --config config.yaml'
```

Adjust the account, partition/QOS and resource request to your project's allocation rules. The template has not been submitted or tested on Leonardo. Scheduler logs follow Slurm's normal handling; all experiment outputs are under the YAML output directory. Per-worker CPU threads default to four; tokenizer parallelism and extra dataloader processes are disabled to avoid CPU oversubscription. `runtime.devices: ["cuda:0"]` runs folds sequentially; `["cpu"]` is intended for small checks.

Make model files available on shared storage before running if compute nodes cannot access Hugging Face: use the configured shared cache, or set `model_name_or_path` and optionally `tokenizer_name_or_path` to a downloaded local snapshot in YAML. A revision commit hash can replace `model.revision: main`. For a fully repeatable installation, retain your resolved dependency versions as well as the model revision.

## Outputs

Each run writes `results.xlsx` with:

| Sheet | Contents |
| --- | --- |
| `metrics_mean_std` | Mean and sample standard deviation across folds of accuracy, macro F1, weighted F1, MAE, RMSE |
| `report_mean` | Per-class, macro and weighted precision/recall/F1/support, averaged equally across folds |
| `report_std` | Corresponding sample standard deviations |
| `per_fold_metrics` | Scalar metrics, selected epoch and test-set size for each fold |
| `dataset_sizes` | Real/synthetic fitting, validation and test counts |
| `fold_N_report` | Individual fold classification report |
| `fold_N_predictions` | User IDs, true/predicted labels and six probabilities |
| `notes` | Aggregation definitions |

Accuracy is on `metrics_mean_std` and `per_fold_metrics`, since it is a scalar rather than a per-class precision/recall row. MAE and RMSE use discrete argmax predictions. Average RMSE means the arithmetic mean of per-fold RMSE, not the square root of pooled squared errors. All six labels are always included with `zero_division=0`. Sample standard deviation uses `ddof=1`; it is zero for a single-fold smoke run. Support in the averaged report is **mean support per fold**, not total support. Fold variation is descriptive, rather than an independence-based confidence interval.

Predictions are also saved as TSV. For test sets exceeding Excel's row limit, their prediction sheets are omitted and the full TSV remains available. Each fold also has a text sklearn report, a confusion matrix (rows=true, columns=predicted), training history, fitting/validation user manifests, class counts/weights/fingerprints, a log and `best.pt`. The tokenizer and encoder configuration beside the checkpoint make restoration possible without downloading pretrained weights again.

The output root retains the resolved YAML, package versions, preflight summaries and an exact copy of the three implementation files. A failed fold stops the scheduler and terminates the remaining workers; partial output remains for diagnosis and no aggregate success report is produced.

## Restore a model in Python

The helper `load_user_model` accepts the fold directory derived from your YAML output path:

```python
from pathlib import Path
from data_utils import load_config
from model import load_user_model

cfg = load_config("config.yaml")
model, tokenizer, training_config = load_user_model(
    Path(cfg["paths"]["output_dir"]) / "fold_1", device="cpu"
)
```

Use `UserDataset` and `UserCollator` with the returned configuration for identical preprocessing; the `evaluate` function in `train.py` shows batched inference. For unlabeled new users, the forward method only needs tokenized post inputs and post counts; labels are used by evaluation, not by the model.

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests include a tiny, randomly initialized local XLM-R encoder and tokenizer. They require no model download, use two concurrent CPU workers, exercise partial batches and early stopping, restore checkpoints and compare probabilities, and verify Excel output with a test set larger than fitting data. See `TESTING.md` for the actual validation performed. GPU execution and the full Cardiff model still need a run on your allocated Leonardo hardware.

## References

- [Cardiff model card and preprocessing example](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base/blob/main/README.md)
- [Transformers 4.49.0 XLM-RoBERTa documentation](https://huggingface.co/docs/transformers/v4.49.0/en/model_doc/xlm-roberta)
- [CINECA Leonardo architecture and partition documentation](https://docs.hpc.cineca.it/hpc/leonardo.html)
