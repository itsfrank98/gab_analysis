import shutil
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split

def match_distribution(d2, d1, label_col="exact_level_found", n=None, seed=42):
    """Sample from d2 so its label distribution matches d1's."""

    target = d1[label_col].value_counts(normalize=True)   # proportions in D1
    available = d2[label_col].value_counts()               # counts in D2
    # Largest total n that D2 can support while keeping D1 proportions
    n_max = int(np.floor((available.reindex(target.index).fillna(0) / target).min()))
    if n is None:
        n = n_max
    elif n > n_max:
        raise ValueError(f"n={n} too large; max possible is {n_max}")
    # Per-label counts (largest-remainder rounding so they sum to n)
    raw = target * n
    counts = raw.astype(int)
    remainder = n - counts.sum()
    counts[(raw - counts).sort_values(ascending=False).index[:remainder]] += 1
    parts = [
        d2[d2[label_col] == lab].sample(n=int(c), random_state=seed)
        for lab, c in counts.items() if c > 0
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

percentages = [10, 20]   # 1, 2, 4, 8, 16, 32, 64, 75
folds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
label_key = "user_label"     #"label", "exact_level_found"
id_key = "account_id"   # "account_id" for users, "id" for posts
setting = "r"    # ["r", "rs", "s", "rs_recomputed_labels"]
BASE_DIR = "user_classification/noleakage"
CONTROL_EXPERIMENT = False      # If true, it means that we are sampling data from the synthetic dataset so that it matches the distribution of the real
dst_dir_suffix = "" #_covelli     # the dst dir is join(BASE_DIR, f"percented_train_{setting}" + dst_dir_suffix)
sample_synthetic = 0       # Set it to 0 to consider the whole synthetic dataset

if BASE_DIR.__contains__("post"):
    synthetic_posts_df_path = "../synthetic_dataset/covelli_dataset/synthetic_posts.tsv" # "synthetic_posts.tsv"
    synthetic_df = pd.read_csv(synthetic_posts_df_path, sep="\t")
    synthetic_df = synthetic_df.drop(columns=[c for c in synthetic_df.columns if c not in ["account_id", "id", "content", "exact_level_found"]])
elif BASE_DIR.__contains__("user"):
    synthetic_users_df_path = "../synthetic_dataset/covelli_dataset/synthetic_user_profiles.tsv"
    synthetic_df = pd.read_csv(synthetic_users_df_path, sep="\t")
    synthetic_df = synthetic_df.drop(columns=[c for c in synthetic_df.columns if c not in [id_key, label_key, "posts"]])
    synthetic_df = synthetic_df.rename(columns={label_key: "label"})
    if sample_synthetic != 0:
        print("SPLITTING THE SYNTHETIC DATASET")
        synthetic_df, _ = train_test_split(synthetic_df, stratify=synthetic_df["label"],
                                           train_size=sample_synthetic, random_state=42)
    print("LENGTH OF SYNTHETIC DATASET: ", len(synthetic_df))

for percentage in percentages:
    print(f"PERCENTAGE: {percentage}\n")
    percented_train_dir = f"percented_train_r" + dst_dir_suffix
    if CONTROL_EXPERIMENT:
        train = pd.read_csv(
            os.path.join(BASE_DIR, percented_train_dir, f"{percentage}_perc", "cross_validation", "fold_1",
                         "train.tsv"), sep="\t")
        matched = match_distribution(synthetic_df, train, label_col="exact_level_found", n=None, seed=42)
        print("LENGTH OF MATCHED DATASET: ", len(matched))
    for fold in folds:
        if CONTROL_EXPERIMENT:
            os.makedirs(os.path.join(BASE_DIR, "percented_control", f"{percentage}_perc", "cross_validation", f"fold_{fold}"), exist_ok=True)
            fold_train = pd.read_csv(os.path.join(BASE_DIR, "percented_train_rs_covelli", f"{percentage}_perc", "cross_validation", f"fold_{fold}", "train.tsv"), sep="\t")
            df = pd.concat([fold_train, matched], ignore_index=True)
            print("LENGTH OF CONTATENATED: ", len(matched))
            df = df.sample(frac=1).reset_index(drop=True)
            df.to_csv(os.path.join(BASE_DIR, "percented_control", f"{percentage}_perc", "cross_validation", f"fold_{fold}",  "train.tsv"), sep="\t",
                      index=False)
            shutil.copy(os.path.join(BASE_DIR, "percented_train_rs_covelli", f"{percentage}_perc", "cross_validation", f"fold_{fold}", "test.tsv"),
                        os.path.join(BASE_DIR, "percented_control", f"{percentage}_perc", "cross_validation", f"fold_{fold}", "test.tsv"))
        else:
            if setting=="rs" and sample_synthetic != 0:
                percented_train_dir += f"_percented_s_{sample_synthetic * 100:g}"
            dst_dir = os.path.join(BASE_DIR, f"percented_train_{setting}{dst_dir_suffix}", f"{percentage}_perc", "cross_validation", f"fold_{fold}")

            os.makedirs(dst_dir, exist_ok=True)
            if setting == "r":
                train_dir = os.path.join(BASE_DIR, f"cross_validation{dst_dir_suffix}", f"fold_{fold}")
                train_df = pd.read_csv(os.path.join(train_dir, "train.tsv"), sep="\t")
                real_df = train_df[train_df["account_id"].astype(str).str.startswith("r")]
                reduced_real, _ = train_test_split(
                    real_df,
                    train_size=percentage / 100,
                    stratify=real_df[label_key],
                    random_state=42
                )
                percented_train_df = reduced_real
            elif setting == "rs" or setting.__contains__("rs_"):
                train_dir = os.path.join(BASE_DIR, f"percented_train_r{dst_dir_suffix}", f"{percentage}_perc", "cross_validation", f"fold_{fold}")
                train_df = pd.read_csv(os.path.join(train_dir, "train.tsv"), sep="\t")
                percented_train_df = pd.concat([train_df, synthetic_df], ignore_index=True)
            else:
                raise ValueError("Invalid setting: must either be 'r', 'rs' or contain the 'rs_' substring")

            test_df = pd.read_csv(os.path.join(train_dir, "test.tsv"), sep="\t")
            percented_train_ids = percented_train_df.drop(columns=[c for c in percented_train_df.columns if c != id_key])
            test_ids = test_df.drop(columns=[c for c in test_df.columns if c != id_key])

            percented_train_df.to_csv(os.path.join(dst_dir, "train.tsv"), sep="\t", index=False)
            percented_train_ids.to_csv(os.path.join(dst_dir, "train_ids.tsv"), sep="\t", index=False)
            test_df.to_csv(os.path.join(dst_dir, "test.tsv"), sep="\t", index=False)
            test_ids.to_csv(os.path.join(dst_dir, "test_ids.tsv"), sep="\t", index=False)

            print(f"ORIGINAL LENGTH: {len(train_df)}")
            print(f"CURRENT LENGTH: {len(percented_train_df)}")