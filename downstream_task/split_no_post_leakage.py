"""Create repeated 80/20 user splits and corresponding post splits.

Train/test users are disjoint within each fold. Users can recur in test sets
across folds: these are repeated holdouts, not 10-fold cross-validation.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


BASE_DIR = Path(__file__).resolve().parent
REAL_POSTS_PATH = BASE_DIR.parent / "dataset/real_posts_capped_64.tsv"
# Set these two destinations before running the script.
USER_OUTPUT_DIR = BASE_DIR / "user_classification/cross_validation_no_post_leakage"
POST_OUTPUT_DIR = BASE_DIR / "post_classification/cross_validation_no_post_leakage"
N_SPLITS = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42

USER_COLUMNS = ["account_id", "user_label"]
POST_COLUMNS = ["id", "account_id", "exact_level_found", "content"]


def create_splits(real_posts, user_output_dir, post_output_dir, n_splits=N_SPLITS, test_size=TEST_SIZE,
                  random_state=RANDOM_STATE):
    """Save user folds and all their real posts as train.tsv/test.tsv.

    Stratification approximately preserves user_label proportions. Each class
    needs at least two users, and both partitions must fit all classes.
    The test user count is rounded up when 20% is not a whole number.
    Existing train.tsv/test.tsv files in the destination folds are overwritten.
    """
    user_output_dir = Path(user_output_dir).resolve()
    post_output_dir = Path(post_output_dir).resolve()
    if user_output_dir == post_output_dir:
        raise ValueError("User and post output directories must be different.")

    required = list(dict.fromkeys(USER_COLUMNS + POST_COLUMNS))
    missing = set(required) - set(real_posts.columns)
    if missing:
        raise ValueError(f"Missing real-post columns: {sorted(missing)}")
    if real_posts[required].isna().any().any():
        raise ValueError("Post IDs, account IDs, and labels must not be missing.")

    users = real_posts[USER_COLUMNS].drop_duplicates().reset_index(drop=True)
    if users["account_id"].duplicated().any():
        raise ValueError("Each account_id must have exactly one user_label.")

    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    for fold, (train_indices, test_indices) in enumerate(splitter.split(users, users["user_label"]), start=1):
        user_fold = user_output_dir / f"fold_{fold}"
        post_fold = post_output_dir / f"fold_{fold}"
        user_fold.mkdir(parents=True, exist_ok=True)
        post_fold.mkdir(parents=True, exist_ok=True)

        for partition, indices in (("train", train_indices), ("test", test_indices)):
            selected_users = users.iloc[indices]
            selected_posts = real_posts.loc[real_posts["account_id"].isin(selected_users["account_id"]), POST_COLUMNS]
            selected_users.to_csv(user_fold / f"{partition}.tsv", sep="\t", index=False)
            selected_posts.to_csv(post_fold / f"{partition}.tsv", sep="\t", index=False)


def main():
    real_posts = pd.read_csv(REAL_POSTS_PATH, sep="\t")
    create_splits(real_posts, USER_OUTPUT_DIR, POST_OUTPUT_DIR)


if __name__ == "__main__":
    main()
