import pandas as pd
import os
import shutil

percs = [8, 16]
folds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
real_posts_df = pd.read_csv("../dataset/real_posts_capped_64.tsv", sep="\t")
real_posts_df = real_posts_df.drop_duplicates(subset="account_id")
real_posts_df = real_posts_df.drop(columns=[c for c in real_posts_df.columns if c not in ["account_id", "user_label"]])

for perc in percs:
    for fold in folds:
        dst_dir = f"user_classification/noleakage/{perc}_perc/cross_validation/fold_{fold}/"
        os.makedirs(dst_dir, exist_ok=True)
        # copy the test set
        shutil.copy(f"user_classification/noleakage/cross_validation/fold_{fold}/test.tsv", dst_dir)

        # retrieve the posts from the users in the corresponding post classification dataset
        posts_from_users = pd.read_csv(f"post_classification/noleakage/percented_train_r/{perc}_perc/cross_validation/fold_{fold}/train.tsv", sep="\t")
        users_ids_to_keep = posts_from_users["account_id"].drop_duplicates().tolist()
        users_to_keep = real_posts_df[real_posts_df["account_id"].isin(users_ids_to_keep)]
        users_to_keep.to_csv(os.path.join(dst_dir, "train.tsv"), index=False, sep="\t")
        print(f"PERC {perc}  FOLD {fold}")
        print(f"  Number of posts: {len(posts_from_users)}")
        print(f"  Number of users: {len(users_to_keep)}")


