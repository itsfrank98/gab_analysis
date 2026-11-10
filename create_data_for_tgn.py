"""
In questo file creiamo i csv necessari per lanciare tgn. Al momento le interazioni gestite sono follow, authorship,
comment, user evolution. Se vuoi considerare un altro tipo di interazione devi prima creare i file negli snapshot,
e poi implementare qui la gestione di quell'interazione

IMPORTANTE:
type_interaction values:
- 0 indica il follow
- 1 indica l'evoluzione degli utenti
"""

from utils import load_from_pickle, save_to_pickle
from synthetic_dataset.network_creation import read_edg_file
from tqdm import tqdm
import numpy as np
import os
import pandas as pd
import random
import torch

def create_mapping(dst_mapping, src, synthetic_batches_src=None, n_of_synthetic_batches=4):
    df_real = pd.read_csv(src)
    users = list(set(df_real["account_id"].tolist()))
    if synthetic_batches_src:
        synthetic_batches = [pd.read_csv(os.path.join(synthetic_batches_src, f"batch_{i}_synthetic.tsv"), sep="\t") for i in np.arange(n_of_synthetic_batches)]
        user_batches = [b["account_id"].drop_duplicates().tolist() for b in synthetic_batches]
        for batch in user_batches:
            users += batch
    mapping = {users[v]: v for v in range(len(users))}
    save_to_pickle(dst_mapping, mapping)


def interaction_authorship_dataset_creation(src, content_features, type_interaction, df_name):
    """
    This method manages the 'author' relation between a user and some content. The possible authorship types are 2:
     1) user writes a comment: source is the user ID, target is the ID of the post that the user is commenting;
     2) user writes a post: source is the user ID, target is the ID of the post that the user is writing
    type_interaction: 2 for the user posting a comment, 3 for the user publishing a post
    """
    ld = []     # list of dictionaries that will be later converted in the output dataframe
    if type_interaction == 2:
        target_field = "in_reply_to_id"
    elif type_interaction == 3:
        target_field = "id"
    else:
        raise ValueError("Select a valid value for the type interaction")

    dirs = [d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))]
    for i, d in enumerate(dirs):
        df_comments = pd.read_csv(os.path.join(src, d, df_name))
        print(len(df_comments))
        for j, row in tqdm(df_comments.iterrows()):
            source = row["account_id"]
            target = row[target_field]
            features = content_features[row["id"]]
            ld.append({"source": mapping[source], "target": target, "timestamp": i, "state_label": 0,
                       "comma_separated_list_of_features": ",".join(str(e) for e in features), "type_interaction": type_interaction})
    return pd.DataFrame(ld)

def interaction_follow_dataset_creation(src, features, full_users_set, mapping, df_name="posts_incremental.tsv",
                                        shuffle_until=None, reset_network=False, initialize_users_snap_0=True):
    """
    reset_network: set to true when you are in the baseline case, where we don't consider the temporal correlation of the data
    initialize_users_snap_0: set it to true if you want all the users in the dataset to be initialized as zero vectors in the first snapshot
    """
    ld = []
    network_so_far = set()
    edge_feat_dim = 172
    node_feat_dim = features[list(features.keys())[0]].shape[0]
    dirs = [d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))]
    if shuffle_until:
        incremental_df_name = "posts_incremental_shuffled.csv"
        to_shuffle = dirs[:shuffle_until]
        random.shuffle(to_shuffle)
        dirs = to_shuffle + dirs[shuffle_until:]
        df_snaps = []
        for d in dirs:
            df_snaps.append(pd.read_csv(os.path.join(src, d, "posts_current_snapshot.csv")).drop(columns=["Unnamed: 0"]))
            df_shuffled_inc = pd.concat(df_snaps)
            df_shuffled_inc.to_csv(os.path.join(src, d, incremental_df_name), index=False)
            print(len(df_shuffled_inc))

    for i, d in tqdm(enumerate(sorted(dirs))):
        print(d)
        if d.__contains__("synthetic_snapshots"):
            continue
        df_incremental = pd.read_csv(os.path.join(src, d, df_name), sep="\t")
        network = set(read_edg_file(os.path.join(src, d, "social_network.edg"), type_pairs="tuple"))
        if reset_network:
            edges_to_add = network
        else:
            edges_to_add = network - network_so_far

        users_so_far = list(set(df_incremental["account_id"].tolist()))
        for u in tqdm(users_so_far):
            posts_by_user = df_incremental[df_incremental["account_id"] == u]["id"].tolist()
            posts_features = [features[i] for i in posts_by_user]
            avg = torch.stack(posts_features).mean(dim=0).numpy()
            ld.append({"follower_id": mapping[u], "followed_id": mapping[u], "timestamp": i, "state_label": 0,
                       "comma_separated_list_of_features": ",".join(str(e) for e in avg), "type_interaction": 1})
        if initialize_users_snap_0 and i == 0:
            users_not_in_first_snap = list(full_users_set - set(users_so_far))
            for u in users_not_in_first_snap:
                ld.append({"follower_id": mapping[u], "followed_id": mapping[u], "timestamp": 0, "state_label": 0,
                           "comma_separated_list_of_features": ",".join(str(e) for e in np.zeros(node_feat_dim)), "type_interaction": 1})
        for edge in edges_to_add:
            try:
                ld.append({"follower_id": mapping[int(edge[0])], "followed_id": mapping[int(edge[1])], "timestamp": i, "state_label": 0,
                       "comma_separated_list_of_features": ",".join(str(e) for e in np.zeros(edge_feat_dim)), "type_interaction": 0})
            except KeyError:
                pass
        network_so_far = network
    return pd.DataFrame(ld)


if __name__ == "__main__":
    CONSIDER_SYNTHETIC = True
    CREATE_INTERACTION_DF = True
    RESET_NETWORK = False
    SHUFFLE_UNTIL = None  # -3 Se settato a none non fa lo shuffling temporale (snapshot ordinati in maniera casuale)
    CREATE_SYNTHETIC_SNAPSHOTS = False  # Se vuoi creare snapshot sintetici random
    SYNTHETIC_SNAPSHOTS_COUNT = 4  # setta questa variabile al numero di snapshot che vuoi creare, o che sono già esistenti
    INITIALIZE_USERS_SNAP_0 = False
    REAL_DATASET_DIR = "dataset"
    SYNTHETIC_DATASET_DIR = "synthetic_dataset"
    EMBEDDING_TYPE = "bert"

    # BERT FEATURES PATHS
    # "features/bert_features/bert_features_real_posts.pkl"
    FEATURES_REAL_POSTS_SRC = os.path.join(REAL_DATASET_DIR, f"features/{EMBEDDING_TYPE}_features/real_posts.pkl")
    FEATURES_REAL_COMMENTS_SRC = os.path.join(REAL_DATASET_DIR, f"features/{EMBEDDING_TYPE}_features/real_comments.pkl")
    FEATURES_SYNTHETIC_SRC = os.path.join(SYNTHETIC_DATASET_DIR, f"features/{EMBEDDING_TYPE}_features/covelli_synthetic_4snaps.pkl")

    df_names = ["comments_current_snapshot.tsv", "posts_current_snapshot.tsv"]
    processed_contents_src = ["comments_only_posting_users.csv", "posts_processed.csv"]
    MAPPING_NAME = "mapping_4_batches.pkl"  # "mapping_baseline.pkl"
    #SYNTHETIC_POSTS_SRC = os.path.join(SYNTHETIC_DATASET_DIR, "synthetic_posts", "synthetic_posts_10k_final.tsv")
    SYNTHETIC_POSTS_SRC = "synthetic_dataset/covelli_dataset/synthetic_posts_covelli_labeled.tsv" #os.path.join("for_immense", "synthetic_posts_10k_final.tsv")

    SNAPSHOT_SRC = os.path.join(REAL_DATASET_DIR, "files_for_tgn", "snapshots_30_06_with_covelli_synthetic")        # "baseline"
    SYNTHETIC_SNAPSHOTS_SRC = os.path.join(SNAPSHOT_SRC, "synthetic_snapshots")
    REAL_SNAPSHOTS_SRC = os.path.join(SNAPSHOT_SRC, "real_snapshots")
    CONTENT_PROCESSED_SRC = os.path.join(REAL_DATASET_DIR, processed_contents_src[1])
    NAME = "covelli_gab_posts"

    if not INITIALIZE_USERS_SNAP_0:
        NAME += "_no_zero_snap0"
    OUTPUT_GAB_DF_NAME = f"{NAME}_{EMBEDDING_TYPE}"    #_byuser

    df_name = df_names[1]

    if not os.path.exists(os.path.join(SNAPSHOT_SRC, MAPPING_NAME)):
        create_mapping(dst_mapping=os.path.join(SNAPSHOT_SRC, MAPPING_NAME),
                       src=os.path.join(REAL_DATASET_DIR, "posts_processed.csv"), synthetic_batches_src=SYNTHETIC_SNAPSHOTS_SRC,
                       n_of_synthetic_batches=SYNTHETIC_SNAPSHOTS_COUNT)
    mapping = load_from_pickle(os.path.join(SNAPSHOT_SRC, MAPPING_NAME))

    if CREATE_SYNTHETIC_SNAPSHOTS:
        synthetic_posts = pd.read_csv(SYNTHETIC_POSTS_SRC, sep="\t")
        shuffle = True
        if shuffle:        # shuffle posts
            shuffled = synthetic_posts.sample(frac=1).reset_index(drop=True)
            chunk_size = len(synthetic_posts) // SYNTHETIC_SNAPSHOTS_COUNT
            dfs = [shuffled.iloc[i * chunk_size:(i + 1) * chunk_size] for i in range(SYNTHETIC_SNAPSHOTS_COUNT)]
            dfs.append(shuffled.iloc[SYNTHETIC_SNAPSHOTS_COUNT * chunk_size:])
            for i, df in enumerate(dfs):
                df.to_csv(os.path.join(SYNTHETIC_SNAPSHOTS_SRC, f"batch_{i}_synthetic.tsv"), sep="\t", index=False)
        else:
            users_df = pd.read_csv("final_dataset/synthetic_user_profiles_10k.csv")
            chunk_size = len(users_df) // SYNTHETIC_SNAPSHOTS_COUNT
            users_dfs = [users_df.iloc[i * chunk_size:(i + 1) * chunk_size] for i in range(SYNTHETIC_SNAPSHOTS_COUNT)]
            users_dfs.append(users_df.iloc[SYNTHETIC_SNAPSHOTS_COUNT * chunk_size:])
            for i, df in enumerate(users_dfs):
                account_ids = df["account_id"].unique()
                batch_df = synthetic_posts[synthetic_posts["account_id"].isin(account_ids)]
                batch_df.to_csv(os.path.join(SYNTHETIC_SNAPSHOTS_SRC, f"batch_{i}_synthetic.tsv"), sep="\t", index=False)


    # branch that manages the interactions in the real dataset. If you already have a file like gab_posts_no_zero_snap0.tsv,
    # and you are going to work on the same real snapshots on which it was obtained, you can skip this block
    if CREATE_INTERACTION_DF:
        full_df = pd.read_csv(CONTENT_PROCESSED_SRC)
        users = set(full_df["account_id"].tolist())

        interaction_type = 0
        if df_name.__contains__("comment"):
            interaction_type = 2
            features = load_from_pickle(FEATURES_REAL_COMMENTS_SRC)
        elif df_name.__contains__("post"):
            interaction_type = 3
            features = load_from_pickle(FEATURES_REAL_POSTS_SRC)

        first_key = list(features.keys())[0]
        if type(features[first_key]) != torch.Tensor:
            for el in list(features.keys()):
                features[el] = torch.Tensor(features[el])

        # gestisce il follow e l'evoluzione degli utenti da uno snapshot all'altro
        df = interaction_follow_dataset_creation(src=REAL_SNAPSHOTS_SRC, features=features, full_users_set=users,
                                                 mapping=mapping, df_name=df_name, shuffle_until=SHUFFLE_UNTIL,
                                                 reset_network=RESET_NETWORK, initialize_users_snap_0=INITIALIZE_USERS_SNAP_0)

        # TODO la riga commentata sotto è per l'estensione, in cui consideriamo i commenti e le relazioni utente --writes--> post
        #df = interaction_authorship_dataset_creation(src=SNAPSHOT_SRC, content_features=features, df_name=df_name, type_interaction=interaction_type)
        #df.to_csv(os.path.join(SNAPSHOT_SRC, OUTPUT_GAB_DF_NAME + ".csv"), index=False)
        df.to_csv(os.path.join(SNAPSHOT_SRC, OUTPUT_GAB_DF_NAME + ".tsv"), sep="\t", index=False)   # quoting=3, escapechar="\\",

    # branch that manages the synthetic dataset
    if CONSIDER_SYNTHETIC:
        df = pd.read_csv(os.path.join(SNAPSHOT_SRC, OUTPUT_GAB_DF_NAME + ".tsv"), sep="\t")
        df = df.drop(columns=[c for c in df.columns if c.__contains__("Unnamed")])
        synthetic_features = load_from_pickle(FEATURES_SYNTHETIC_SRC)

        first_key = list(synthetic_features.keys())[0]
        if type(synthetic_features[first_key]) != torch.Tensor:
            for el in list(synthetic_features.keys()):
                synthetic_features[el] = torch.Tensor(synthetic_features[el])
        ld = []
        node_feat_dim = synthetic_features[list(synthetic_features.keys())[0]].shape[0]
        last_ts = sorted(df["timestamp"].tolist())[-1]+1
        synthetic_df_list = [f"batch_{i}_synthetic.tsv" for i in range(SYNTHETIC_SNAPSHOTS_COUNT)]
        already_initialized_users = []
        for d in synthetic_df_list:
            synthetic_df = pd.read_csv(os.path.join(SYNTHETIC_SNAPSHOTS_SRC, d), sep="\t")
            synthetic_df = synthetic_df[synthetic_df["id"].isin(list(synthetic_features.keys()))]
            #print(len(synthetic_df))
            users = synthetic_df["account_id"].drop_duplicates().tolist()
            for u in tqdm(users):
                posts_by_user = synthetic_df[synthetic_df["account_id"] == u]["id"].tolist()
                posts_features = [synthetic_features[int(i)] for i in posts_by_user]
                avg = torch.stack(posts_features).mean(dim=0).numpy()
                ld.append({"follower_id": mapping[u], "followed_id": mapping[u], "timestamp": last_ts, "state_label": 0,        # Evoluzione dell'utente nello snapshot corrente
                           "comma_separated_list_of_features": ",".join(str(e) for e in avg), "type_interaction": 1})
                if INITIALIZE_USERS_SNAP_0 and u not in already_initialized_users:
                    ld.append({"follower_id": mapping[u], "followed_id": mapping[u], "timestamp": 0, "state_label": 0,              # Aggiungo l'utente con features = 0 nello snapshot 0
                               "comma_separated_list_of_features": ",".join(str(e) for e in np.zeros(node_feat_dim)), "type_interaction": 1})
                    already_initialized_users.append(u)
            last_ts += 1

        df_synth = pd.DataFrame(ld)
        final_df = pd.concat([df, df_synth]).sort_values(by=["timestamp"])
        final_df.to_csv(os.path.join(SNAPSHOT_SRC, OUTPUT_GAB_DF_NAME + f"_with_synthetic_{SYNTHETIC_SNAPSHOTS_COUNT}.tsv"), sep="\t", index=False)
        final_df.to_csv(os.path.join("../tgn/data/clean_data",
                                     OUTPUT_GAB_DF_NAME + f"_with_synthetic_{SYNTHETIC_SNAPSHOTS_COUNT}.tsv"),
                        sep="\t", index=False)