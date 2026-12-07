import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import pandas as pd
import numpy as np
import numpy as np
from tqdm import tqdm
import gc
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
# from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import KFold
# import xgboost as xgb
import numpy as np
# from catboost import CatBoostClassifier
# from imblearn.over_sampling import SMOTE, BorderlineSMOTE
# from imblearn.combine import SMOTETomek
from collections import Counter
# import xgboost as xgb
from collections import defaultdict
import random
import os
import csv
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# embeddingpath = "esm2_embeddings_trainingdata.pt"
# embeddingpath = "/data/t.pham1/esm/esm2_embeddings_640dim_fullseq.pt"
embeddingpath = "/data/t.pham1/esm/esm2_embeddings_320dim_fullseq.pt"
negatomepair = "negatome_stringent_filtered.csv"
affinitypair = "pairANDaffinity.csv"
clusterpath = "clusterRes_cluster.tsv"

def map_protein_to_cluster():
    cluster_df = pd.read_csv(
        clusterpath,
        sep="\t",
        header=None,
        names=["representative", "protein"]
        )
    cluster_df["cluster"] = (
        cluster_df["representative"]
        .astype("category")
        .cat.codes
    )

    protein_to_cluster = dict(
        zip(cluster_df["protein"], cluster_df["cluster"])
    )
    return protein_to_cluster 

def affinity_to_class(interaction, affinity):
    if interaction == 0:
        return 0
    if affinity >= -6:
        return 1
    elif affinity >= -10:
        return 2
    else:
        return 3

def get_exo_samples(embeddings, exo_pairs):
    samples = []

    # PPB-Affinity
    pairs = pd.read_csv(exo_pairs)

    discarded = 0

    for _, row in pairs.iterrows():

        p1 = row["prot1"]
        p2 = row["prot2"]
    

        pair_code = f"{p1}_PAIR_{p2}"

        if (
            p1 in embeddings and
            p2 in embeddings  #and
            #pair_code in embeddings
        ):
            samples.append(
                {
                    "p1": p1,
                    "p2": p2,
                    "e1": embeddings[p1],
                    "e2": embeddings[p2],
                    # "epair": embeddings[pair_code],
                    "label": -1
                }
            )
        else:
            discarded += 1
            print(f"Missing embedding for pair: {p1}, {p2}, {pair_code}")
    return samples

def get_samples(protein_to_cluster=None):

    embeddings = torch.load(embeddingpath, map_location="cpu")
    print(len(embeddings), "embeddings found.")
    samples = []

    # PPB-Affinity
    ppb = pd.read_csv(affinitypair)

    samcount = {}
    discardppb = 0
    discardneg = 0

    for _, row in ppb.iterrows():

        p1 = row["prot1"]
        p2 = row["prot2"]
        affinity = float(row["affinity"])
        p1_cluster = protein_to_cluster.get(p1, None)
        p2_cluster = protein_to_cluster.get(p2, None)

        pair_code = f"{p1}_PAIR_{p2}"

        if (
            p1 in embeddings and
            p2 in embeddings and
            pair_code in embeddings
        ):
            label = affinity_to_class(1, affinity)
            if label not in samcount:
                samcount[label] = 0
            else:
                samcount[label] += 1
            
            samples.append(
                {
                    "p1": p1,
                    "p2": p2,
                    "p1_cluster": p1_cluster,
                    "p2_cluster": p2_cluster,
                    "e1": embeddings[p1],
                    "e2": embeddings[p2],
                    "epair": embeddings[pair_code],
                    "interaction": 1,
                    "affinity": affinity,
                    "label": label
                }
            )
        else:
            discardppb += 1
            print(f"Missing embedding for pair: {p1}, {p2}, {pair_code}")

    # Negatome
    neg = pd.read_csv(negatomepair)

    for _, row in neg.iterrows():

        p1 = row["prot1"]
        p2 = row["prot2"]
        p1_cluster = protein_to_cluster.get(p1, None)
        p2_cluster = protein_to_cluster.get(p2, None)
        pair_code = f"{p1}_PAIR_{p2}"

        if (
            p1 in embeddings and
            p2 in embeddings and
            pair_code in embeddings
        ):
            label = affinity_to_class(0, np.nan)
            if label not in samcount:
                samcount[label] = 0
            else:
                samcount[label] += 1
            samples.append(
                {
                    "p1": p1,
                    "p2": p2,
                    "p1_cluster": p1_cluster,
                    "p2_cluster": p2_cluster,
                    "e1": embeddings[p1],
                    "e2": embeddings[p2],
                    "epair": embeddings[pair_code],
                    "interaction": 0,
                    "affinity": np.nan,
                    "label": label
                }
            )
        else:
            discardneg += 1
            print(f"Missing embedding for pair: {p1}, {p2}, {pair_code}")

    print(len(samples), "samples found.")
    print(f"Discussed PPB pairs with missing embeddings: {discardppb}")
    print(f"Discussed Negatome pairs with missing embeddings: {discardneg}")
    return samples 

def split_samples(samples, n_splits=5, random_state=42):
    cluster_df = pd.read_csv(clusterpath, sep="\t", header=None, names=["representative", "protein"])
    cluster_df["cluster"] = (cluster_df["representative"].astype("category").cat.codes)
    protein_to_cluster = dict(zip(cluster_df["protein"], cluster_df["cluster"]))
    split_df = pd.DataFrame(
        {
            "prot1": [s["p1"] for s in samples],
            "prot2": [s["p2"] for s in samples],
            "idx": range(len(samples))
        }
    )
    print(len(split_df), "samples found.")
    split_df["cluster1"] = split_df["prot1"].map(protein_to_cluster)
    split_df["cluster2"] = split_df["prot2"].map(protein_to_cluster)

    assert split_df["cluster1"].isna().sum() == 0
    assert split_df["cluster2"].isna().sum() == 0
    clusters = sorted(set(split_df["cluster1"])| set(split_df["cluster2"]))
    # print(len(clusters), "unique clusters found.")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    return kf.split(clusters), split_df

def kfold_cluster(samples, protein_to_cluster, K=5, seed=42):
    split_df = pd.DataFrame(
        {
            "prot1": [s["p1"] for s in samples],
            "prot2": [s["p2"] for s in samples],
            "idx": range(len(samples))
        }
    )
    print(len(split_df), "samples found.")
    split_df["cluster1"] = split_df["prot1"].map(protein_to_cluster)
    split_df["cluster2"] = split_df["prot2"].map(protein_to_cluster)

    assert split_df["cluster1"].isna().sum() == 0
    assert split_df["cluster2"].isna().sum() == 0
    clusters = sorted(set(split_df["cluster1"]) | set(split_df["cluster2"]))
    print(len(clusters), "unique clusters found.")

    random.seed(seed)
    # -------------------------------------------------------
    # Step 1. cluster -> labels
    # -------------------------------------------------------
    cluster_labels = defaultdict(set)

    for sample in samples:
        cluster_labels[sample["p1_cluster"]].add(sample["label"])
        cluster_labels[sample["p2_cluster"]].add(sample["label"])

    # -------------------------------------------------------
    # Step 2. Group clusters by label combination
    # -------------------------------------------------------
    label_groups = defaultdict(list)

    for cluster, labels in cluster_labels.items():
        label_groups[frozenset(labels)].append(cluster)

    # -------------------------------------------------------
    # Step 3. Split each label group across K folds
    # -------------------------------------------------------
    fold_clusters = [set() for _ in range(K)]

    for label_set, clusters in label_groups.items():
        clusters = clusters.copy()
        random.shuffle(clusters)

        # distribute evenly
        for i, cluster in enumerate(clusters):
            fold_clusters[i % K].add(cluster)

    # print(fold_clusters)
    for fold in fold_clusters:
        print(len(fold))
    return fold_clusters, split_df 


class PPIDataset(Dataset):
    def __init__(self, samples, com = False):
        self.samples = samples
        self.com = com
        if self.com:
            print("Return also complex embedding")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        e1 = torch.as_tensor(s["e1"], dtype=torch.float32)  # (L1, D)
        e2 = torch.as_tensor(s["e2"], dtype=torch.float32)  # (L2, D)
        if self.com:
            ecom = torch.as_tensor(s["epair"], dtype=torch.float32)  # (L2, D)
        label = s["label"]
        if self.com:
            return e1, e2, ecom, label
        return e1, e2, label

def collate_fn(batch):
    e1_list, e2_list, labels = zip(*batch)


    len1 = [e.shape[0] for e in e1_list]
    len2 = [e.shape[0] for e in e2_list]
    max1, max2 = max(len1), max(len2)

    # print("MAX:", max1, max2)
    
    dim = e1_list[0].shape[1]

    batch_size = len(batch)
    e1_pad = torch.zeros(batch_size, max1, dim)
    e2_pad = torch.zeros(batch_size, max2, dim)
    mask1 = torch.ones(batch_size, max1, dtype=torch.bool)  # True = padding
    mask2 = torch.ones(batch_size, max2, dtype=torch.bool)

    for i, (e1, e2) in enumerate(zip(e1_list, e2_list)):
        l1, l2 = e1.shape[0], e2.shape[0]
        e1_pad[i, :l1] = e1
        e2_pad[i, :l2] = e2
        mask1[i, :l1] = False
        mask2[i, :l2] = False

    labels = torch.tensor(labels, dtype=torch.long) # for multiclass classification 
    # labels = torch.tensor(labels, dtype=torch.float32).reshape(-1, 1) # for regression  
    return e1_pad, e2_pad, mask1, mask2, labels

def collate_doubld(batch):
    erec_list, elig_list, ecom_list, labels = zip(*batch)

    len1 = [e.shape[0] for e in erec_list]
    len2 = [e.shape[0] for e in elig_list]
    len3 = [e.shape[0] for e in ecom_list]
    max1, max2, max3 = max(len1), max(len2), max(len3)
    dim = ecom_list[0].shape[1]

    # print(max1, clearmax2, max3,  dim) 

    batch_size = len(batch)
    erec_pad = torch.zeros(batch_size, max1, dim)
    elig_pad = torch.zeros(batch_size, max2, dim)
    ecom_pad = torch.zeros(batch_size, max3, dim)
    mask1 = torch.ones(batch_size, max1, dtype=torch.bool)  # True = padding
    mask2 = torch.ones(batch_size, max2, dtype=torch.bool)
    mask3 = torch.ones(batch_size, max3, dtype=torch.bool)

    for i, (erec, elig, ecom) in enumerate(zip(erec_list, elig_list, ecom_list)):
        l1, l2, l3= erec.shape[0], elig.shape[0], ecom.shape[0]
        erec_pad[i, :l1] = erec
        elig_pad[i, :l2] = elig
        ecom_pad[i, :l3] = ecom

        mask1[i, :l1] = False
        mask2[i, :l2] = False
        mask3[i, :l3] = False 

    labels = torch.tensor(labels, dtype=torch.long) # for multiclass classification 
    # labels = torch.tensor(labels, dtype=torch.float32).reshape(-1, 1) # for regression  
    return erec_pad, elig_pad, ecom_pad, mask1, mask2, mask3, labels

class DoubleCrossAttention(nn.Module):
    def __init__(self, embed_dim, nhead=4, dropout=0.3):
        super().__init__()
        print(f"Create Cross Attention model with {nhead} heads")
        self.cross_complex = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=nhead, batch_first=True)
        self.cross_pairwise = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=nhead, batch_first=True)

        self.seqCom = nn.Sequential(
            nn.Linear(embed_dim*2, 64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.seqInt = nn.Sequential(
            nn.Linear(embed_dim*2, 64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.dec = nn.Sequential(
            nn.Linear(64*2, 4)
        )

    def forward(self, embRec, embLig, embCom, maskRec, maskLig, maskCom):
        out_R2C, attn_R2C = self.cross_complex(query=embRec, key=embCom, value=embCom, key_padding_mask=maskCom)
        out_L2C, attn_L2C = self.cross_complex(query=embLig, key=embCom, value=embCom, key_padding_mask=maskCom)

        out_L2R, attn_L2R = self.cross_pairwise(query=embLig, key = embRec, value=embRec, key_padding_mask=maskRec)
        out_R2L, attn_R2L = self.cross_pairwise(query=embRec, key = embLig, value=embLig, key_padding_mask=maskLig)

        # masked mean pooling (ignore padded positions)
        def masked_mean(x, mask):
            if mask is None:
                return x.mean(dim=1)
            valid = (~mask).unsqueeze(-1).float()
            return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1e-6)
        
        pooledR2C = masked_mean(out_R2C, maskRec)
        pooledL2C = masked_mean(out_L2C, maskLig)

        pooledL2R = masked_mean(out_L2R, maskLig)
        pooledR2L = masked_mean(out_R2L, maskRec)


        seqComIn = torch.cat([pooledR2C, pooledL2C], dim=1)

        seqIntIn = torch.cat([pooledL2R, pooledR2L], dim=1)

        seqComOut = self.seqCom(seqComIn) 
        seqIntOut = self.seqInt(seqIntIn)

        decIn = torch.cat([seqComOut,seqIntOut], dim=1)

        pred = self.dec(decIn)

        return pred

# cross attention on the global mean pooling embedding of the protein pair, instead of the residue-level embeddings 
class GlobalCrossAttention(nn.Module):
    def __init__(self, embed_dim, nhead=8, dropout=0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=nhead, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(embed_dim*2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4)
        )

    def forward(self, embA, embB, maskA=None, maskB=None):
        out_A2B, attn_A2B = self.cross_attn(
            query=embA, key=embB, value=embB, key_padding_mask=maskB
        )
        out_B2A, attn_B2A = self.cross_attn(
            query=embB, key=embA, value=embA, key_padding_mask=maskA
        )

        # masked mean pooling (ignore padded positions)
        # def masked_mean(x, mask):
        #     if mask is None:
        #         return x.mean(dim=1)
        #     valid = (~mask).unsqueeze(-1).float()
        #     return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1e-6)

        # pooled_A = masked_mean(out_A2B, maskA)
        # pooled_B = masked_mean(out_B2A, maskB)

        final_feat = torch.cat([out_A2B, out_B2A], dim=1)
        pred = self.fc(final_feat)

        return pred

class PerResidueCrossAttention(nn.Module):
    def __init__(self, embed_dim, nhead=4, dropout=0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=nhead, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim*2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4)
        )

    def forward(self, embA, embB, maskA=None, maskB=None, return_attn=False):
        out_A2B, attn_A2B = self.cross_attn(
            query=embA, key=embB, value=embB, key_padding_mask=maskB
        )
        out_B2A, attn_B2A = self.cross_attn(
            query=embB, key=embA, value=embA, key_padding_mask=maskA
        )

        # masked mean pooling (ignore padded positions)
        def masked_mean(x, mask):
            if mask is None:
                return x.mean(dim=1)
            valid = (~mask).unsqueeze(-1).float()
            return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1e-6)
        pooled_A = masked_mean(out_A2B, maskA)
        pooled_B = masked_mean(out_B2A, maskB)

        # # masked max pooling (ignore padded positions)
        # def masked_max(x, mask):
        #     if mask is None:
        #         return x.max(dim=1).values
        #     valid = (~mask).unsqueeze(-1)
        #     x_masked = x.masked_fill(~valid, float('-inf'))
        #     return x_masked.max(dim=1).values

        # pooled_A = masked_max(out_A2B, maskA)
        # pooled_B = masked_max(out_B2A, maskB)
       

        final_feat = torch.cat([pooled_A, pooled_B], dim=1)
        pred = self.fc(final_feat)

        if return_attn:
            attn_matrix = attn_A2B.mean(dim=0)
            return pred, attn_matrix.detach().cpu().numpy()
        return pred
    
    
def train_model(model, train_loader, cross_loader, test_loader, class_weights, device, modelName = 'doublecrossresidue320', foldName = 'any', num_epochs=50):
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))# this is for multiclass classification problem
    # criterion = nn.MSELoss() # this is for regression problem 
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_test_loss = float("inf")
    patience, patience_counter = 10, 0

    epoches = []
    testlosses = []
    crosslosses = []
    trainlosses = []

    for epoch in tqdm(range(num_epochs)):
        current_lr = optimizer.param_groups[0]['lr'] 
        print(f'EPOCH {epoch} with learning rate {current_lr}')
        epoches.append(epoch)
        model.train()
        train_loss = 0.0
        for erec, elig, ecom, e1mask, e2mask, e3mask, labels in train_loader:
            erec, elig, ecom, e1mask, e2mask, e3mask, labels = erec.to(device), elig.to(device), ecom.to(device), e1mask.to(device), e2mask.to(device), e3mask.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(erec, elig, ecom, e1mask, e2mask, e3mask) 
        # for erec, elig, e1mask, e2mask, labels in train_loader:
        #     erec, elig, e1mask, e2mask, labels = erec.to(device), elig.to(device), e1mask.to(device), e2mask.to(device), labels.to(device)
            # optimizer.zero_grad()
            # outputs = model(erec, elig, e1mask, e2mask)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * erec.size(0)

        train_loss /= len(train_loader.dataset)

        # free training-phase memory before switching to eval
        torch.cuda.empty_cache()
        gc.collect()

        # Validation
        model.eval()

        cross_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for erec, elig, ecom, e1mask, e2mask, e3mask, labels in cross_loader:
                erec, elig, ecom, e1mask, e2mask, e3mask, labels = erec.to(device), elig.to(device), ecom.to(device), e1mask.to(device), e2mask.to(device), e3mask.to(device), labels.to(device)
                outputs = model(erec, elig, ecom, e1mask, e2mask, e3mask) 
            # for erec, elig, e1mask, e2mask, labels in cross_loader:
            #     erec, elig, e1mask, e2mask, labels = erec.to(device), elig.to(device), e1mask.to(device), e2mask.to(device), labels.to(device)
            #     outputs = model(erec, elig, e1mask, e2mask)

                loss = criterion(outputs, labels)
                cross_loss += loss.item() * erec.size(0)


                preds = torch.argmax(outputs, dim=1) # this is for multiclass classification 
                # preds = torch.round(outputs.flatten()) #  this is for regression 
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        cross_loss /= len(cross_loader.dataset)
        val_confusion = confusion_matrix(all_labels, all_preds)
        val_report = classification_report(all_labels, all_preds, digits=4)
        print(f"Validation Confusion Matrix:\n{val_confusion}")
        print(f"Validation Classification Report:\n{val_report}")

        torch.cuda.empty_cache()
       

        # Test with samples containing no common proteins with training set
        test_loss = 0.0
        all_test_preds = []
        all_test_labels = []
        with torch.no_grad():
            for erec, elig, ecom, e1mask, e2mask, e3mask, labels in test_loader:
                erec, elig, ecom, e1mask, e2mask, e3mask, labels = erec.to(device), elig.to(device), ecom.to(device), e1mask.to(device), e2mask.to(device), e3mask.to(device), labels.to(device)
                outputs = model(erec, elig, ecom, e1mask, e2mask, e3mask) 
            # for erec, elig, e1mask, e2mask, labels in test_loader:
            #     erec, elig, e1mask, e2mask, labels = erec.to(device), elig.to(device), e1mask.to(device), e2mask.to(device), labels.to(device)    
            #     outputs = model(erec, elig, e1mask, e2mask)

                loss = criterion(outputs, labels)
                test_loss += loss.item() * erec.size(0)

                preds = torch.argmax(outputs, dim=1) # this is for multiclass classification 
                # preds = torch.round(outputs.flatten()) #  this is for regression 
                all_test_preds.extend(preds.cpu().numpy())
                all_test_labels.extend(labels.cpu().numpy())

        test_loss /= len(test_loader.dataset)
        test_confusion = confusion_matrix(all_test_labels, all_test_preds)
        test_report = classification_report(all_test_labels, all_test_preds, digits=4)
        print(f"Test Confusion Matrix:\n{test_confusion}")
        print(f"Test Classification Report:\n{test_report}")

        scheduler.step(test_loss)

        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Cross Loss: {cross_loss:.4f}, Test Loss: {test_loss:.4f}")
        testlosses.append(test_loss)
        trainlosses.append(train_loss)
        crosslosses.append(cross_loss)

        torch.cuda.empty_cache()

        # Check for improvement
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            patience_counter = 0
            torch.save(model.state_dict(), f"best_model_fold_{foldName}.pth")
            print("Model saved.")
        else:
            # torch.save(model.state_dict(), f"model_{epoch+1}_fold_{foldName}.pth")
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                df = pd.DataFrame({
                    'epoch': epoches,
                    'train': trainlosses,
                    'test': testlosses,
                    'cross': crosslosses
                })

                # Save to CSV
                df.to_csv(f'Model_{modelName}_Fold_{foldName}.csv', index=False)
                return 

    df = pd.DataFrame({
        'epoch': epoches,
        'train': trainlosses,
        'test': testlosses,
        'cross': crosslosses
    })

    # Save to CSV
    df.to_csv(f'Model_{modelName}_Fold_{foldName}.csv', index=False)
    return 

def mainCrossAttentionFinal():
    protein2cluster = map_protein_to_cluster()
    samples = get_samples(protein2cluster)
    # samples, labels = get_labled_samples(samples)
    fold_cluster, split_df = kfold_cluster(samples, protein2cluster, K=10, seed=42)
    
    # keep the first fold for validation, and the rest for training 
        
    test_clusters = fold_cluster[0] 
    train_clusters = set()
    for i, _ in enumerate(fold_cluster):
        if i != 0:
            train_clusters = train_clusters.union(fold_cluster[i])
    print(f"Intersection of train and test clusters: {train_clusters.intersection(test_clusters)}")


    print(len(train_clusters), "train clusters,", len(test_clusters), "test clusters.")
    train_idx = split_df[
        split_df["cluster1"].isin(train_clusters)
        &
        split_df["cluster2"].isin(train_clusters)
    ].index

    test_idx_based = split_df[
        split_df["cluster1"].isin(test_clusters)
        &
        split_df["cluster2"].isin(test_clusters)
    ].index

    test_idx_cross = split_df[
        (split_df["cluster1"].isin(test_clusters) & split_df["cluster2"].isin(train_clusters))
        |
        (split_df["cluster1"].isin(train_clusters) & split_df["cluster2"].isin(test_clusters))
    ].index

    train_samples = [samples[i] for i in train_idx]
    test_samples_based = [samples[i] for i in test_idx_based]
    test_samples_cross = [samples[i] for i in test_idx_cross] 
    crossAttention1fold(train_samples, test_samples_based, test_samples_cross, foldName='final')
    print("==============================================") 


def mainCrossAttention():
    protein2cluster = map_protein_to_cluster()
    samples = get_samples(protein2cluster)
    # samples, labels = get_labled_samples(samples)
    fold_cluster, split_df = kfold_cluster(samples, protein2cluster)
    

    for fold, test_clusters in enumerate(fold_cluster):
        print(f"Fold {fold + 1}:")
        test_clusters = test_clusters 
        train_clusters = set()
        for i, _ in enumerate(fold_cluster):
            if i != fold:
                train_clusters = train_clusters.union(fold_cluster[i])

        print(len(train_clusters), "train clusters,", len(test_clusters), "test clusters.")
        train_idx = split_df[
            split_df["cluster1"].isin(train_clusters)
            &
            split_df["cluster2"].isin(train_clusters)
        ].index

        test_idx_based = split_df[
            split_df["cluster1"].isin(test_clusters)
            &
            split_df["cluster2"].isin(test_clusters)
        ].index

        test_idx_cross = split_df[
            (split_df["cluster1"].isin(test_clusters) & split_df["cluster2"].isin(train_clusters))
            |
            (split_df["cluster1"].isin(train_clusters) & split_df["cluster2"].isin(test_clusters))
        ].index

        train_samples = [samples[i] for i in train_idx]
        test_samples_based = [samples[i] for i in test_idx_based]
        test_samples_cross = [samples[i] for i in test_idx_cross] 
        crossAttention1fold(train_samples, test_samples_based, test_samples_cross, foldName=fold)
        print("==============================================")

def mainBoosting():
    protein2cluster = map_protein_to_cluster()
    samples = get_samples(protein2cluster)
    # samples, labels = get_labled_samples(samples)
    fold_cluster, split_df = kfold_cluster(samples, protein2cluster)

    f1scores_cross = []
    f1scores_based = []

    for fold, test_clusters in enumerate(fold_cluster):
        print(f"Fold {fold + 1}:")
        test_clusters = test_clusters 
        train_clusters = set()
        for i, _ in enumerate(fold_cluster):
            if i != fold:
                train_clusters = train_clusters.union(fold_cluster[i])

        print(len(train_clusters), "train clusters,", len(test_clusters), "test clusters.")
        train_idx = split_df[
            split_df["cluster1"].isin(train_clusters)
            &
            split_df["cluster2"].isin(train_clusters)
        ].index

        test_idx_based = split_df[
            split_df["cluster1"].isin(test_clusters)
            &
            split_df["cluster2"].isin(test_clusters)
        ].index

        test_idx_cross = split_df[
            (split_df["cluster1"].isin(test_clusters) & split_df["cluster2"].isin(train_clusters))
            |
            (split_df["cluster1"].isin(train_clusters) & split_df["cluster2"].isin(test_clusters))
        ].index

        train_samples = [samples[i] for i in train_idx]
        test_samples_based = [samples[i] for i in test_idx_based]
        test_samples_cross = [samples[i] for i in test_idx_cross]

        print(f"{len(train_samples)} train samples, {len(test_samples_based)} test based samples, {len(test_samples_cross)} test cross samples.")

        # f1score_cross, f1score_based = Catboost1fold(train_samples, test_samples_based, test_samples_cross)
        # f1score_cross, f1score_based  = XGBoost1fold(train_samples, test_samples_based, test_samples_cross)
        f1score_cross, f1score_based = DoubleCatboost1fold(train_samples, test_samples_based, test_samples_cross)
        f1scores_cross.append(f1score_cross)
        f1scores_based.append(f1score_based)

    print(f"F1 scores cross: {f1scores_cross}")
    print(f"F1 scores based: {f1scores_based}")
    print(f"Average f1 score cross 5 folds {np.mean(f1scores_cross):.4f}")
    print(f"Average f1 score based 5 folds {np.mean(f1scores_based):.4f}")
        


def crossAttention1fold(train_samples, test_samples_based, test_samples_cross, foldName='any'):
    print(f"{len(train_samples)} train samples, {len(test_samples_based)} test based samples, {len(test_samples_cross)} test cross samples.")

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2, 3]),
        y=[s["label"] for s in train_samples]
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # if not torch.cuda.is_available():
    #     print("USING CPU")

    device = "cpu"
    embed_dim = train_samples[0]["e1"].shape[-1]

    
    # ## Rec-Lig cross attention per residue model 
    # model = PerResidueCrossAttention(embed_dim=embed_dim, nhead=8, dropout=0.3).to(device)

    # train_loader = DataLoader(PPIDataset(train_samples), batch_size=16, shuffle=True, collate_fn=collate_fn)
    # val_loader = DataLoader(PPIDataset(test_samples_cross), batch_size=16, shuffle=False, collate_fn=collate_fn)
    # test_loader = DataLoader(PPIDataset(test_samples_based), batch_size=16, shuffle=False, collate_fn=collate_fn)

    
    # Rec-Com, Lig-Com cross attention per residue model 
    model = DoubleCrossAttention(embed_dim=embed_dim, nhead=8, dropout=0.3).to(device)

    train_loader = DataLoader(PPIDataset(train_samples, True), batch_size=16, shuffle=True, collate_fn=collate_doubld)
    val_loader = DataLoader(PPIDataset(test_samples_cross, True), batch_size=16, shuffle=False, collate_fn=collate_doubld)
    test_loader = DataLoader(PPIDataset(test_samples_based, True), batch_size=16, shuffle=False, collate_fn=collate_doubld)


    train_model(model, train_loader, val_loader, test_loader, class_weights, device, foldName=foldName, num_epochs=50)

def mainPredictEmbedding(exoembeddingpath, pairpath, modelpath, outputpath):
    # Load the model
    device = "cpu"
    embed_dim = 320  # Adjust this based on your embedding dimension
    model = PerResidueCrossAttention(embed_dim=embed_dim, nhead=8, dropout=0.3).to(device)
    model.load_state_dict(torch.load(modelpath, map_location=device))
    model.eval()

    # Load the embeddings
    embbedings = torch.load(exoembeddingpath, map_location="cpu")
    samples = get_exo_samples(embbedings, pairpath)

    # Create DataLoader for prediction
    predict_loader = DataLoader(PPIDataset(samples), batch_size=16, shuffle=False, collate_fn=collate_fn)

    predictions = []
    with torch.no_grad():
        for erec, elig, e1mask, e2mask, _ in predict_loader:
            erec, elig, e1mask, e2mask = erec.to(device), elig.to(device), e1mask.to(device), e2mask.to(device)
            outputs = model(erec, elig, e1mask, e2mask)
            preds = torch.argmax(outputs, dim=1)  # For multiclass classification
            predictions.extend(preds.cpu().numpy())

    # Save predictions to output path
    with open(outputpath, 'w') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['Protein1', 'Protein2', 'PredictedLabel'])
        for sample, pred in zip(samples, predictions):
            csv_writer.writerow([sample['p1'], sample['p2'], pred])
    

class MultiClassificationXGBoost:

    def __init__(self, num_classes):    
        self.model = xgb.XGBClassifier( # 
            objective="multi:softpob",   # or "multi:softmax"
            num_class=num_classes,
            n_estimators=500,
            max_depth=6,
            reg_lambda=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="exact",
            eval_metric="mlogloss"
        )



    def fit(self, X, levels, sample_weight = None):

        if sample_weight:
            print("Sample weight strategy: ", sample_weight)
            self.model.fit(
                X,
                levels,
                sample_weight=sample_weight,
                verbose=True
            )
        else:
            self.model.fit(
                X,
                levels,
                verbose=True
            )

    def predict(self, X):

        label = self.model.predict(X)

        return label

class MultiClassificationCatBoost:
    def __init__(self, class_weight=None):
        if not class_weight:
            self.model = CatBoostClassifier(
                loss_function='MultiLogloss',
                eval_metric='TotalF1',          
                # auto_class_weights='Balanced',   
                iterations=1200,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )
        else:
            print("Using customized class weights", class_weight)
            self.model = CatBoostClassifier(
                loss_function='MultiLogloss',
                eval_metric='TotalF1',          
                class_weights=class_weight,   
                iterations=1200,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )

    def fit(self, X, levels):

       
        self.model.fit(
            X,
            levels
        )

    def predict(self, X):

        label = self.model.predict(X)

        return label
    
def XGBoost1fold(train_samples, test_samples_based, test_samples_cross, use_smote=False):
    X_train = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in train_samples])
    y_train = np.array([s["label"] for s in train_samples])

    print("Training set class distribution:", Counter(y_train))
    c0, c1, c2, c3 = Counter(y_train)[0], Counter(y_train)[1], Counter(y_train)[2], Counter(y_train)[3]
    print(f"Class 0: {c0}, Class 1: {c1}, Class 2: {c2}, Class 3: {c3}")
    sampling_strategy = {
        0: int(c0),
        1: int(c0*0.8),
        3: int(c0*0.8)    
    }
    if use_smote:
        smote = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=0, random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        print("AFTER SMOTE, training set class distribution:", Counter(y_res)) 

    X_test_based = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_based])
    y_test_based = np.array([s["label"] for s in test_samples_based])

    X_test_cross = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_cross])
    y_test_cross = np.array([s["label"] for s in test_samples_cross])

    sample_weight_strategy = {0: 1, 1: 1, 2: 1, 3: 1.2}

    model = MultiClassificationXGBoost(num_classes=4)
    if use_smote:
        model.fit(X_res, y_res, sample_weight_strategy)
        # Evaluate on cross test set
    else:
        model.fit(X_train, y_train, sample_weight_strategy)

    y_pred_cross = model.predict(X_test_cross)
    print("Cross Test Set Classification Report:")
    print(classification_report(y_test_cross, y_pred_cross, digits=4))
    print("Cross Test Set Confusion Matrix:")  
    print(confusion_matrix(y_test_cross, y_pred_cross))

    # Evaluate on based test set
    y_pred_based = model.predict(X_test_based)
    print("Based Test Set Classification Report:")              
    print(classification_report(y_test_based, y_pred_based, digits=4))
    print("Based Test Set Confusion Matrix:")
    print(confusion_matrix(y_test_based, y_pred_based))

    f1_cross = (f1_score(y_test_cross, y_pred_cross, average='macro'))
    f1_based = (f1_score(y_test_based, y_pred_based, average='macro'))

    return f1_cross, f1_based


class DoubleHeadsCatboost():
    def __init__(self, class_weight=None):
        if not class_weight:
            self.binaryHead = CatBoostClassifier(
                loss_function='Logloss',
                eval_metric='TotalF1',
                auto_class_weights = 'Balanced',         
                iterations=600,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )
            self.multiHead = CatBoostClassifier(
                loss_function='MultiClass',
                eval_metric='TotalF1',    
                auto_class_weights = 'Balanced',               
                iterations=1000,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )
        else:
            print("Using customized class weights", class_weight)
            self.binaryHead = CatBoostClassifier(
                loss_function='Logloss', 
                class_weights = class_weight,
                eval_metric='TotalF1',          
                iterations=600,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )
            self.multiHead = CatBoostClassifier(
                loss_function='MultiClass',
                eval_metric='TotalF1',    
                class_weights=class_weight,          
                iterations=1000,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3,
                random_seed=42,
                early_stopping_rounds=50,
                verbose=100
            )
        

    def fit(self, X, y):
        y_bin = (y != 0).astype(np.int64)
        self.binaryHead.fit(
            X,
            y_bin
        )
        mask = y != 0

        X_filtered = X[mask]
        y_filtered = y[mask]
        
        self.multiHead.fit(X_filtered, y_filtered) 

    def predict(self, X):
        label = self.binaryHead.predict(X)
        # print(label)
        mask = label != 0

        X_filtered = X[mask] 
        y_multi = self.multiHead.predict(X_filtered) 
        # print(y_multi)
        label[mask] = y_multi.squeeze()
        return label 
        
def DoubleCatboost1fold(train_samples, test_samples_based, test_samples_cross):
    X_train = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in train_samples])
    y_train = np.array([s["label"] for s in train_samples])
    print("Training set class distribution:", Counter(y_train))

    c0, c1, c2, c3 = Counter(y_train)[0], Counter(y_train)[1], Counter(y_train)[2], Counter(y_train)[3]
    print(f"Class 0: {c0}, Class 1: {c1}, Class 2: {c2}, Class 3: {c3}")
    maxc = max(c0, c1, c2, c3)
    classweight = {0: maxc/c0, 1: 1.2*maxc/c1, 2: maxc/c2, 3:1.5*maxc/c3}


    X_test_based = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_based])
    y_test_based = np.array([s["label"] for s in test_samples_based])

    X_test_cross = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_cross])
    y_test_cross = np.array([s["label"] for s in test_samples_cross])

    model = DoubleHeadsCatboost()

   
    model.fit(X_train, y_train)

    # Evaluate on based test set
    y_pred_based = model.predict(X_test_based)
    print("Based Test Set Classification Report:")              
    print(classification_report(y_test_based, y_pred_based, digits=4))
    print("Based Test Set Confusion Matrix:")
    print(confusion_matrix(y_test_based, y_pred_based))

    # Evaluate on cross test set
    y_pred_cross = model.predict(X_test_cross)
    print("Cross Test Set Classification Report:")
    print(classification_report(y_test_cross, y_pred_cross, digits=4))
    print("Cross Test Set Confusion Matrix:")  
    print(confusion_matrix(y_test_cross, y_pred_cross))

    average_f1_cross = (f1_score(y_test_cross, y_pred_cross, average='macro'))
    average_f1_based = (f1_score(y_test_based, y_pred_based, average='macro'))

    return average_f1_cross, average_f1_based

def Catboost1fold (train_samples, test_samples_based, test_samples_cross, use_smote=False):
    X_train = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in train_samples])
    y_train = np.array([s["label"] for s in train_samples])
    print("Training set class distribution:", Counter(y_train))

    c0, c1, c2, c3 = Counter(y_train)[0], Counter(y_train)[1], Counter(y_train)[2], Counter(y_train)[3]
    print(f"Class 0: {c0}, Class 1: {c1}, Class 2: {c2}, Class 3: {c3}")
    maxc = max(c0, c1, c2, c3)
    classweight = {0: maxc/c0, 1: 1.2*maxc/c1, 2: maxc/c2, 3:1.5*maxc/c3}
    sampling_strategy = {
        0: int(c0),
        1: int(c0*0.8),
        3: int(c0*0.8)    
    }

    if use_smote:
        smote = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=0, random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        print("AFTER SMOTE, training set class distribution:", Counter(y_res)) 


    X_test_based = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_based])
    y_test_based = np.array([s["label"] for s in test_samples_based])

    X_test_cross = np.array([np.concatenate([s["e1"], s["e2"]], axis=0).flatten() for s in test_samples_cross])
    y_test_cross = np.array([s["label"] for s in test_samples_cross])

    model = MultiClassificationCatBoost()

    if use_smote:
        model.fit(X_res, y_res)
    else:
        model.fit(X_train, y_train)

    # Evaluate on cross test set
    y_pred_cross = model.predict(X_test_cross)
    print("Cross Test Set Classification Report:")
    print(classification_report(y_test_cross, y_pred_cross, digits=4))
    print("Cross Test Set Confusion Matrix:")  
    print(confusion_matrix(y_test_cross, y_pred_cross))

    # Evaluate on based test set
    y_pred_based = model.predict(X_test_based)
    print("Based Test Set Classification Report:")              
    print(classification_report(y_test_based, y_pred_based, digits=4))
    print("Based Test Set Confusion Matrix:")
    print(confusion_matrix(y_test_based, y_pred_based))

    average_f1_cross = (f1_score(y_test_cross, y_pred_cross, average='macro'))
    average_f1_based = (f1_score(y_test_based, y_pred_based, average='macro'))

    return average_f1_cross, average_f1_based



if __name__ == "__main__":
    # mainCrossAttention()
    # mainCatboost()
    # mainXGBoost()
    # main()
    # mainCrossAttention() # double cross 
    # mainCrossAttentionFinal() # train final model on all data and test on independent test set 100 epoch
    mainPredictEmbedding("/Users/giangpth/Study/PhD/Repo/Exosome/esm/data/esm2_reviewed_cellNexo_320dim_fullseq.pt",
                         "/Users/giangpth/Study/PhD/Repo/Exosome/EXO_RESULT_ALL/interaction_dict.csv",
                         "/Users/giangpth/Study/PhD/Repo/Exosome/esm/cross_attention_output/final50epoches/best_model_fold_final.pth",
                         "/Users/giangpth/Study/PhD/Repo/Exosome/EXO_RESULT_ALL/predictions_exo_reviewed.csv")
