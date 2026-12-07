import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import esm
import pandas as pd
from tqdm import tqdm

# ----------------------------
# Load ESM-2 model
# ----------------------------
# model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model, alphabet = esm.pretrained.esm2_t6_8M_UR50D() # 320 dim
# model, alphabet = esm.pretrained.esm2_t30_150M_UR50D() # 640 dim 
# print(alphabet)
batch_converter = alphabet.get_batch_converter()
model.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = "cpu"
model = model.to(device)

# ----------------------------
# Load file (code \t sequence)
# ----------------------------
def load_file(path):
    data = []
    with open(path, "r") as f:
        for line in f:
            code, seq = line.strip().split(",")
            data.append((code, seq))
    return data

# file1 = load_file("codeANDsequence.csv")
# file2 = load_file("codeANDsequence_negatome.csv")
file = load_file("exo_sorted_sequences.csv")


# combine if needed
# all_data = file1 + file2
all_data = file

all_data = sorted(all_data, key=lambda x: len(x[1]))



# ----------------------------
# Embedding function
# mean pooling over residues
# ----------------------------
@torch.no_grad()
def embed_sequences(data, batch_size=1):
    results = {}

    for i in tqdm(range(0, len(data), batch_size)):
        batch = data[i:i+batch_size]

        labels, seqs = zip(*batch)
        batch_labels, batch_strs, batch_tokens = batch_converter(list(zip(labels, seqs)))

        batch_tokens = batch_tokens.to(device)

        out = model(batch_tokens, repr_layers=[6], return_contacts=False)
        reps = out["representations"][6]
        for j, label in enumerate(labels):
            # remove special tokens (CLS, EOS)
            # seq_rep = reps[j, 1:len(seqs[j]) + 1].mean(0) # mean pooling
            seq_rep = reps[j, 1:len(seqs[j]) + 1]
            results[label] = seq_rep.cpu()

    return results


embeddings = embed_sequences(all_data)

# ----------------------------
# Save embeddings
# ----------------------------

torch.save(embeddings, "/data/t.pham1/esm/esm2_reviewed_cellNexo_320dim_fullseq.pt")
