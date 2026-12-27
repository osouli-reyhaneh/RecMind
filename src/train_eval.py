import os
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from agent import RecMindAgent

class RecDataset(Dataset):
    def __init__(self, df):
        self.users = torch.tensor(df['user_id'].values - 1, dtype=torch.long)
        self.items = torch.tensor(df['item_id'].values - 1, dtype=torch.long)
        self.labels = torch.tensor(df['rating'].values, dtype=torch.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]

def load_data(data_path="data/u.data"):
    if not os.path.exists(data_path):
        src_path = r"C:\Users\reneo\Desktop\macrec_project\data\u.data"
        if os.path.exists(src_path):
            os.makedirs("data", exist_ok=True)
            shutil.copy(src_path, data_path)
            print(f"Copied dataset from {src_path}")
        else:
            raise FileNotFoundError(f"Dataset not found at {data_path} or {src_path}")

    names = ['user_id', 'item_id', 'rating', 'timestamp']
    df = pd.read_csv(data_path, sep='\t', names=names, engine='python')
    num_users = int(df['user_id'].max())
    num_items = int(df['item_id'].max())

    df_sorted = df.sort_values(by=['user_id', 'timestamp'])
    test_idx = df_sorted.groupby('user_id').tail(1).index
    test_df = df_sorted.loc[test_idx].copy()
    train_df = df_sorted.drop(test_idx).copy()
    train_df['rating'] = (train_df['rating'] >= 3).astype(float)
    return train_df, test_df, num_users, num_items

def evaluate(model, test_df, num_items, device, k=10):
    model.eval()
    hits, ndcgs = [], []
    all_items = set(range(num_items))

    with torch.no_grad():
        for _, row in test_df.iterrows():
            u = int(row['user_id']) - 1
            target_item = int(row['item_id']) - 1

            negatives = list(all_items - {target_item})
            np.random.seed(u)
            sampled_negatives = np.random.choice(negatives, 99, replace=False).tolist()
            candidates = [target_item] + sampled_negatives

            u_tensor = torch.tensor([u] * 100, dtype=torch.long).to(device)
            i_tensor = torch.tensor(candidates, dtype=torch.long).to(device)

            scores = model(u_tensor, i_tensor).squeeze().cpu().numpy()
            rank = np.argsort(-scores)
            top_k = [candidates[r] for r in rank[:k]]

            if target_item in top_k:
                hits.append(1.0)
                idx = top_k.index(target_item)
                ndcgs.append(1.0 / np.log2(idx + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)

    return np.mean(hits), np.mean(ndcgs)

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, test_df, num_users, num_items = load_data()
    print(f"Users: {num_users} | Items: {num_items} | Train: {len(train_df)} | Test: {len(test_df)}")

    model = RecMindAgent(num_users=num_users, num_items=num_items).to(device)
    train_loader = DataLoader(RecDataset(train_df), batch_size=256, shuffle=True)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Starting training...")
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for u, i, r in train_loader:
            u, i, r = u.to(device), i.to(device), r.to(device)
            optimizer.zero_grad()
            preds = model(u, i).squeeze()
            loss = criterion(preds, r)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(r)

        avg_loss = total_loss / len(train_df)
        hit, ndcg = evaluate(model, test_df, num_items, device, k=10)
        print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Hit@10: {hit:.4f} | NDCG@10: {ndcg:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/recmind_model.pt")
    print("Model checkpoint saved to checkpoints/recmind_model.pt")

if __name__ == '__main__':
    run()
