import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfInspiringPlanner(nn.Module):
    def __init__(self, embed_dim):
        super(SelfInspiringPlanner, self).__init__()
        self.plan_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, state_rep):
        return self.plan_net(state_rep)

class RecMindAgent(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super(RecMindAgent, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.user_embed = nn.Embedding(num_users + 1, embed_dim)
        self.item_embed = nn.Embedding(num_items + 1, embed_dim)
        self.planner = SelfInspiringPlanner(embed_dim)
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user_ids, item_ids):
        u_emb = self.user_embed(user_ids)
        i_emb = self.item_embed(item_ids)
        planned = self.planner(u_emb)
        combined = torch.cat([planned, i_emb], dim=-1)
        return self.scorer(combined).squeeze(-1)

    def explain(self, user_id, item_id, score, rank):
        return f'[RecMind Explanation] Rank {rank}: Item {item_id} recommended to User {user_id} with score {score:.4f} via Self-Inspiring trajectory.'
