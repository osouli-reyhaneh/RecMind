import numpy as np

class RecMindTools:
    def __init__(self, item_embeddings):
        self.item_embeddings = item_embeddings

    def retrieve_candidates(self, query_vec, top_k=50):
        scores = np.dot(self.item_embeddings, query_vec)
        top_indices = np.argsort(-scores)[:top_k]
        return top_indices
