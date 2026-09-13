"""
FAISS Vector Database Indexer and Cross-Modal Retrieval Engine.
Provides fast similarity search across optical and SAR embeddings.
Includes a native PyTorch/NumPy fallback if FAISS is not installed.
"""

import numpy as np
import torch

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class VectorStore:
    """
    Vector Database Store supporting FAISS IndexFlatIP (Cosine Similarity)
    with PyTorch / NumPy inner-product fallback.
    """
    def __init__(self, dimension=512, use_faiss=True, collection_name="default"):
        self.dimension = dimension
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.collection_name = collection_name
        self.vectors = []
        self.metadata = []

        if self.use_faiss:
            # IndexFlatIP calculates inner product, which equals cosine similarity for L2-normalized vectors
            self.index = faiss.IndexFlatIP(dimension)
            print(f"Initialized FAISS IndexFlatIP vector database (Collection: '{self.collection_name}').")
        else:
            self.index = None
            if not FAISS_AVAILABLE:
                print(f"FAISS not installed. Using PyTorch/NumPy vector search engine fallback (Collection: '{self.collection_name}').")
            else:
                print(f"Using PyTorch/NumPy vector search engine (Collection: '{self.collection_name}').")

    def add_vectors(self, vectors, metadata=None):
        """
        Add embedding vectors to the index.
        vectors: numpy array or torch.Tensor of shape (N, dimension)
        metadata: list of length N containing identifier dicts or image paths
        """
        if isinstance(vectors, torch.Tensor):
            vectors = vectors.detach().cpu().numpy()
            
        vectors = vectors.astype(np.float32)

        # Ensure vectors are normalized
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        if self.use_faiss:
            self.index.add(vectors)
        
        self.vectors.append(vectors)

        if metadata is not None:
            self.metadata.extend(metadata)
        else:
            start_id = len(self.metadata)
            self.metadata.extend([{"id": start_id + i} for i in range(len(vectors))])

    def finalize(self):
        """Concatenate all internal vector lists if using non-FAISS fallback."""
        if len(self.vectors) > 0 and isinstance(self.vectors, list):
            self.vectors = np.vstack(self.vectors)

    def search(self, query_vector, top_k=5):
        """
        Search Top-K most similar vectors for a query vector.
        query_vector: numpy array or torch.Tensor of shape (1, dimension) or (dimension,)
        Returns: distances (similarities), indices, metadata
        """
        if isinstance(query_vector, torch.Tensor):
            query_vector = query_vector.detach().cpu().numpy()

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
            
        query_vector = query_vector.astype(np.float32)
        norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            query_vector = query_vector / norm

        if self.use_faiss:
            distances, indices = self.index.search(query_vector, top_k)
        else:
            self.finalize()
            if isinstance(self.vectors, list) or len(self.vectors) == 0:
                return [], [], []
            similarities = np.dot(query_vector, self.vectors.T)[0]  # (N,)
            top_k_indices = np.argsort(similarities)[::-1][:top_k]
            top_k_distances = similarities[top_k_indices]
            distances = np.array([top_k_distances])
            indices = np.array([top_k_indices])

        retrieved_metadata = []
        for idx in indices[0]:
            if 0 <= idx < len(self.metadata):
                retrieved_metadata.append(self.metadata[idx])
            else:
                retrieved_metadata.append(None)

        return distances[0], indices[0], retrieved_metadata

    @staticmethod
    def evaluate_retrieval(query_embeddings, database_embeddings, k_list=(1, 5, 10)):
        """
        Compute standard retrieval evaluation metrics:
        Recall@K (R@1, R@5, R@10) and Mean Reciprocal Rank (MRR).
        Assumes query i matches database i (paired dataset).
        
        query_embeddings: (N, D)
        database_embeddings: (N, D)
        """
        if isinstance(query_embeddings, torch.Tensor):
            query_embeddings = query_embeddings.detach().cpu().numpy()
        if isinstance(database_embeddings, torch.Tensor):
            database_embeddings = database_embeddings.detach().cpu().numpy()

        sim_matrix = np.dot(query_embeddings, database_embeddings.T)  # (N, N)
        N = sim_matrix.shape[0]
        
        # Rank of ground truth pair i in row i
        ranks = []
        reciprocal_ranks = []
        recalls = {f"R@{k}": 0.0 for k in k_list}

        for i in range(N):
            sorted_indices = np.argsort(sim_matrix[i])[::-1]
            rank = np.where(sorted_indices == i)[0][0] + 1  # 1-indexed rank
            ranks.append(rank)
            reciprocal_ranks.append(1.0 / rank)

            for k in k_list:
                if rank <= k:
                    recalls[f"R@{k}"] += 1.0

        metrics = {f"R@{k}": recalls[f"R@{k}"] / N for k in k_list}
        metrics["MRR"] = float(np.mean(reciprocal_ranks))
        return metrics
