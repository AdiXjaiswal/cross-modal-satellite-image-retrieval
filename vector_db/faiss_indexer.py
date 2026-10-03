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

    Metadata is not stored inline. Instead, an ordered list of patch identifiers
    (patch_ids) is maintained that maps each FAISS position back to a row in the
    project's metadata.csv. This avoids redundant JSON blobs and keeps all patch
    metadata in a single authoritative source (metadata.csv).
    """
    def __init__(self, dimension=512, use_faiss=True, collection_name="default"):
        self.dimension = dimension
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.collection_name = collection_name
        self.vectors = []
        # Ordered list of patch identifiers in FAISS insertion order.
        # index_order[i] is the patch_id of the vector stored at FAISS position i.
        # Use these values to look up rows in metadata.csv after a search.
        self.index_order = []
        self.metadata_csv_path = None  # set by load_collection if stored in config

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

    def add_vectors(self, vectors, patch_ids=None):
        """
        Add embedding vectors to the index.
        vectors:   numpy array or torch.Tensor of shape (N, dimension)
        patch_ids: list of N patch identifier values (strings or ints) corresponding
                   to patch_id entries in the project's metadata.csv.
                   If None, sequential integers starting from the current count are used.
        """
        if isinstance(vectors, torch.Tensor):
            vectors = vectors.detach().cpu().numpy()

        vectors = vectors.astype(np.float32)

        # Ensure vectors are L2-normalized (dot product == cosine similarity)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        if self.use_faiss:
            self.index.add(vectors)

        self.vectors.append(vectors)

        if patch_ids is not None:
            if len(patch_ids) != len(vectors):
                raise ValueError(
                    f"patch_ids length ({len(patch_ids)}) must match vectors length ({len(vectors)})."
                )
            self.index_order.extend(patch_ids)
        else:
            start = len(self.index_order)
            self.index_order.extend(range(start, start + len(vectors)))

    def finalize(self):
        """Concatenate all internal vector lists if using non-FAISS fallback."""
        if len(self.vectors) > 0 and isinstance(self.vectors, list):
            self.vectors = np.vstack(self.vectors)

    def search(self, query_vector, top_k=5):
        """
        Search Top-K most similar vectors for a query vector.
        query_vector: numpy array or torch.Tensor of shape (1, dimension) or (dimension,)

        Returns:
            distances: cosine similarity scores for the top-K results
            indices:   FAISS positions of the top-K results
            patch_ids: list of patch identifiers from index_order for the top-K results.
                       Pass these to lookup() or use directly to query metadata.csv.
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

        retrieved_ids = []
        for idx in indices[0]:
            if 0 <= idx < len(self.index_order):
                retrieved_ids.append(self.index_order[idx])
            else:
                retrieved_ids.append(None)

        return distances[0], indices[0], retrieved_ids

    def lookup(self, patch_ids, metadata_csv_path=None):
        """
        Look up full metadata rows from metadata.csv for a list of patch_ids.
        metadata_csv_path: path to metadata.csv. Falls back to self.metadata_csv_path
                           (set automatically by load_collection) if not provided.
        Returns a pandas DataFrame with one row per matched patch_id, preserving order.
        """
        import pandas as pd
        csv_path = metadata_csv_path or self.metadata_csv_path
        if csv_path is None:
            raise ValueError(
                "No metadata_csv_path provided. Pass it explicitly or load a collection "
                "that was saved with metadata_csv_path set."
            )
        df = pd.read_csv(csv_path)
        return df[df["patch_id"].isin(patch_ids)].set_index("patch_id").loc[patch_ids].reset_index()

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

    def save_collection(self, save_dir, metadata_csv_path=None):
        """
        Persist vector index and configuration to disk.
        save_dir:          directory path, e.g. "vector_db/collections/testing_1"
        metadata_csv_path: path to the project's metadata.csv used to build this collection.
                           Stored in config.json so load_collection() can surface it later.

        Collection layout on disk:
            config.json   — collection metadata, metadata_csv_path, and index_order
                            (the ordered list of patch_ids that maps FAISS positions to CSV rows)
            index.faiss   — FAISS binary index (if FAISS is enabled)
            vectors.npy   — NumPy vector matrix (for fallback / direct access)
        """
        import os
        import json

        os.makedirs(save_dir, exist_ok=True)
        self.finalize()

        count = (
            self.index.ntotal
            if (self.use_faiss and self.index is not None)
            else (len(self.vectors) if isinstance(self.vectors, np.ndarray) else 0)
        )

        config = {
            "collection_name": self.collection_name,
            "dimension": self.dimension,
            "use_faiss": self.use_faiss,
            "count": count,
            "metadata_csv_path": metadata_csv_path,
            "index_order": self.index_order,  # maps FAISS position i -> patch_id
        }
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        # Save FAISS index
        if self.use_faiss and self.index is not None:
            index_path = os.path.join(save_dir, "index.faiss")
            faiss.write_index(self.index, index_path)

        # Save NumPy vector matrix (for fallback or direct access)
        if isinstance(self.vectors, np.ndarray) and len(self.vectors) > 0:
            np_path = os.path.join(save_dir, "vectors.npy")
            np.save(np_path, self.vectors)

        print(f"Collection '{self.collection_name}' successfully saved ({count} vectors) to '{save_dir}'.")

    @classmethod
    def load_collection(cls, load_dir):
        """
        Load a saved vector collection from disk.
        load_dir: directory path, e.g. "vector_db/collections/testing_1"
        """
        import os
        import json

        config_path = os.path.join(load_dir, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"No config.json found in '{load_dir}'. Cannot load collection.")

        with open(config_path, "r") as f:
            config = json.load(f)

        instance = cls(
            dimension=config.get("dimension", 512),
            use_faiss=config.get("use_faiss", True),
            collection_name=config.get("collection_name", "default"),
        )

        # Restore the FAISS-position -> patch_id mapping and CSV reference
        instance.index_order = config.get("index_order", [])
        instance.metadata_csv_path = config.get("metadata_csv_path")

        index_path = os.path.join(load_dir, "index.faiss")
        np_path = os.path.join(load_dir, "vectors.npy")

        if instance.use_faiss and os.path.exists(index_path):
            instance.index = faiss.read_index(index_path)
            print(f"Loaded FAISS index with {instance.index.ntotal} vectors from '{index_path}'.")

        if os.path.exists(np_path):
            instance.vectors = np.load(np_path)

        return instance

    @staticmethod
    def exists(collection_dir):
        """Check if a saved collection directory exists with a valid config.json."""
        import os
        config_path = os.path.join(collection_dir, "config.json")
        return os.path.exists(config_path)
