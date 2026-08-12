import faiss
import numpy as np
import pickle
import os


class VectorStore:

    def __init__(self):

        self.index = None
        self.chunks = []

    # -------------------------
    # Build Index
    # -------------------------

    def build(self, embeddings, chunks):

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)

        self.index.add(
            np.array(embeddings).astype("float32")
        )

        self.chunks = chunks

    # -------------------------
    # Search
    # -------------------------

    def search(self, query_embedding, top_k=3):

        distances, indices = self.index.search(
            np.array([query_embedding]).astype("float32"),
            top_k
        )

        results = []

        for distance, idx in zip(distances[0], indices[0]):

            if idx == -1:
                continue

            chunk = self.chunks[idx].copy()
            chunk["distance"] = float(distance)

            results.append(chunk)

        return results

    # -------------------------
    # Save Index
    # -------------------------

    def save(self, folder="vector_db"):

        os.makedirs(folder, exist_ok=True)

        faiss.write_index(
            self.index,
            os.path.join(folder, "index.faiss")
        )

        with open(
            os.path.join(folder, "chunks.pkl"),
            "wb"
        ) as f:

            pickle.dump(self.chunks, f)

    # -------------------------
    # Load Index
    # -------------------------

    def load(self, folder="vector_db"):

        index_path = os.path.join(folder, "index.faiss")
        chunk_path = os.path.join(folder, "chunks.pkl")

        if not os.path.exists(index_path):
            return False

        self.index = faiss.read_index(index_path)

        with open(chunk_path, "rb") as f:
            self.chunks = pickle.load(f)

        return True