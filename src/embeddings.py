from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingModel:
    """
    Generates TF-IDF vectors instead of neural embeddings.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")

    def encode(self, chunks):
        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.vectorizer.fit_transform(texts)

        return embeddings.toarray()

    def encode_query(self, query):
        return self.vectorizer.transform([query]).toarray()