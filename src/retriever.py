from sklearn.feature_extraction.text import TfidfVectorizer


class Retriever:
    """
    Hybrid Retriever.

    Combines:
    1. Vector similarity
    2. TF-IDF similarity
    3. Exact query-word matching
    4. Section-aware boosting
    """

    def __init__(self, embedding_model, vector_store):

        self.embedding_model = embedding_model
        self.vector_store = vector_store

        self.keyword_vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.chunks = []
        self.keyword_matrix = None

    # --------------------------------------------------
    # Set document chunks
    # --------------------------------------------------

    def set_chunks(self, chunks):

        self.chunks = chunks

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        if texts:

            self.keyword_matrix = (
                self.keyword_vectorizer.fit_transform(texts)
            )

        else:

            self.keyword_matrix = None

    # --------------------------------------------------
    # Retrieve
    # --------------------------------------------------

    def retrieve(self, query, top_k=3):

        if not self.chunks:
            return []

        # --------------------------------------------------
        # 1. Vector retrieval
        # --------------------------------------------------

        query_embedding = (
            self.embedding_model.encode_query(query)[0]
        )

        vector_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        # --------------------------------------------------
        # 2. Vector similarities
        # --------------------------------------------------

        vector_scores = {}

        for result in vector_results:

            chunk_id = result.get("id")

            if chunk_id is not None:

                distance = result.get(
                    "distance",
                    2.0
                )

                similarity = 1 / (
                    1 + distance
                )

                vector_scores[chunk_id] = similarity

        # --------------------------------------------------
        # 3. TF-IDF
        # --------------------------------------------------

        if self.keyword_matrix is None:
            return [
                result.get("chunk", result)
                for result in vector_results
            ]

        query_vector = (
            self.keyword_vectorizer.transform(
                [query]
            )
        )

        keyword_scores = (
            self.keyword_matrix @ query_vector.T
        ).toarray().flatten()

        # --------------------------------------------------
        # 4. Query words
        # --------------------------------------------------

        query_words = set(
            query.lower().split()
        )

        query_words = {
            word.strip(
                ".,?!:;()[]{}\"'"
            )
            for word in query_words
        }

        query_words = {
            word
            for word in query_words
            if len(word) > 2
        }

        # --------------------------------------------------
        # 5. Calculate scores
        # --------------------------------------------------

        results = []

        for index, chunk in enumerate(self.chunks):

            text = chunk["text"].lower()

            # TF-IDF score
            keyword_score = float(
                keyword_scores[index]
            )

            # Exact matching
            matched_words = sum(
                1
                for word in query_words
                if word in text
            )

            if query_words:

                keyword_match_ratio = (
                    matched_words
                    / len(query_words)
                )

            else:

                keyword_match_ratio = 0.0

            # Vector similarity
            vector_similarity = (
                vector_scores.get(
                    chunk.get("id"),
                    0.0
                )
            )

            # --------------------------------------------------
            # Section-aware boost
            # --------------------------------------------------

            section_boost = 0.0

            query_lower = query.lower()

            # Projects
            if (
                "project" in query_lower
                or "projects" in query_lower
            ):

                if (
                    "projects" in text
                    or "project" in text
                ):
                    section_boost = 1.0

            # Certifications
            elif "certification" in query_lower:

                if "certification" in text:
                    section_boost = 1.0

            # Education
            elif "education" in query_lower:

                if "education" in text:
                    section_boost = 1.0

            # Skills
            elif (
                "skill" in query_lower
                or "skills" in query_lower
            ):

                if (
                    "technical skills" in text
                    or "skills" in text
                ):
                    section_boost = 1.0

            # --------------------------------------------------
            # Hybrid score
            # --------------------------------------------------

            hybrid_score = (
                0.45 * vector_similarity
                +
                0.25 * keyword_score
                +
                0.10 * keyword_match_ratio
                +
                0.20 * section_boost
            )

            results.append({

                "chunk": chunk,

                "hybrid_score":
                    hybrid_score,

                "vector_similarity":
                    vector_similarity,

                "keyword_score":
                    keyword_score,

                "keyword_match_ratio":
                    keyword_match_ratio,

                "section_boost":
                    section_boost
            })

        # --------------------------------------------------
        # 6. Sort
        # --------------------------------------------------

        results.sort(
            key=lambda x: x["hybrid_score"],
            reverse=True
        )

        # --------------------------------------------------
        # 7. Return top chunks
        # --------------------------------------------------

        final_results = []

        for result in results[:top_k]:

            chunk = result["chunk"]

            chunk["hybrid_score"] = round(
                result["hybrid_score"],
                4
            )

            chunk["distance"] = round(
                1 / max(
                    result["vector_similarity"],
                    0.0001
                ) - 1,
                4
            )

            final_results.append(chunk)

        return final_results