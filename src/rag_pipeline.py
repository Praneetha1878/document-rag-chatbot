from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm import LLM


class RAGPipeline:

    def __init__(self):

        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore()
        self.llm = LLM()

        self.retriever = None

        # Conversation memory
        self.chat_history = []

        # Try loading existing FAISS index
        if self.vector_store.load():

            self.retriever = Retriever(
                self.embedding_model,
                self.vector_store
            )

    # -------------------------
    # Build Vector Database
    # -------------------------

    def process_documents(self, uploaded_files):

        self.vector_store = VectorStore()

        all_chunks = []

        for file in uploaded_files:

            document = self.loader.load(file)

            chunks = self.splitter.split(document)

            all_chunks.extend(chunks)

        embeddings = self.embedding_model.encode(
            all_chunks
        )

        self.vector_store.build(
            embeddings=embeddings,
            chunks=all_chunks
        )

        self.vector_store.save()

        self.retriever = Retriever(
            self.embedding_model,
            self.vector_store
        )

        # Required for hybrid retrieval
        self.retriever.set_chunks(
            all_chunks
        )

        # Clear old conversation when new documents
        # are processed
        self.chat_history = []

    # -------------------------
    # Answer Question
    # -------------------------

    def ask(self, question):

        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            question
        )

        # Generate answer using:
        # retrieved context + conversation history
        answer, critique = self.llm.generate(
            question,
            retrieved_chunks,
            self.chat_history
        )

        # Save conversation
        self.chat_history.append(
            {
                "question": question,
                "answer": answer
            }
        )

        # Keep only recent conversations
        self.chat_history = self.chat_history[-5:]

        # -------------------------
        # Retrieval Quality
        # -------------------------

        if retrieved_chunks:

            scores = [
                chunk.get(
                    "hybrid_score",
                    0
                )
                for chunk in retrieved_chunks
            ]

            average_score = sum(scores) / len(scores)

            if average_score >= 0.4:
                retrieval_quality = "High"

            elif average_score >= 0.2:
                retrieval_quality = "Medium"

            else:
                retrieval_quality = "Low"

        else:

            retrieval_quality = "Low"

        return (
            answer,
            retrieved_chunks,
            retrieval_quality,
            critique
        )