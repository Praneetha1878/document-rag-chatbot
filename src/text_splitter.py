from config import CHUNK_SIZE, CHUNK_OVERLAP


class TextSplitter:
    """
    Simple overlapping text splitter.
    """

    def __init__(
        self,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document):

        text = document["text"].strip()

        chunks = []
        start = 0
        chunk_id = 0

        while start < len(text):

            end = min(
                start + self.chunk_size,
                len(text)
            )

            # Avoid cutting words
            if end < len(text):

                while (
                    end > start
                    and text[end] not in [" ", "\n"]
                ):
                    end -= 1

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "id": chunk_id,
                    "filename": document["filename"],
                    "text": chunk_text
                })

                chunk_id += 1

            if end >= len(text):
                break

            start = max(
                end - self.chunk_overlap,
                start + 1
            )

        return chunks