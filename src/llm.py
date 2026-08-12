from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME


class LLM:

    def __init__(self):

        self.client = Groq(
            api_key=GROQ_API_KEY
        )

    def generate(
        self,
        query,
        retrieved_chunks,
        chat_history=None
    ):

        if chat_history is None:
            chat_history = []

        # -----------------------------
        # Retrieved Context
        # -----------------------------

        context = "\n\n".join(
            [
                chunk["text"]
                for chunk in retrieved_chunks
            ]
        )

        # -----------------------------
        # Conversation Memory
        # -----------------------------

        history_text = ""

        if chat_history:

            history_text = "\n\n".join(
                [
                    f"Previous Question: {item['question']}\n"
                    f"Previous Answer: {item['answer']}"
                    for item in chat_history
                ]
            )

        else:

            history_text = "No previous conversation."

        # -----------------------------
        # Main Prompt
        # -----------------------------

        prompt = f"""
You are an intelligent document assistant.

Answer ONLY using the uploaded document
context.

You also have access to previous conversation
turns so that you can understand follow-up
questions.

Rules:

1. Use only information from the provided context.
2. Use conversation history only to understand
   references and follow-up questions.
3. Do not introduce outside knowledge.
4. Combine information from multiple chunks when
   necessary.
5. If the answer is not present in the documents,
   reply exactly:

I couldn't find that information in the uploaded documents.

Previous Conversation:
{history_text}

Document Context:
{context}

Current Question:
{query}

Answer:
"""

        # -----------------------------
        # Generate Answer
        # -----------------------------

        try:

            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0
            )

            answer = (
                response
                .choices[0]
                .message
                .content
            )

        except Exception as e:

            print("GROQ ERROR:", e)

            raise

        # -----------------------------
        # Critic
        # -----------------------------

        critic_prompt = f"""
You are an AI critic evaluating a document
question-answering system.

Question:
{query}

Context:
{context}

Generated Answer:
{answer}

Determine whether the answer is fully supported
by the provided context.

Return:

PASS Reason: <short explanation>

or

FAIL Reason: <short explanation>
"""

        try:

            critic_response = (
                self.client
                .chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": critic_prompt
                        }
                    ],
                    temperature=0
                )
            )

            critique = (
                critic_response
                .choices[0]
                .message
                .content
            )

        except Exception as e:

            print("CRITIC ERROR:", e)

            critique = (
                "Critic unavailable."
            )

        return answer, critique