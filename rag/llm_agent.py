# import os
# from google import genai
# from dotenv import load_dotenv
# from typing import List

# load_dotenv()

# class RAGAgent:
#     """
#     RAG agent that uses Google Gemini LLM for querying and analysis.
#     Uses the modern google-genai SDK for API calls.
#     """

#     def __init__(self, vector_store, model: str | None = None):
#         self.vs = vector_store
        
#         # 1. Define model_name FIRST to avoid AttributeError
#         self.model_id = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        
#         # 2. Initialize the modern GenAI Client
#         api_key = os.getenv("GEMINI_API_KEY")
#         if not api_key:
#             raise RuntimeError("GEMINI_API_KEY not found in .env file.")
            
#         try:
#             self.client = genai.Client(api_key=api_key)
#         except Exception as e:
#             raise RuntimeError(f"Failed to initialize Gemini Client: {e}")

#     def _retrieve_docs(self, query: str, k: int = 3) -> List[str]:
#         """Retrieves relevant context from the vector store."""
#         docs = self.vs.similarity_search(query, k=k) or []
#         parts: List[str] = []
#         for d in docs:
#             # Handle LangChain Document objects or raw strings
#             content = getattr(d, "page_content", str(d))
#             parts.append(content)
#         return parts

#     def ingest_texts(self, texts: List[str]):
#         """Adds new reference texts to the vector store."""
#         self.vs.add_texts(texts)

#     def query(self, question: str) -> str:
#         """Standard RAG query: Retrieve context -> Build prompt -> Generate answer."""
#         context_parts = self._retrieve_docs(question)
        
#         if context_parts:
#             context = "\n\n".join(context_parts)
#             prompt = (
#                 "Use the context below to answer the question accurately. "
#                 "If the context is insufficient, state that you don't have enough information.\n\n"
#                 f"Context:\n{context}\n\n"
#                 f"Question: {question}\n\n"
#                 "Answer succinctly:"
#             )
#         else:
#             prompt = f"Answer the following question succinctly:\n\nQuestion: {question}"

#         try:
#             # Using the modern generate_content method
#             response = self.client.models.generate_content(
#                 model=self.model_id,
#                 contents=prompt
#             )
#             return response.text.strip()
#         except Exception as e:
#             return f"Error during Gemini query: {str(e)}"

#     def analyze_audio(self, transcript: str) -> str:
#         """Specific fraud analysis flow for call transcripts."""
#         if not transcript:
#             return "No transcript provided for analysis."
            
#         q = (
#             "You are an expert fraud analyst. Based on the transcript below, "
#             "determine if this is likely a credit-card fraud call.\n\n"
#             "Provide a clear verdict (YES/NO) and list 2-3 concise supporting reasons "
#             "based on the conversation tone and requests made.\n\n"
#             f"Transcript:\n{transcript}"
#         )
#         return self.query(q)



# import os
# from google import genai
# from dotenv import load_dotenv
# from typing import List
# from collections import deque

# load_dotenv()

# class RAGAgent:
#     def __init__(self, vector_store, model: str | None = None, window_size: int = 5):
#         self.vs = vector_store
#         self.model_id = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        
#         # SLIDING WINDOW: Maintain last N sentences in a thread-safe buffer
#         self.transcript_window = deque(maxlen=window_size)
        
#         api_key = os.getenv("GEMINI_API_KEY")
#         if not api_key:
#             raise RuntimeError("GEMINI_API_KEY not found in .env file.")
#         self.client = genai.Client(api_key=api_key)

#     def ingest_texts(self, texts: List[str]):
#         """Adds text to both the vector store (long-term) and sliding window (short-term)."""
#         self.vs.add_texts(texts)
#         for text in texts:
#             self.transcript_window.append(text)

#     def analyze_audio(self, current_sentence: str) -> str:
#         """Analyzes the current sentence within the context of the sliding window."""
#         if not current_sentence:
#             return "No transcript provided."

#         # Prepare the sliding window context as a single string
#         context_window = "\n".join(list(self.transcript_window))
        
#         # Retrieve highly relevant historical facts from Vector Store (RAG)
#         additional_context = "\n".join(self.vs.similarity_search(current_sentence, k=2))

#         prompt = (
#             "You are an expert fraud analyst monitoring a live call. "
#             "Analyze the conversation context and the latest sentence for credit card fraud indicators.\n\n"
#             f"--- RELEVANT HISTORY (RAG) ---\n{additional_context}\n\n"
#             f"--- RECENT CONVERSATION (Sliding Window) ---\n{context_window}\n\n"
#             f"--- LATEST SENTENCE ---\n{current_sentence}\n\n"
#             "Provide a verdict (YES/NO) "
#             "if the verdict is YES, issue a warning in Bold of potential fraud detected with a list of 2-3 concise reasons based on tone and requests made."
#             "if the verdict is No, respond with just No"
#         )

#         try:
#             response = self.client.models.generate_content(
#                 model=self.model_id,
#                 contents=prompt
#             )
#             return response.text.strip()
#         except Exception as e:
#             return f"Error: {str(e)}"




    






import os
import datetime
from google import genai
from google.genai import types
from dotenv import load_dotenv
from typing import List, Optional

load_dotenv()

class RAGAgent:
    """
    Hybrid RAG agent that uses standard history for short calls and 
    automatically switches to explicit context caching for long sessions.
    """

    def __init__(self, model: str | None = None):
        self.model_id = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        
        # Initialize Google GenAI Client
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in .env file.")
        self.client = genai.Client(api_key=api_key)

        # Session tracking
        self.full_history: List[str] = []
        self.cache_name: Optional[str] = None
        self.estimated_token_count = 0
        self.CACHE_THRESHOLD = 2048  # Minimum tokens required for explicit caching

    def _manage_explicit_cache(self):
        """
        Creates an explicit context cache if the session history exceeds the 2048 token limit.
        """
        # Minimum input token count for context caching is 2,048
        if self.estimated_token_count > self.CACHE_THRESHOLD and not self.cache_name:
            print(f"[System] Session exceeded {self.CACHE_THRESHOLD} tokens. Creating explicit cache...")
            
            history_blob = "\n".join(self.full_history)
            
            try:
                # Create a context cache object
                cache = self.client.caches.create(
                    model=self.model_id,
                    config=types.CreateCachedContentConfig(
                        display_name="fraud_analysis_session",
                        system_instruction=(
                            "You are a Senior Credit Card Fraud Investigator. Your goal is to protect "
                            "cardholders by identifying social engineering tactics, unauthorized "
                            "transaction requests, and phishing attempts in real-time call transcripts."
                        ),
                        contents=[history_blob],
                        ttl="3600s" # Default TTL is 60 minutes
                    )
                )
                self.cache_name = cache.name
            except Exception as e:
                print(f"[Cache Error] Failed to create explicit cache: {e}")

    def analyze_audio(self, transcript: str) -> str:
        """Analyzes a new transcript segment using the best available memory method."""
        if not transcript:
            return "No transcript provided."

        # Update session data
        self.full_history.append(f"User: {transcript}")
        self.estimated_token_count += len(transcript) // 4 # Rough token estimate

        # Check if we should move to explicit caching
        self._manage_explicit_cache()

        # Current Request Prompt
        user_prompt = (
            "Analyze the latest transcript segment below for credit card fraud indicators. "
            "Look for urgency, social engineering, or requests for sensitive data.\n\n"
            f"New Transcript Segment: {transcript}\n\n"
            "INSTRUCTIONS:\n"
            "- If fraud is detected, respond with: **POTENTIAL FRAUD DETECTED** followed by 2-3 concise reasons.\n"
            "- If no fraud is detected, respond with exactly: No"
        )

        try:
            if self.cache_name:
                # Use explicit cache by name in GenerateContentConfig
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        cached_content=self.cache_name
                    )
                )
            else:
                # Use full history for shorter calls
                full_prompt = f"Full Session History:\n" + "\n".join(self.full_history) + f"\n\n{user_prompt}"
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=full_prompt
                )
            
            # Metadata allows us to see cached token count
            if response.usage_metadata.cached_content_token_count:
                print(f"[Cache Hit] Saved {response.usage_metadata.cached_content_token_count} tokens.")

            return response.text.strip()
        except Exception as e:
            return f"Error: {str(e)}"

    def cleanup(self):
        """Manually delete the cache when the call ends to save on storage costs."""
        if self.cache_name:
            try:
                self.client.caches.delete(name=self.cache_name) #
                self.cache_name = None
            except Exception as e:
                print(f"[Cleanup Error] Failed to delete cache: {e}")