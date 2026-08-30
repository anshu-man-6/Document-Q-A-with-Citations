import os
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pypdf import PdfReader
import torch
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

@dataclass
class DocumentChunk:
    doc_id: str
    chunk_id: int
    text: str
    page_number: int
    metadata: Dict

class PDFCorpusLoader:
    @staticmethod
    def load_pdf_directory(dir_path: str) -> List[Tuple[str, int, str]]:
        """Extracts text per page from all PDFs in directory: List of (doc_id, page_num, text)"""
        pages_corpus = []
        for file in sorted(os.listdir(dir_path)):
            if file.lower().endswith(".pdf"):
                path = os.path.join(dir_path, file)
                try:
                    reader = PdfReader(path)
                    for page_idx, page in enumerate(reader.pages):
                        text = page.extract_text() or ""
                        clean_text = re.sub(r'\s+', ' ', text).strip()
                        if clean_text:
                            pages_corpus.append((file, page_idx + 1, clean_text))
                except Exception as e:
                    print(f"Error loading {file}: {e}")
        return pages_corpus

class ChunkingStrategy:
    @staticmethod
    def fixed_sliding_window(pages_data: List[Tuple[str, int, str]], chunk_size: int = 350, overlap: int = 50) -> List[DocumentChunk]:
        """Strategy 1: Fixed character/word count sliding window."""
        chunks = []
        chunk_counter = 0
        for doc_id, page_num, text in pages_data:
            words = text.split()
            step = chunk_size - overlap
            for i in range(0, len(words), step):
                chunk_words = words[i:i + chunk_size]
                if not chunk_words:
                    continue
                chunk_str = " ".join(chunk_words)
                chunks.append(DocumentChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_counter,
                    text=chunk_str,
                    page_number=page_num,
                    metadata={"strategy": "fixed_sliding_window", "word_count": len(chunk_words)}
                ))
                chunk_counter += 1
        return chunks

    @staticmethod
    def recursive_semantic_chunks(pages_data: List[Tuple[str, int, str]], max_chunk_size: int = 350) -> List[DocumentChunk]:
        """Strategy 2: Paragraph/Sentence-boundary aware structural chunking."""
        chunks = []
        chunk_counter = 0
        for doc_id, page_num, text in pages_data:
            paragraphs = re.split(r'(?<=[.!?])\s+', text)
            current_chunk = []
            current_len = 0
            
            for para in paragraphs:
                para_words = para.split()
                if not para_words:
                    continue
                if current_len + len(para_words) <= max_chunk_size:
                    current_chunk.extend(para_words)
                    current_len += len(para_words)
                else:
                    if current_chunk:
                        chunks.append(DocumentChunk(
                            doc_id=doc_id,
                            chunk_id=chunk_counter,
                            text=" ".join(current_chunk),
                            page_number=page_num,
                            metadata={"strategy": "recursive_structural", "word_count": current_len}
                        ))
                        chunk_counter += 1
                    current_chunk = para_words
                    current_len = len(para_words)
                    
            if current_chunk:
                chunks.append(DocumentChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_counter,
                    text=" ".join(current_chunk),
                    page_number=page_num,
                    metadata={"strategy": "recursive_structural", "word_count": current_len}
                ))
                chunk_counter += 1
        return chunks

class VectorIndex:
    def __init__(self, embed_model_name: str = "BAAI/bge-small-en-v1.5"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(embed_model_name, device=self.device)
        self.index = None
        self.chunks: List[DocumentChunk] = []

    def build(self, chunks: List[DocumentChunk]):
        self.chunks = chunks
        texts = [f"passage: {c.text}" for c in chunks]
        embeddings = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Cosine similarity on normalized vectors
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3, similarity_threshold: float = 0.68) -> List[Tuple[DocumentChunk, float]]:
        if self.index is None or not self.chunks:
            return []
        query_emb = self.embedder.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(query_emb, top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1 and score >= similarity_threshold:
                results.append((self.chunks[idx], float(score)))
        return results

def clean_and_format_latex(text: str) -> str:
    """Sanitizes raw model outputs: fixes bad bracket LaTeX and cleans conversational filler."""
    # Remove boilerplate conversational meta-talk
    text = re.sub(
        r'(?:This result is stated explicitly in|As stated in|According to)\s+\[?Source\s*\d+\]?.*?(?:\.|\n|$)', 
        '', 
        text, 
        flags=re.IGNORECASE
    ).strip()

    # Convert display brackets \[ ... \] or standard brackets [ math ] to $$ math $$
    text = re.sub(r'\\\[(.*?)\\\]', r'$$\1$$', text, flags=re.DOTALL)
    text = re.sub(r'(?:\n|^)\[\s*([A-Za-z0-9_\^\+\-\=\\\{\}\s\,\\frac\\]+)\s*\](?:\n|$)', r'\n$$\1$$\n', text)

    # Convert inline math \( ... \) or ( math ) to $ math $
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)
    text = re.sub(r'\(\s*([A-Za-z_\\][A-Za-z0-9_\^\+\-\=\\\{\}\s\,\.\(\)]+)\s*\)', r'$\1$', text)

    # Clean double newlines and trim
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text

class CitationQASystem:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=300,
            temperature=0.1,
            do_sample=False
        )

    def answer_query(self, query: str, index: VectorIndex, top_k: int = 3, threshold: float = 0.45) -> Dict:
        retrieved_docs = index.search(query, top_k=top_k, similarity_threshold=threshold)
        
        # Trigger explicit refusal if no chunk clears the confidence barrier
        if not retrieved_docs:
            return {
                "answer": "I don't know. The provided document corpus does not contain sufficient relevant passages to answer this question.",
                "citations": []
            }

        # Build numbered context passages
        context_parts = []
        citations_metadata = []
        for i, (chunk, score) in enumerate(retrieved_docs, start=1):
            ref_tag = f"[Source {i}]"
            context_parts.append(f"{ref_tag} (Doc: {chunk.doc_id}, Page: {chunk.page_number}):\n\"{chunk.text}\"")
            citations_metadata.append({
                "source_id": f"Source {i}",
                "doc_id": chunk.doc_id,
                "page": chunk.page_number,
                "similarity_score": round(score, 4),
                "excerpt": chunk.text[:220] + "..." if len(chunk.text) > 220 else chunk.text
            })

        context_str = "\n\n".join(context_parts)
        
        system_prompt = (
    "You are a strict, closed-domain question-answering assistant.\n"
    "CRITICAL RULES:\n"
    "1. Rely ONLY on the explicitly stated facts in the provided context passages. Do NOT use any external knowledge or general world facts.\n"
    "2. If the answer cannot be directly and fully deduced from the provided passages, you must respond strictly with: 'I don't know.'\n"
    "3. Never invent facts or guess citations. Every fact stated must be supported by an inline citation tag (e.g., [Source 1]).\n"
    "4. For mathematical formulas, use standard LaTeX notation ($$...$$ for display, $...$ for inline)."
)
        user_content = f"Context Passages:\n{context_str}\n\nQuestion: {query}\n\nDirect Answer with Citations:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        raw_output = self.pipeline(prompt_text)[0]["generated_text"][len(prompt_text):].strip()
        cleaned_output = clean_and_format_latex(raw_output)

        return {
            "answer": cleaned_output,
            "citations": citations_metadata
        }