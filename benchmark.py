import time
from tabulate import tabulate
from rag_pipeline import PDFCorpusLoader, ChunkingStrategy, VectorIndex, CitationQASystem

# 1. Prepare Corpus
PDF_DIR = "./data/corpus"
pages = PDFCorpusLoader.load_pdf_directory(PDF_DIR)
total_pages = len(pages)
print(f"Loaded {total_pages} pages from {PDF_DIR}")

# 2. Build Chunks for Both Strategies
chunks_fixed = ChunkingStrategy.fixed_sliding_window(pages, chunk_size=300, overlap=50)
chunks_structural = ChunkingStrategy.recursive_semantic_chunks(pages, max_chunk_size=300)

print(f"Strategy 1 (Fixed Window): {len(chunks_fixed)} chunks created.")
print(f"Strategy 2 (Structural/Sentence): {len(chunks_structural)} chunks created.")

# 3. Build Vector Indices
idx_fixed = VectorIndex()
idx_fixed.build(chunks_fixed)

idx_structural = VectorIndex()
idx_structural.build(chunks_structural)

# 4. Initialize QA Engine
qa_bot = CitationQASystem(model_id="Qwen/Qwen2.5-1.5B-Instruct")

# 5. Evaluation Queries (Domain specific + Out-of-domain sanity test)
eval_queries = [
    "What are the main experimental results discussed in the study?",
    "What methodology was used for data preprocessing?",
    "What is the capital city of Mars?",  # Negative test: must return 'I don't know'
]

results_comparison = []

for q in eval_queries:
    t0 = time.time()
    out_fixed = qa_bot.answer_query(q, idx_fixed)
    time_fixed = round(time.time() - t0, 2)

    t0 = time.time()
    out_structural = qa_bot.answer_query(q, idx_structural)
    time_structural = round(time.time() - t0, 2)

    results_comparison.append({
        "query": q,
        "fixed_ans": out_fixed["answer"],
        "fixed_cites": len(out_fixed["citations"]),
        "struct_ans": out_structural["answer"],
        "struct_cites": len(out_structural["citations"])
    })

# 6. Display Comparison
for res in results_comparison:
    print("\n" + "="*80)
    print(f"QUESTION: {res['query']}")
    print("-" * 80)
    print(f"[Strategy 1: Fixed Sliding Window] (Citations: {res['fixed_cites']})\n{res['fixed_ans']}")
    print("-" * 80)
    print(f"[Strategy 2: Recursive Structural] (Citations: {res['struct_cites']})\n{res['struct_ans']}")