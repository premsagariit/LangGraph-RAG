"""RAGAS evaluation for the portfolio agentic-RAG system.

Usage:
    python -m eval.run_ragas_eval

On first run it auto-ingests the sample PDFs in `sample_docs/` if the
knowledge base is empty, then runs each curated question through the live
LangGraph agent (a fresh thread per question) and scores the answers with
RAGAS, using a separate (smaller/cheaper) Groq model as the judge so the
judge isn't grading its own homework.
"""
import asyncio
import json
import os
import sys
import types
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

# RAGAS imports a legacy langchain_community path during startup on some versions.
try:
    import langchain_community.chat_models.vertexai  # noqa: F401
except ModuleNotFoundError:
    vertexai_module = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:
        pass

    vertexai_module.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = vertexai_module

from ragas.metrics.collections import (
    AnswerAccuracy,
    ContextPrecision,
    ContextRecall,
    ContextRelevance,
    ResponseGroundedness,
)
from ragas.llms import llm_factory
from openai import AsyncOpenAI
from langchain_core.messages import HumanMessage

import config
from core.rag_system import RAGSystem
from core.document_manager import DocumentManager

ROOT = Path(__file__).resolve().parent.parent
QA_PATH = ROOT / "eval" / "data" / "curated_ragas_qa.json"
SAMPLE_DOCS_DIR = ROOT / "sample_docs"


def ensure_documents_indexed(rag: RAGSystem):
    markdown_dir = Path(config.MARKDOWN_DIR)
    if markdown_dir.exists() and list(markdown_dir.glob("*.md")):
        return
    print("No indexed documents found — ingesting sample_docs/ ...")
    doc_manager = DocumentManager(rag)
    pdfs = sorted(str(p) for p in SAMPLE_DOCS_DIR.glob("*.pdf"))
    added, skipped = doc_manager.add_documents(pdfs)
    print(f"Ingested {added} document(s), skipped {skipped}.")


def extract_context(markdown_file: str, phrases: list, doc_texts: dict, window: int = 1400) -> str:
    """Compact source-grounded context around every matching phrase, used as
    the RAGAS `reference_contexts` ground truth (independent of retrieval)."""
    text = doc_texts[markdown_file]
    lower_text = text.lower()
    spans = []
    for phrase in phrases:
        position = lower_text.find(phrase.lower())
        if position < 0:
            continue
        start = max(0, position - window // 3)
        end = min(len(text), position + len(phrase) + window)
        spans.append((start, end))

    if not spans:
        return text[:window].strip()

    spans.sort()
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return "\n\n...\n\n".join(text[start:end].strip() for start, end in merged)


def query_rag(rag: RAGSystem, question: str) -> dict:
    thread_id = rag.new_thread_id()  # evaluate each question independently
    cfg = rag.get_config(thread_id)
    result = rag.agent_graph.invoke({"messages": [HumanMessage(content=question)]}, cfg)
    return {
        "answer": result["messages"][-1].content,
        "contexts": result.get("retrieved_contexts", []),
    }


async def score_answer(row, scorers) -> dict:
    retrieved_contexts = row["retrieved_contexts"]
    metric_inputs = {
        "answer_accuracy": {"user_input": row["user_input"], "response": row["response"], "reference": row["reference"]},
        "context_relevance": {"user_input": row["user_input"], "retrieved_contexts": retrieved_contexts},
        "response_groundedness": {"response": row["response"], "retrieved_contexts": retrieved_contexts},
        "context_precision": {"user_input": row["user_input"], "reference": row["reference"], "retrieved_contexts": retrieved_contexts},
        "context_recall": {"user_input": row["user_input"], "retrieved_contexts": retrieved_contexts, "reference": row["reference"]},
    }
    scores = {}
    for name, scorer in scorers.items():
        try:
            result = await scorer.ascore(**metric_inputs[name])
            scores[name] = result.value
        except Exception as exc:
            scores[name] = float("nan")
            print(f"   {name}: failed ({exc})")
    return scores


async def main():
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    print(f"Answer model under test: {config.LLM_MODEL}")
    print(f"RAGAS judge model: {config.JUDGE_MODEL}")

    groq_client = AsyncOpenAI(base_url=config.GROQ_BASE_URL, api_key=config.GROQ_API_KEY)
    ragas_llm = llm_factory(config.JUDGE_MODEL, client=groq_client, temperature=0)

    rag = RAGSystem()
    rag.initialize()
    ensure_documents_indexed(rag)

    curated_records = json.loads(QA_PATH.read_text(encoding="utf-8"))
    markdown_dir = Path(config.MARKDOWN_DIR)
    doc_texts = {p.name: p.read_text(encoding="utf-8") for p in markdown_dir.glob("*.md")}

    for record in curated_records:
        record["reference_contexts"] = [extract_context(record["markdown_file"], record["context_phrases"], doc_texts)]

    rows = []
    for record in tqdm(curated_records, desc="Querying RAG"):
        try:
            output = query_rag(rag, record["question"])
            rows.append({
                "source": record["source"],
                "user_input": record["question"],
                "retrieved_contexts": output["contexts"],
                "reference_contexts": record["reference_contexts"],
                "response": output["answer"],
                "reference": record["reference"],
            })
        except Exception as e:
            print(f"Error for '{record['question'][:60]}...': {e}")
            rows.append({
                "source": record["source"],
                "user_input": record["question"],
                "retrieved_contexts": [],
                "reference_contexts": record["reference_contexts"],
                "response": "",
                "reference": record["reference"],
            })

    df = pd.DataFrame(rows)

    metric_scorers = {
        "answer_accuracy": AnswerAccuracy(llm=ragas_llm),
        "context_relevance": ContextRelevance(llm=ragas_llm),
        "response_groundedness": ResponseGroundedness(llm=ragas_llm),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall": ContextRecall(llm=ragas_llm),
    }

    print("\nRunning RAGAS metrics...")
    score_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        score_rows.append(await score_answer(row, metric_scorers))

    scores_df = pd.DataFrame(score_rows)
    result_df = pd.concat([df.reset_index(drop=True), scores_df], axis=1)

    metric_cols = list(metric_scorers.keys())
    agg = result_df.groupby("source")[metric_cols].mean().round(3)
    agg.loc["OVERALL"] = result_df[metric_cols].mean().round(3)

    print("\n" + "=" * 70)
    print(" RAGAS Scores — Mean per Source")
    print("=" * 70)
    print(agg.to_string())
    print("=" * 70)

    out_dir = ROOT / "eval"
    result_df[["source", "user_input", "response", "reference"] + metric_cols].to_csv(
        out_dir / "ragas_evaluation_results.csv", index=False
    )
    agg.to_csv(out_dir / "ragas_evaluation_summary.csv")
    print(f"\nSaved detailed results to {out_dir / 'ragas_evaluation_results.csv'}")
    print(f"Saved summary to {out_dir / 'ragas_evaluation_summary.csv'}")


if __name__ == "__main__":
    asyncio.run(main())
