import asyncio
import os

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithoutReference, Faithfulness

from evals.dataset import QUESTIONS
from rag import chunk, embeddings, ingest, store
from rag.chat import ask

load_dotenv()

SAMPLE_DOC_PATH = "sample_docs/sample.md"
EVAL_LLM_MODEL = "gpt-4o-mini"


def build_index() -> None:
    collection = store.get_collection(reset=True)
    with open(SAMPLE_DOC_PATH, "rb") as f:
        document = ingest.load_document("sample.md", f.read())
    chunks = chunk.chunk_text(document.text)
    vectors = embeddings.embed_texts(chunks)
    store.add_chunks(collection, document.source, chunks, vectors)


async def run_eval() -> pd.DataFrame:
    build_index()
    collection = store.get_collection()

    async_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    llm_async = llm_factory(EVAL_LLM_MODEL, client=async_client)
    faithfulness_metric = Faithfulness(llm=llm_async)
    context_precision_metric = ContextPrecisionWithoutReference(llm=llm_async)

    rows = []
    for item in QUESTIONS:
        result = ask(collection, item["question"])
        contexts = [source["text"] for source in result["sources"]]

        faithfulness_score = await faithfulness_metric.ascore(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
        )
        context_precision_score = await context_precision_metric.ascore(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
        )

        rows.append(
            {
                "question": item["question"],
                "answer": result["answer"],
                "faithfulness": faithfulness_score.value,
                "context_precision": context_precision_score.value,
            }
        )

    return pd.DataFrame(rows)


async def main() -> None:
    report = await run_eval()
    print(report.to_string(index=False))
    print("\nAverages:")
    print(f"  faithfulness (avg 0-1):       {report['faithfulness'].mean():.2f}")
    print(f"  context_precision (avg 0-1):  {report['context_precision'].mean():.2f}")


if __name__ == "__main__":
    asyncio.run(main())
