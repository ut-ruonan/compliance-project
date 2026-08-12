#!/usr/bin/env python3
"""RAG 检索质量评估（I-11）：recall@5，用自建的 20 条查询集。

用法：
    python scripts/sample_eval_candidates.py     # 先挑候选、抄 doc_id
    # 把 20 条 query+expected_doc_id 填进 data/eval/retrieval_queries.yaml
    python scripts/eval_retrieval.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from compliance.ingestion.datasets import load_ledgar
from compliance.rag.index import DEFAULT_MODEL, DocumentIndex

QUERIES_PATH = Path("data/eval/retrieval_queries.yaml")
INDEX_DIR = "artifacts/rag_index"
TOP_K = 5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default=INDEX_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--rerank", action="store_true", help="FAISS 粗召回 top-20 后用 cross-encoder 精排")
    args = parser.parse_args()

    queries = yaml.safe_load(QUERIES_PATH.read_text())

    placeholders = [q for q in queries if q["expected_doc_id"] == "REPLACE_ME"]
    if placeholders:
        print(
            f"{QUERIES_PATH} 里还有 {len(placeholders)} 条没填 expected_doc_id"
            "（占位符 REPLACE_ME）。先跑 scripts/sample_eval_candidates.py 挑够 20 条真实查询，"
            "这个脚本才会给出有意义的数字。"
        )
        return 1
    if len(queries) < 20:
        print(f"只有 {len(queries)} 条查询，I-11 的目标是 20 条——先补够再跑。")
        return 1

    print(f"index_dir={args.index_dir}  model={args.model_name}  rerank={args.rerank}")
    index = DocumentIndex.load(args.index_dir, model_name=args.model_name)

    # LEDGAR 里同一类条款经常在不同合同间高度雷同（同样的 ERISA 条款模板会出现在
    # 好几份合同里）。exact-doc_id 的 recall 会把"检索到了同类的另一条雷同条款"
    # 算作 miss——所以再算一个 label-match：top-5 里有没有跟期望条款同类别的结果，
    # 用来判断"漏检"到底是真的没找对主题，还是只是撞到了另一条几乎一样的条款。
    ledgar_df = load_ledgar().validation.reset_index(drop=True)

    def label_of(doc_id: str) -> str:
        return ledgar_df.loc[int(doc_id), "label"]

    hits = 0
    label_hits = 0
    reciprocal_ranks = []
    for q in queries:
        results = index.search(q["query"], top_k=TOP_K, rerank=args.rerank)
        doc_ids = [r.chunk.doc_id for r in results]
        expected = str(q["expected_doc_id"])
        expected_label = label_of(expected)

        if expected in doc_ids:
            hits += 1
            rank = doc_ids.index(expected) + 1
            reciprocal_ranks.append(1 / rank)
            status = f"✓ 命中，排第 {rank} 位"
        else:
            reciprocal_ranks.append(0.0)
            status = "✗ 未命中"

        same_label_hit = any(label_of(d) == expected_label for d in doc_ids)
        if same_label_hit:
            label_hits += 1
        label_note = "（同类别命中）" if same_label_hit and expected not in doc_ids else ""

        label = q.get("label", "")
        print(f"[{status}]{label_note} ({label}) {q['query']!r} -> 期望 doc_id={expected}")

    recall_at_5 = hits / len(queries)
    label_recall_at_5 = label_hits / len(queries)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print()
    print(f"查询数 = {len(queries)}")
    print(f"recall@{TOP_K}（精确 doc_id） = {recall_at_5:.2%}  ({hits}/{len(queries)})")
    print(f"recall@{TOP_K}（同类别即算命中） = {label_recall_at_5:.2%}  ({label_hits}/{len(queries)})")
    print(f"MRR = {mrr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
