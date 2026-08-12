"""LLM 生成层 —— 把 RAG 检索到的条款组织成带来源的分析。

原版的产品设想到"检索"为止：/audit 返回分类结果 + 原始条款摘录，
没有一步把它们综合成人类可读的分析（对照 LEARNING_PLAN Day 6-7：
"检索 → 组装 prompt → 调 LLM → 返回带来源的答案"，前两步做了，第三步没做）。
这个模块补上最后一环。

用真实的 OpenAI API，不是 mock —— IMPROVEMENTS I-05 批评过原版
"缺依赖就静默返回假数据"，这里延续同一个原则：key 没配就直接报错，
不要让调用方以为自己拿到的是真分析。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a compliance analyst assistant that explains contract clause classifications.

Instructions:
- Answer using ONLY the provided classification result and supporting clauses.
- If the context is insufficient to answer confidently, say so explicitly rather than guessing.
- When you reference a supporting clause, cite it by its document id.
- Be concise: 3-5 sentences unless the question genuinely requires more.
- Be precise about the limits of this analysis: the classifier identifies the *topic* of a
  clause (e.g. "Governing Laws", "Confidentiality"); it does not determine legal compliance
  against any specific regulation. Do not imply a compliance verdict you cannot support."""


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    model: str
    finish_reason: str


class ComplianceAnswerGenerator:
    def __init__(self, model: str = MODEL) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY 未设置。在项目根目录建 .env 文件，写一行 "
                "OPENAI_API_KEY=你的key"
            )
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(
        self,
        query: str,
        label: str,
        supporting_clauses: list[dict],
    ) -> GeneratedAnswer:
        context_parts = [f"条款分类结果：{label}"]
        for i, clause in enumerate(supporting_clauses, 1):
            context_parts.append(
                f"[来源 {i}，文档 {clause['doc_id']}，相似度距离 {clause['score']:.3f}]\n"
                f"{clause['text']}"
            )
        context = "\n\n".join(context_parts)

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )

        choice = response.choices[0]
        text = choice.message.content or ""
        return GeneratedAnswer(
            text=text, model=response.model, finish_reason=choice.finish_reason
        )
