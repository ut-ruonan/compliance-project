"""Streamlit 薄 UI —— 只做展示，所有逻辑走 /audit API（Day 9-10）。"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Compliance Clause Analyzer", page_icon="📄", layout="centered")
st.title("📄 Compliance Clause Analyzer")
st.caption("条款分类 · 输入安全检查 · 相似条文检索（基于 LEDGAR）")

text = st.text_area("粘贴一段合同条款", height=180)
top_k = st.slider("检索几条相似条款作为依据", min_value=1, max_value=10, value=3)

if st.button("分析", type="primary"):
    if not text.strip():
        st.warning("请先输入条款内容。")
    else:
        try:
            resp = requests.post(f"{API_URL}/audit", json={"text": text, "top_k": top_k}, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            st.error(f"请求 API 失败：{e}。确认 FastAPI 服务已启动（make api）。")
        else:
            result = resp.json()

            st.markdown(f"### 分类结果：`{result['label']}`")

            if result["guardrails_passed"]:
                st.success(f"输入安全检查：通过（风险等级 {result['guardrails_risk_level']}）")
            else:
                st.error(f"输入安全检查：未通过（风险等级 {result['guardrails_risk_level']}）")
                for v in result["guardrails_violations"]:
                    st.warning(f"[{v['risk_level']}] {v['rule_id']}：{v['description']}")

            st.markdown("### 相似条款（作为依据）")
            if result["supporting_clauses"]:
                for c in result["supporting_clauses"]:
                    with st.expander(f"doc {c['doc_id']}（距离 {c['score']:.3f}）"):
                        st.write(c["text"])
            else:
                st.info("没有可用的检索索引，或未找到相似条款。")

if st.button("🤖 LLM 深度分析", help="调用 /analyze——会真的花钱调用 LLM，所以是独立按钮，不跟着「分析」自动触发"):
    if not text.strip():
        st.warning("请先输入条款内容。")
    else:
        with st.spinner("调用 LLM 生成分析…"):
            try:
                resp = requests.post(
                    f"{API_URL}/analyze", json={"text": text, "top_k": top_k}, timeout=60
                )
                resp.raise_for_status()
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 503:
                    st.error(f"LLM 不可用：{e.response.json().get('detail', e)}")
                else:
                    st.error(f"请求失败：{e}")
            except requests.RequestException as e:
                st.error(f"请求 API 失败：{e}")
            else:
                result = resp.json()
                st.markdown(f"### LLM 分析（{result['llm_model']}）")
                st.write(result["answer"])

st.markdown("---")
st.caption("学习项目，使用公开的 LEDGAR 数据集（LexGLUE）。")
