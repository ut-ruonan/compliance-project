# Day 0 —— 参考代码勘察

目标不是理解细节，是建立地图。半天之内结束。

## 参考代码规模

6022 行 Python，34 个 .py 文件。真正有分量的是 7 个大文件：

| 文件 | 行数 | 职责 |
|---|---|---|
| src/ml/ml_classifier.py | 796（**截断，语法不通过**） | TF-IDF + XGBoost + SHAP |
| src/llm/guardrails.py | 777 | 输入输出安全规则 |
| src/api/fastapi_app.py | 768 | REST API |
| src/ml/data_preprocessor.py | 721 | 特征工程 |
| src/llm/rag_pipeline.py | 701 | 检索 + 生成 |
| src/llm/langchain_config.py | 632 | LangChain 链路 |
| src/llm/llm_model.py | 556 | LLM 封装 |

其余 27 个文件全部 < 70 行，是薄工具层。
**结论：把时间压在上面 7 个文件上，其余的顺手写掉。**

## 整体数据流（照着这张图记，比读代码快）

```
regulatory_data.csv
      │
      ├──【分类分支 / MLE 主线】
      │   ingestion → clean_text → TF-IDF → XGBoost → SHAP 解释
      │                                        │
      │                                        └→ /predict, /explain
      │
      └──【检索分支 / RAG】
          chunking → sentence-transformers embedding → FAISS index
                                        │
                          query → 检索 top-k → 拼 prompt → LLM → guardrails
                                        │
                                        └→ /query（带来源）

          全程：logging + metrics → 监控；模型产物 → registry
          外层：FastAPI（服务）+ Streamlit（UI）+ Docker/K8s（部署）
```

## 实际报错

跑 `python scripts/day0_setup.py`，把输出粘在下面：

```
（粘贴处）
```

## 我的判断

- [ ] 哪些文件我打算完全重写？
- [ ] 哪些文件抄思路即可？
- [ ] 有没有我一时看不懂、需要先补基础的概念？（列出来，别硬扛）
