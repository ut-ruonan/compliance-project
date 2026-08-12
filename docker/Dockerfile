# 多阶段构建（I-09）。原版一个 `FROM python + COPY . .` 把整个仓库
# （含 data/、notebooks/、.git、编译工具链）都打进最终镜像。这里把
# "装依赖"和"跑服务"拆成两个阶段——只有跑服务真正需要的东西才会
# 出现在最终层里。
#
# 模型权重（artifacts/）不在镜像里：训练产物应该独立于代码发布、
# 独立于代码版本演进（这正是 Day 11-13 另一半——MLflow Model Registry
# ——要解决的问题），所以这里用 runtime 挂载卷提供，而不是 COPY 进镜像。

FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 只拷贝构建 wheel 需要的文件——改 src/ 里的代码不会让 pip 重新解析依赖树，
# Docker 层缓存能命中到这一步之前
COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    # PyPI 上 `torch` 默认带的是 GPU 版本，依赖一整套 nvidia-cu13-* 包
    # （几个 GB），但这个服务只在 CPU 上做推理（sentence-transformers 编码
    # query，无训练无 GPU）。先从官方 CPU-only 索引装 torch，再装其余依赖时
    # pip 发现版本已满足就不会覆盖成 GPU 版
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[serve]"

# ---- runtime ----
FROM python:3.11-slim AS runtime

RUN useradd --create-home --uid 1000 appuser
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY src ./src
COPY configs ./configs

RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "compliance.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
