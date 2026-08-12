FROM python:3.11-slim

RUN pip install --no-cache-dir mlflow>=2.9

WORKDIR /mlflow
EXPOSE 5000

# default-artifact-root 用 mlflow-artifacts: 这个特殊 scheme，而不是直接给
# 容器内的本地路径——否则客户端（跑在宿主机/其它容器里）会尝试直接往
# `/mlflow/artifacts` 这个路径写文件，但那是 *server 容器* 的文件系统，
# 客户端那边根本没有这个目录，会直接 OSError。用这个 scheme 后，模型文件
# 通过 tracking server 的 REST API 代理写入，server 收到请求后才落到
# --artifacts-destination 指定的物理目录。
CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:///mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--default-artifact-root", "mlflow-artifacts:/", \
     "--host", "0.0.0.0", "--port", "5000"]
