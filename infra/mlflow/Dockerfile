FROM python:3.12-slim
RUN pip install --no-cache-dir "mlflow>=3.1,<4" "psycopg[binary]>=3.2"
# Server-side job runners (huey consumers) cost ~500 MB and are not used here:
# scorers and judges run from client scripts.
ENV MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
EXPOSE 5000
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --workers 1 --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" --artifacts-destination /mlartifacts --serve-artifacts --allowed-hosts 'localhost:5000,127.0.0.1:5000,mlflow:5000,host.docker.internal:5000'"]
