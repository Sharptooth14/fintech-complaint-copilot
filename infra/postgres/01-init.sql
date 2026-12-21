-- Runs once, on first start of an empty data volume.
CREATE DATABASE mlflow;
\connect copilot
CREATE EXTENSION IF NOT EXISTS vector;
