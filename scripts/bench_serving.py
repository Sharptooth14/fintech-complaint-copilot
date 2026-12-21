"""Serving benchmark: triage latency, throughput, RAM and JSON validity of an OpenAI API server.

    uv run python scripts/bench_serving.py --engine llama.cpp --threads 4
    uv run python scripts/bench_serving.py --engine llama.cpp --threads 4 --grammar --mlflow
    uv run python scripts/bench_serving.py --engine magnitude --base-url <url>/v1 \
        --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'

The workload is eval/serving/bench_complaints.jsonl with the draft triage prompt
(prompts/triage.md), temperature 0, max_tokens 120: 3 warm-up requests (not timed), then the 20
complaints one at a time. Requests stream, so time to first token splits prompt processing from
generation when the server does not report its own `timings` (llama-server does).

Peak RAM is the RSS of the process listening on the server port (plus its children), sampled
every 200 ms; pass --pid when the port lookup cannot see the process. When nvidia-smi is present,
peak GPU memory in use is sampled too. It covers the whole device (WSL's nvidia-smi has no
per-process view), so the reading after the server loaded, before any request, is logged as well.
`--threads`, `--ctx` and `--gpu-layers` are labels for the run: they must match how the server
was started.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import psutil
from pydantic import ValidationError

from common.config import get_settings
from copilot.schemas import TriageResult, triage_json_schema

ROOT = Path(__file__).resolve().parents[1]
COMPLAINTS = ROOT / "eval" / "serving" / "bench_complaints.jsonl"
PROMPT = ROOT / "prompts" / "triage.md"
OUT_DIR = ROOT / "eval" / "reports" / "serving"
EXPERIMENT = "serving-bench"
WARMUP = [
    "The mobile app logs me out every time I switch to another app. Please fix it.",
    "I was charged a $5 paper statement fee even though I signed up for e-statements.",
    "My new debit card has not arrived after two weeks and I need it for travel next month.",
]
LABEL_FIELDS = ("product", "urgency", "regulation_hint", "customer_id")
TARGET_MEDIAN_S = 20.0


@dataclass
class Result:
    id: str
    latency_s: float
    ttft_s: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    prompt_tps: float | None
    gen_tps: float | None
    tps_source: str
    finish_reason: str | None
    content: str
    reasoning_chars: int
    json_valid: bool
    schema_valid: bool
    error: str | None = None
    correct: dict[str, bool] = field(default_factory=dict)


class RamSampler(threading.Thread):
    """Peak RSS of a process tree and peak system memory in use, sampled on an interval."""

    def __init__(self, pid: int | None, interval: float = 0.2) -> None:
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid) if pid else None
        self.interval = interval
        self.peak_rss = 0
        self.peak_system_used = 0
        self.peak_vram_mb = 0.0
        self._halt = threading.Event()

    def _rss(self) -> int:
        if self.proc is None:
            return 0
        total = 0
        for p in [self.proc, *self.proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return total

    def run(self) -> None:
        while not self._halt.is_set():
            self.peak_rss = max(self.peak_rss, self._rss())
            self.peak_system_used = max(self.peak_system_used, psutil.virtual_memory().used)
            self.peak_vram_mb = max(self.peak_vram_mb, gpu_mem_used_mb() or 0.0)
            self._halt.wait(self.interval)

    def stop(self) -> None:
        self._halt.set()
        self.join()


def gpu_mem_used_mb() -> float | None:
    """GPU memory in use on device 0 (MiB), or None without nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 - fixed arguments, resolved binary
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        return float(out.strip().splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_name() -> str:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return "none"
    try:
        out = subprocess.run(  # noqa: S603 - fixed arguments, resolved binary
            [smi, "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        return out.strip().splitlines()[0] or "none"
    except (subprocess.SubprocessError, IndexError):
        return "none"


def find_server_pid(base_url: str) -> int | None:
    """The pid listening on the base URL's port, if this user can see it."""
    port = urlparse(base_url).port
    try:
        conns = psutil.net_connections(kind="inet")
    except psutil.AccessDenied:
        return None
    for c in conns:
        if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
            return int(c.pid)
    return None


def load_complaints(path: Path = COMPLAINTS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_body(
    model: str, system: str, complaint: str, grammar: bool, extra: dict[str, Any]
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"<complaint>\n{complaint}\n</complaint>"},
        ],
        "temperature": 0,
        "max_tokens": 120,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if grammar:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "triage_result",
                "strict": True,
                "schema": triage_json_schema(),
            },
        }
    body.update(extra)
    return body


def stream_request(client: httpx.Client, base_url: str, body: dict[str, Any]) -> dict[str, Any]:
    """Send one streaming chat completion; return text, usage, timings and timing marks."""
    content: list[str] = []
    reasoning: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    finish: str | None = None
    ttft: float | None = None
    t0 = time.perf_counter()
    with client.stream("POST", f"{base_url}/chat/completions", json=body) as resp:
        if resp.status_code >= 400:
            resp.read()
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (piece or think) and ttft is None:
                    ttft = time.perf_counter() - t0
                content.append(piece)
                reasoning.append(think)
                finish = choice.get("finish_reason") or finish
    return {
        "latency": time.perf_counter() - t0,
        "ttft": ttft,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage or {},
        "timings": timings,
        "finish": finish,
    }


def score(cid: str, raw: dict[str, Any], expected: dict[str, Any]) -> Result:
    usage = raw["usage"]
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    timings = raw["timings"]
    if timings:
        prompt_tps = timings.get("prompt_per_second")
        gen_tps = timings.get("predicted_per_second")
        source = "server"
    else:
        prompt_tps = gen_tps = None
        source = "wall"
        ttft, latency = raw["ttft"], raw["latency"]
        if ttft and prompt_tokens:
            prompt_tps = (prompt_tokens - (cached or 0)) / ttft
        if ttft and completion_tokens and latency > ttft:
            gen_tps = max(completion_tokens - 1, 0) / (latency - ttft)

    text = raw["content"].strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    json_valid = schema_valid = False
    correct: dict[str, bool] = {}
    try:
        obj = json.loads(text)
        json_valid = isinstance(obj, dict)
        triage = TriageResult.model_validate(obj)
        schema_valid = True
        got = triage.model_dump()
        correct = {f: got[f] == expected[f] for f in LABEL_FIELDS}
    except (json.JSONDecodeError, ValidationError):
        pass
    return Result(
        id=cid,
        latency_s=raw["latency"],
        ttft_s=raw["ttft"],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached,
        prompt_tps=prompt_tps,
        gen_tps=gen_tps,
        tps_source=source,
        finish_reason=raw["finish"],
        content=raw["content"],
        reasoning_chars=len(raw["reasoning"]),
        json_valid=json_valid,
        schema_valid=schema_valid,
        correct=correct,
    )


def pct(values: list[float], q: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def mean(values: list[float | int | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def summarize(results: list[Result], sampler: RamSampler) -> dict[str, float]:
    ok = [r for r in results if r.error is None]
    lat = [r.latency_s for r in ok]
    n = len(results)
    m: dict[str, float | None] = {
        "n_requests": n,
        "n_errors": n - len(ok),
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_p95_s": pct(lat, 95) if lat else None,
        "latency_mean_s": statistics.fmean(lat) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "ttft_p50_s": statistics.median([r.ttft_s for r in ok if r.ttft_s is not None] or [0.0]),
        "prompt_tps_mean": mean([r.prompt_tps for r in ok]),
        "gen_tps_mean": mean([r.gen_tps for r in ok]),
        "prompt_tokens_mean": mean([r.prompt_tokens for r in ok]),
        "cached_tokens_mean": mean([r.cached_tokens for r in ok]),
        "completion_tokens_mean": mean([r.completion_tokens for r in ok]),
        # A complaint served almost entirely from cache means the server kept an earlier run's
        # prompt (llama-server --cache-ram); such a run does not measure a new complaint.
        "full_cache_hits": sum(
            1
            for r in ok
            if r.cached_tokens and r.prompt_tokens and r.cached_tokens > 0.95 * r.prompt_tokens
        ),
        "json_valid_rate": sum(r.json_valid for r in results) / n,
        "schema_valid_rate": sum(r.schema_valid for r in results) / n,
        "peak_rss_mb": sampler.peak_rss / 2**20,
        "peak_system_used_mb": sampler.peak_system_used / 2**20,
        "peak_vram_mb": sampler.peak_vram_mb if gpu_mem_used_mb() is not None else None,
    }
    for f in LABEL_FIELDS:
        m[f"acc_{f}"] = sum(r.correct.get(f, False) for r in results) / n
    if lat:
        m["pass_median_20s"] = float(statistics.median(lat) <= TARGET_MEDIAN_S)
    return {k: float(v) for k, v in m.items() if v is not None}


def resolve_model(client: httpx.Client, base_url: str, wait_s: float = 120.0) -> str:
    """First model id from /models. Waits while the list is empty: Magnitude answers before its
    folder scan has found the model."""
    deadline = time.monotonic() + wait_s
    while True:
        data = client.get(f"{base_url}/models").raise_for_status().json()
        if data.get("data"):
            return str(data["data"][0]["id"])
        if time.monotonic() > deadline:
            raise SystemExit(f"no model listed at {base_url}/models after {wait_s:.0f}s")
        time.sleep(2)


def log_mlflow(
    params: dict[str, Any], metrics: dict[str, float], artifacts: list[Path], run_name: str
) -> str:
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                k: params[k]
                for k in ("engine", "quant", "threads", "gpu_layers", "grammar", "engine_version")
            }
        )
        mlflow.log_metrics(metrics)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return str(run.info.run_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--engine", required=True, help="llama.cpp or magnitude")
    parser.add_argument("--engine-version", default="unknown")
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--model", help="model id sent in requests (default: first in /models)")
    parser.add_argument("--gguf", default="unsloth/Qwen3.5-4B-GGUF:Qwen3.5-4B-Q4_K_M.gguf")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--threads", default="default", help="label; must match the server")
    parser.add_argument("--ctx", default="2048", help="label; must match the server")
    parser.add_argument(
        "--gpu-layers", default="0", help="label (llama.cpp -ngl, or 'auto'); must match the server"
    )
    parser.add_argument("--grammar", action="store_true", help="send a json_schema response_format")
    parser.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    parser.add_argument("--pid", type=int, help="server pid for RAM sampling")
    parser.add_argument("--limit", type=int, help="time only the first N complaints")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--run-name")
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    extra = json.loads(args.extra_body)
    system = PROMPT.read_text()
    complaints = load_complaints()[: args.limit]
    run_name = args.run_name or (
        f"{args.engine}-t{args.threads}"
        f"{'' if args.gpu_layers == '0' else f'-ngl{args.gpu_layers}'}"
        f"-{'grammar' if args.grammar else 'free'}"
    )
    pid = args.pid or find_server_pid(base_url)
    if pid is None:
        print("warning: server pid not found; peak_rss_mb will be 0 (pass --pid)")

    client = httpx.Client(timeout=args.timeout)
    model = args.model or resolve_model(client, base_url)
    freq_before = psutil.cpu_freq()
    vram_before = gpu_mem_used_mb()

    for i, text in enumerate(WARMUP, 1):
        raw = stream_request(client, base_url, build_body(model, system, text, args.grammar, extra))
        print(f"warm-up {i}: {raw['latency']:.1f}s {raw['content'].strip()[:80]!r}")

    sampler = RamSampler(pid)
    sampler.start()
    results: list[Result] = []
    try:
        for row in complaints:
            body = build_body(model, system, row["complaint"], args.grammar, extra)
            try:
                result = score(row["id"], stream_request(client, base_url, body), row["expected"])
            except (httpx.HTTPError, RuntimeError, json.JSONDecodeError) as exc:
                result = Result(
                    row["id"], 0.0, None, None, None, None, None, None, "none", None, "", 0,
                    False, False, error=str(exc)[:300],
                )  # fmt: skip
            results.append(result)
            print(
                f"{result.id}: {result.latency_s:5.1f}s  prompt {result.prompt_tokens} "
                f"(cached {result.cached_tokens})  gen {result.completion_tokens}  "
                f"valid={result.schema_valid}  {result.error or ''}"
            )
    finally:
        sampler.stop()

    metrics = summarize(results, sampler)
    freq_after = psutil.cpu_freq()
    params = {
        "engine": args.engine,
        "engine_version": args.engine_version,
        "model": model,
        "gguf": args.gguf,
        "quant": args.quant,
        "threads": args.threads,
        "gpu_layers": args.gpu_layers,
        "ctx": args.ctx,
        "grammar": "on" if args.grammar else "off",
        "temperature": 0,
        "max_tokens": 120,
        "n_complaints": len(complaints),
        "extra_body": args.extra_body,
        "cpu": platform.processor() or platform.machine(),
        "cpu_freq_mhz_before": round(freq_before.current) if freq_before else "n/a",
        "cpu_freq_mhz_after": round(freq_after.current) if freq_after else "n/a",
        "gpu": gpu_name(),
        "vram_before_mb": round(vram_before) if vram_before is not None else "n/a",
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / f"{run_name}.jsonl"
    summary_path = OUT_DIR / f"{run_name}.json"
    raw_path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in results))
    summary_path.write_text(json.dumps({"params": params, "metrics": metrics}, indent=2) + "\n")

    print(json.dumps(metrics, indent=2))
    print(f"wrote {raw_path.relative_to(ROOT)} and {summary_path.relative_to(ROOT)}")
    if args.mlflow:
        run_id = log_mlflow(params, metrics, [raw_path, summary_path], run_name)
        print(f"mlflow run {run_id}")


if __name__ == "__main__":
    main()
