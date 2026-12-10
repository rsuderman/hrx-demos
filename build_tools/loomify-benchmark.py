#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Small, explicit Loom Serve versus llama.cpp Vulkan local comparison."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request


def load(name):
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), Path(__file__).with_name(name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


functional = load("loomify-functional")
serve = load("loomify_serve")


def summarize(samples, key):
    values = [sample[key] for sample in samples if sample.get(key) is not None]
    if len(values) != len(samples) or not values:
        return None
    return dict(
        median=statistics.median(values), minimum=min(values), maximum=max(values)
    )


def epoch_rates(records):
    """Rates of pure epoch work, never a decomposition of request wall time."""
    if any(record.get("event") == "gap" for record in records):
        raise ValueError("Dropped telemetry records")
    requests = {r["request"] for r in records if r.get("event") == "admit"}
    if len(requests) != 1:
        raise ValueError("Expected one correlated request")
    request_id = next(iter(requests))
    ends = [
        r
        for r in records
        if r.get("event") == "request_end" and r.get("request") == request_id
    ]
    if len(ends) != 1:
        raise ValueError("Request telemetry incomplete")
    spans = [r for r in records if r.get("event") == "span"]
    if any(
        r.get("request") != request_id or r.get("verification_epochs", 0) for r in spans
    ):
        raise ValueError("Unrelated or speculative epoch work")
    epoch_ids = {r["epoch"] for r in spans}
    epochs = [r for r in records if r.get("event") == "epoch"]
    if not epochs or {r["epoch"] for r in epochs} != epoch_ids:
        raise ValueError("Missing epoch/span association")
    result = {}
    for phase in ("prefill", "decode"):
        other = "decode" if phase == "prefill" else "prefill"
        selected = [r for r in epochs if r.get(phase + "_tokens", 0)]
        if not selected or any(
            r.get(other + "_tokens", 0)
            or r.get("draft_depth", 0)
            or r.get("draft", {}).get("verifications", 0)
            or r.get("model_ns", 0) <= 0
            for r in selected
        ):
            result[phase + "_tps"] = None
        else:
            result[phase + "_tps"] = sum(r[phase + "_tokens"] for r in selected) / (
                sum(r["model_ns"] for r in selected) / 1e9
            )
    return result


class Observation:
    def __init__(self, session):
        self.session = session
        self.cursor = None
        self.identity = None
        self.position = None
        self.records = []
        self.error = None
        self.stop = threading.Event()

    def poll(self, initial=False):
        headers = {"X-Loom-Model": self.session.model_id}
        if self.cursor:
            headers["X-Loom-Cursor"] = self.cursor
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(
            urllib.request.Request(self.session.base + "/logz", headers=headers),
            timeout=5,
        ) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Telemetry batch exceeds limit")
        records = [json.loads(line) for line in raw.splitlines() if line]
        header, footer = records[0], records[-1]
        if header.get("event") != "stream" or footer.get("event") != "cursor":
            raise ValueError("Invalid telemetry envelope")
        identity = header["identity"]
        if self.identity is not None and self.identity != identity:
            raise ValueError("Telemetry model incarnation changed")
        self.identity = identity
        if initial:
            self.position = header["head"]
            self.cursor = f"{identity}:{self.position}"
            return
        for record in records[1:-1]:
            if record["event"] == "counters":
                continue
            if record["event"] == "gap":
                raise ValueError("Telemetry gap")
            sequence = record["sequence"]
            if self.position is not None and sequence != self.position:
                raise ValueError("Noncontiguous telemetry")
            self.position = sequence + 1
            self.records.append(record)
        self.cursor = footer["value"]
        if len(self.records) > 10000:
            raise ValueError("Telemetry sample exceeds limit")

    def loop(self):
        try:
            while not self.stop.wait(0.02):
                self.poll()
        except Exception as error:
            self.error = str(error)

    def __enter__(self):
        self.poll(initial=True)
        self.records.clear()  # exclude readiness, preflight and warmup
        self.thread = threading.Thread(target=self.loop)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.poll()
        except Exception as error:
            self.error = str(error)


def physical_vulkan_evidence(log, native_status, drm=Path("/sys/class/drm")):
    selected = re.findall(
        r"using device Vulkan0 \((.+)\) \(([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])\)",
        log,
    )
    offloaded = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if (
        len(selected) != 1
        or len(offloaded) != 1
        or int(offloaded[0][0]) == 0
        or offloaded[0][0] != offloaded[0][1]
    ):
        raise RuntimeError(
            "Full Vulkan layer offload and physical adapter not established"
        )
    name, pci = selected[0]
    if any(
        value in name.lower()
        for value in ("llvmpipe", "lavapipe", "swiftshader", "software")
    ):
        raise RuntimeError("Software Vulkan is not a hardware baseline")
    devices = native_status.get("server", {}).get("resources", {}).get("devices", [])
    if len(devices) != 1 or devices[0].get("driver") != "amd":
        raise RuntimeError("Loom benchmark must identify one actual AMD device")
    physical = devices[0].get("physical_devices", [])
    clean = lambda value: value.removeprefix("AMD ").split(" (")[0].strip()
    if len(physical) != 1 or clean(physical[0].get("name", "")) != clean(name):
        raise RuntimeError("Loom and Vulkan physical device names disagree")
    # The current Serve status omits PCI. On this single-AMD-GPU spike, the
    # unique sysfs adapter binds its selected physical name to Vulkan's PCI.
    cards = [
        card / "device"
        for card in drm.iterdir()
        if re.fullmatch(r"card[0-9]+", card.name)
    ]
    amd = {
        card.resolve().name
        for card in cards
        if (card / "vendor").read_text().strip() == "0x1002"
    }
    if amd != {pci}:
        raise RuntimeError("Cannot establish the same physical GPU on this host")
    return dict(
        backend="Vulkan0",
        name=name,
        pci=pci,
        offloaded_layers=int(offloaded[0][0]),
        total_layers=int(offloaded[0][1]),
        device_evidence=[
            line
            for line in log.splitlines()
            if "using device Vulkan0" in line or "offloaded" in line
        ],
    )


class VulkanSession(serve.Session):
    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.log = (self.directory / "serve.log").open("w")
        self.command = [
            self.serve,
            "-m",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--device",
            "Vulkan0",
            "-ngl",
            "999",
            "-c",
            "1024",
            "-b",
            "256",
            "--parallel",
            "1",
            "--cache-ram",
            "0",
            "--fit",
            "off",
            "--reasoning",
            "off",
            "--no-webui",
            "-lv",
            "4",
        ]
        env = dict(
            os.environ,
            LOOM_SERVE_DIR=str(self.directory / "state"),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.process = subprocess.Popen(
            self.command,
            cwd=self.directory,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError("llama.cpp exited: " + self.log_tail())
                try:
                    if (
                        serve.request(self.base, "/health", timeout=2).get("status")
                        == "ok"
                    ):
                        self.models = serve.request(self.base, "/v1/models")
                        self.model_id = self.models["data"][0]["id"]
                        self.log.flush()
                        log = (self.directory / "serve.log").read_text()
                        self.status = physical_vulkan_evidence(
                            log, self.options["loom_device_status"]
                        )
                        return self
                except RuntimeError as error:
                    if not str(error).startswith("HTTP 503:"):
                        raise
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Vulkan server readiness timed out")
                time.sleep(0.1)
        except BaseException as error:
            try:
                self.__exit__(None, None, None)
            except Exception as cleanup:
                error.add_note(f"Cleanup: {cleanup}")
            raise

    def body(self, messages, max_tokens):
        return dict(
            model=self.model_id,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
            cache_prompt=False,
            chat_template_kwargs=dict(enable_thinking=False),
        )

    def rendered(self, messages):
        return serve.request(
            self.base,
            "/apply-template",
            dict(messages=messages, chat_template_kwargs=dict(enable_thinking=False)),
        )["prompt"]

    def count(self, messages, max_tokens=64):
        return len(
            serve.request(
                self.base,
                "/tokenize",
                dict(content=self.rendered(messages), add_special=True),
            )["tokens"]
        )

    def complete(self, messages, max_tokens=64):
        started = time.monotonic()
        response = serve.request(
            self.base,
            "/v1/chat/completions",
            self.body(messages, max_tokens),
            self.timeout,
        )
        choice, usage = response["choices"][0], response["usage"]
        if (
            not isinstance(choice["message"].get("content"), str)
            or not choice["message"]["content"].strip()
            or not 0 < usage.get("completion_tokens", 0) <= max_tokens
            or usage.get("total_tokens")
            != usage.get("prompt_tokens", 0) + usage["completion_tokens"]
            or not choice.get("finish_reason")
        ):
            raise RuntimeError("Invalid Vulkan response/accounting")
        if usage.get("prompt_tokens_details", {}).get("cached_tokens") != 0:
            raise RuntimeError("Vulkan benchmark reused cached tokens")
        return dict(
            messages=messages,
            message=choice["message"],
            usage=usage,
            finish_reason=choice["finish_reason"],
            request_ms=(time.monotonic() - started) * 1000,
            timings=response.get("timings", {}),
        )


def sample(session, messages, engine):
    if engine == "loom":
        with Observation(session) as observation:
            reply = session.complete(messages, 64)
        try:
            if observation.error:
                raise ValueError(observation.error)
            rates = epoch_rates(observation.records)
            phase_error = None
        except ValueError as error:
            rates = dict(prefill_tps=None, decode_tps=None)
            phase_error = str(error)
        return dict(reply, **rates, phase_error=phase_error, epochs=observation.records)
    reply = session.complete(messages, 64)
    timing = reply.get("timings", {})
    rates = {}
    for phase, count_key, time_key in (
        ("prefill", "prompt_n", "prompt_ms"),
        ("decode", "predicted_n", "predicted_ms"),
    ):
        count, duration = timing.get(count_key), timing.get(time_key)
        rates[phase + "_tps"] = (
            count / (duration / 1000)
            if type(count) is int
            and count > 0
            and isinstance(duration, (int, float))
            and duration > 0
            else None
        )
    return dict(reply, **rates)


def log_tails(root):
    """Keep compact diagnostics before disposable model packages disappear."""
    result = {}
    for name in ("export.log", "loom/serve.log", "vulkan/serve.log"):
        path = root / name
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(0, 2)
                size = stream.tell()
                stream.seek(max(0, size - 8000))
                result[name] = dict(
                    bytes=size,
                    truncated=size > 8000,
                    tail=stream.read(8000).decode(errors="replace"),
                )
    return result


@contextlib.contextmanager
def benchmark_directory(parent, result, save):
    with tempfile.TemporaryDirectory(prefix="benchmark-", dir=parent) as name:
        try:
            yield Path(name)
        finally:
            result["logs"] = log_tails(Path(name))
            save()


def tracked_request(action, publish, engine, kind, index=0, estimate=None):
    """Publish elapsed time during a blocking request; keep its result unchanged."""
    started = time.monotonic()
    stop = threading.Event()
    progress = dict(
        engine=engine,
        request_kind=kind,
        sample_index=index,
        sample_count=3,
        max_output_tokens=64,
        state="running",
        estimated_request_seconds=estimate,
    )

    def emit():
        publish(dict(progress, elapsed_seconds=time.monotonic() - started))

    def heartbeat():
        while not stop.wait(1):
            emit()

    emit()
    thread = threading.Thread(target=heartbeat)
    thread.start()
    try:
        value = action()
    except BaseException:
        progress["state"] = "interrupted"
        raise
    else:
        progress["state"] = "complete"
        return value
    finally:
        stop.set()
        thread.join()
        emit()


def run(config, report_path):
    result = dict(
        version=1,
        phase="preparing",
        results={},
        cleanup=None,
        workload=dict(
            engines=["loom", "vulkan"],
            warmup_requests=1,
            samples_per_engine=3,
            max_output_tokens=64,
            description="One 64-token warmup and three measured requests per engine; early stops may return fewer tokens.",
        ),
    )
    started = time.monotonic()

    def save():
        result["elapsed_seconds"] = time.monotonic() - started
        functional.atomic_json(report_path, result)

    def progress(value):
        result["progress"] = value
        save()

    save()
    try:
        binary = Path(config["llama_server"]).resolve(strict=True)
        options = dict(config["options"])
        if options["context_capacity"] != 1024 or options["prefill_capacity"] != 256:
            raise ValueError("First benchmark requires context1024/prefill256")
        with benchmark_directory(config["scratch"], result, save) as root:
            package = serve.export_package(
                config["converter"], config["selection"], root / "package", options
            )
            result["package"] = serve.package_identity(package.parent)
            result["cache_policy"] = dict(
                session_cache_capacity=0,
                prefix_cache_capacity=0,
                max_sessions=1,
                fresh_history_per_sample=True,
            )
            measurements, preflight = {}, config.get("accepted_preflight", {})
            result["partial_measurements"] = measurements
            native_status = None
            messages = None
            canonical = None
            for engine in ("loom", "vulkan"):
                result.update(phase="waiting_for_gpu", current_stage=engine)
                save()
                with functional.gpu_lease(config["gpu_lock"]):
                    kind = serve.Session if engine == "loom" else VulkanSession
                    model = (
                        package
                        if engine == "loom"
                        else config["selection"]["weights"][0]["path"]
                    )
                    with kind(
                        config["serve"] if engine == "loom" else str(binary),
                        model,
                        root / engine,
                        options.get("timeout", 300),
                        (
                            options
                            if engine == "loom"
                            else dict(options, loom_device_status=native_status)
                        ),
                    ) as session:
                        if engine == "loom":
                            native_status = session.status
                        if engine not in preflight:
                            preflight[engine] = functional.probe(
                                session,
                                "short_answer",
                                expected=config.get("short_expected", 4),
                            )
                        if preflight[engine]["state"] != "pass":
                            result["results"]["benchmark"] = dict(
                                state="needs_review",
                                reason_code="preflight_review",
                                preflight=preflight,
                                replies=[
                                    r
                                    for value in preflight.values()
                                    for r in value["replies"]
                                ],
                                diagnostic=f"{engine} short-answer needs review; no measurements accepted",
                            )
                            break
                        if messages is None:
                            # Calibrate the shared user input once; report exact rendered
                            # Vulkan bytes and observed token counts, without claiming ID parity.
                            for records in range(80):
                                candidate = [
                                    functional.message(
                                        "Neutral records: "
                                        + "stone field. " * records
                                        + "\nWrite integers from 1 through 100 in order, separated by spaces. No other words."
                                    )
                                ]
                                count = session.count(candidate)
                                if 240 <= count <= 272:
                                    messages = candidate
                                    break
                            if messages is None:
                                raise ValueError(
                                    "Cannot construct the selected prompt token band"
                                )
                        if engine == "vulkan":
                            canonical = session.rendered(messages)
                        result.update(phase="checking", current_stage=engine)
                        save()
                        samples = []
                        measurements[engine] = dict(
                            samples=samples, state="partial", qualified=False
                        )
                        save()
                        warmup = tracked_request(
                            lambda: session.complete(messages, 64),
                            progress,
                            engine,
                            "warmup",
                        )
                        estimate = warmup["request_ms"] / 1000
                        for index in range(1, 4):
                            reply = tracked_request(
                                lambda: sample(session, messages, engine),
                                progress,
                                engine,
                                "sample",
                                index,
                                estimate=estimate,
                            )
                            samples.append(reply)
                            save()
                        measurements[engine].update(
                            state="complete",
                            qualified=False,
                            samples=samples,
                            device=session.status,
                            server_command=session.command,
                            prefill=summarize(samples, "prefill_tps"),
                            decode=summarize(samples, "decode_tps"),
                            end_to_end_ms=summarize(samples, "request_ms"),
                            method=(
                                "pure epoch host submission-to-ready sums; inter-epoch gaps excluded"
                                if engine == "loom"
                                else "llama.cpp native prompt/predicted timing; first-selection boundary differs"
                            ),
                        )
                if engine in measurements:
                    measurements[engine]["server_exit"] = session.process.returncode
                result["partial_measurements"] = measurements
                save()
                if (
                    result["results"].get("benchmark", {}).get("state")
                    == "needs_review"
                ):
                    break
            else:
                result["results"]["benchmark"] = dict(
                    state="pass",
                    reason_code="measured",
                    measurements=measurements,
                    preflight=preflight,
                    messages=messages,
                    canonical_prompt=canonical,
                    canonical_prompt_sha256=hashlib.sha256(
                        canonical.encode()
                    ).hexdigest(),
                    diagnostic="Descriptive per-engine rates only. Token-ID/rendered-byte parity with Loom is unverified; no speedup ratios. Timing methods differ.",
                    token_identity="unverified",
                    phase_speedup=None,
                )
            result.update(phase="complete", cleanup="passed", current_stage=None)
    except BaseException as error:
        result.update(
            phase="interrupted" if isinstance(error, KeyboardInterrupt) else "error",
            error=str(error)[:8000],
        )
        result["results"]["benchmark"] = dict(
            state="fail",
            reason_code="benchmark_failed",
            diagnostic=str(error)[:8000],
            measurements=result.get("partial_measurements", {}),
        )
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    return (
        0
        if run(json.loads(args.request.read_text()), args.report)["phase"] == "complete"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
