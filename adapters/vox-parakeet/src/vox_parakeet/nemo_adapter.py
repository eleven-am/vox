from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from vox.core.adapter import STTAdapter
from vox.core.adapter_runtime import (
    install_target_runtime_requirements,
    remove_target_runtime_paths,
)
from vox.core.adapter_runtime import (
    runtime_root as vox_runtime_root,
)
from vox.core.errors import ModelLoadError
from vox.core.process_memory import process_memory_status
from vox.core.types import (
    AdapterInfo,
    ModelFormat,
    ModelType,
    TranscribeResult,
    TranscriptSegment,
    WordTimestamp,
)
from vox.core.worker_host import WorkerError, WorkerHost
from vox_parakeet.nemo_worker import DEGRADED_OUTPUT_MARKER, RUNTIME_IMPORT_ERROR_MARKER

logger = logging.getLogger(__name__)

PARAKEET_SAMPLE_RATE = 16_000
DEFAULT_MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_VRAM_BYTES = 2_500_000_000
DEFAULT_STARTUP_TIMEOUT_SECONDS = 1800.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_RUNTIME_INSTALL_TIMEOUT_SECONDS = 3600.0
STARTUP_TIMEOUT_ENV = "VOX_PARAKEET_STARTUP_TIMEOUT_S"
REQUEST_TIMEOUT_ENV = "VOX_PARAKEET_REQUEST_TIMEOUT_S"
RUNTIME_INSTALL_TIMEOUT_ENV = "VOX_PARAKEET_RUNTIME_INSTALL_TIMEOUT_S"
WORKER_DEVICE_ENV = "VOX_PARAKEET_DEVICE"
_RUNTIME_SENTINEL = ".vox-parakeet-nemo-runtime-ready"
_RUNTIME_EXPECTED_RELATIVE_PATHS = (
    Path("nemo") / "__init__.py",
    Path("nemo") / "collections" / "asr" / "__init__.py",
)
_SHARED_APP_RUNTIME_GLOBS = (
    "torch",
    "torch-*.dist-info",
    "torchgen",
    "functorch",
    "torchaudio",
    "torchaudio-*.dist-info",
    "torio",
    "torchvision",
    "torchvision-*.dist-info",
    "triton",
    "triton-*.dist-info",
    "nvidia",
    "nvidia_*.dist-info",
    "cuda",
    "cuda_*.dist-info",
)
_SHARED_APP_RUNTIME_EXCLUDES = (
    "torch",
    "torchaudio",
    "torchvision",
    "triton",
    "cuda-python",
    "cuda-bindings",
    "cuda-pathfinder",
)
_RUNTIME_DEPENDENCIES = (
    "nemo-toolkit[asr]==2.7.3",
    "numpy>=1.26,<2",
    "pyarrow<25",
    "numba>=0.61,<0.67",
    "llvmlite>=0.44,<0.49",
    "matplotlib>=3.9,<3.10",
)
_WORKER_ENV_NAMES = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "XDG_CACHE_HOME",
    "TORCH_HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)
_WORKER_ENV_PREFIXES = ("CUDA_", "NVIDIA_", "HF_", "HUGGINGFACE_", "PYTORCH_")


def _runtime_target_dir() -> Path:
    return vox_runtime_root() / "parakeet-nemo"


def _run_install_command(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _uv_supports_excludes() -> bool:
    try:
        result = _run_install_command(["uv", "pip", "install", "--help"], 30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "--excludes" in result.stdout


def _remove_worker_local_gpu_stack(runtime_dir: Path) -> None:
    paths = {path for pattern in _SHARED_APP_RUNTIME_GLOBS for path in runtime_dir.glob(pattern)}
    remove_target_runtime_paths(runtime_dir, paths)


def _install_nemo_runtime() -> Path:
    runtime_dir = _runtime_target_dir()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    sentinel = runtime_dir / _RUNTIME_SENTINEL
    if sentinel.is_file():
        _remove_worker_local_gpu_stack(runtime_dir)
        return runtime_dir

    with tempfile.TemporaryDirectory(prefix="vox-parakeet-install-") as temp_dir:
        extra_install_args: tuple[str, ...] = ()
        if _uv_supports_excludes():
            excludes_path = Path(temp_dir) / "app-runtime-excludes.txt"
            excludes_path.write_text("\n".join(_SHARED_APP_RUNTIME_EXCLUDES) + "\n", encoding="utf-8")
            extra_install_args = ("--excludes", str(excludes_path))
        installed = install_target_runtime_requirements(
            runtime_dir,
            _RUNTIME_DEPENDENCIES,
            upgrade=False,
            timeout=_env_timeout_seconds(
                RUNTIME_INSTALL_TIMEOUT_ENV,
                DEFAULT_RUNTIME_INSTALL_TIMEOUT_SECONDS,
            ),
            expected_paths=tuple(runtime_dir / relative for relative in _RUNTIME_EXPECTED_RELATIVE_PATHS),
            installer_order=("uv",),
            extra_install_args=extra_install_args,
            install_runner=_run_install_command,
            context="Parakeet NeMo runtime install",
        )
    if not installed:
        raise RuntimeError("Failed to install Parakeet NeMo runtime dependencies.")
    _remove_worker_local_gpu_stack(runtime_dir)
    sentinel.touch()
    return runtime_dir


def _resolve_model_ref(model_path: str, source: str | None) -> tuple[str, Path | None]:
    if source:
        return source, None

    path = Path(model_path)
    if path.exists():
        if path.is_file():
            return str(path), path if path.suffix == ".nemo" else None

        nemo_files = sorted(path.rglob("*.nemo"))
        if nemo_files:
            return str(path), nemo_files[0]

    return model_path, None


def _to_numpy_audio(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _worker_python_paths(runtime_dir: Path) -> list[str]:
    import vox

    candidates = [
        str(runtime_dir),
        str(Path(vox.__file__).resolve().parents[1]),
        str(Path(__file__).resolve().parents[1]),
    ]
    paths: list[str] = []
    for candidate in candidates:
        if candidate not in paths:
            paths.append(candidate)
    return paths


def _worker_env(runtime_dir: Path, device: str) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name in _WORKER_ENV_NAMES or name.startswith(_WORKER_ENV_PREFIXES)
    }
    env["PYTHONPATH"] = os.pathsep.join(_worker_python_paths(runtime_dir))
    env[WORKER_DEVICE_ENV] = device
    return env


def _worker_argv(model_id: str, checkpoint_path: Path | None) -> list[str]:
    argv = [sys.executable, "-m", "vox_parakeet.nemo_worker", "--model-id", model_id]
    if checkpoint_path is not None:
        argv.extend(["--checkpoint", str(checkpoint_path)])
    return argv


def _env_timeout_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number of seconds, got {raw!r}") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be positive, got {raw!r}")
    return value


class ParakeetNemoAdapter(STTAdapter):
    def __init__(self) -> None:
        self._host: WorkerHost | None = None
        self._model_id: str = DEFAULT_MODEL_ID
        self._device: str = "cuda"
        self._lock = threading.RLock()
        self._worker_memory: dict[str, Any] = {}
        self._worker_argv_value: list[str] | None = None
        self._worker_env_value: dict[str, str] | None = None
        self._worker_startup_timeout = DEFAULT_STARTUP_TIMEOUT_SECONDS
        self._worker_started_at = 0.0
        self._worker_request_count = 0
        self._worker_recycle_count = 0

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            name="parakeet-stt-nemo",
            type=ModelType.STT,
            architectures=("parakeet-stt-nemo", "parakeet", "parakeet-nemo", "parakeet-tdt"),
            default_sample_rate=PARAKEET_SAMPLE_RATE,
            supported_formats=(ModelFormat.PYTORCH,),
            supports_streaming=False,
            supports_word_timestamps=True,
            supports_language_detection=True,
            supported_languages=(),
        )

    def prepare_runtime(self) -> None:
        _install_nemo_runtime()

    def load(self, model_path: str, device: str, **kwargs: Any) -> None:
        with self._lock:
            if self._host is not None:
                if self._host.alive:
                    return
                self._host.close()
                self._host = None

            if device not in ("cuda", "auto"):
                raise RuntimeError("Parakeet NeMo is a CUDA-backed adapter and requires device='cuda' or 'auto'")
            self._device = "cuda"
            source = kwargs.pop("_source", None)
            self._model_id, checkpoint_path = _resolve_model_ref(model_path, source)
            runtime_dir = _install_nemo_runtime()
            self._worker_argv_value = _worker_argv(self._model_id, checkpoint_path)
            self._worker_env_value = _worker_env(runtime_dir, self._device)
            self._worker_startup_timeout = _env_timeout_seconds(STARTUP_TIMEOUT_ENV, DEFAULT_STARTUP_TIMEOUT_SECONDS)
            try:
                self._start_worker_locked()
            except ModelLoadError as error:
                if RUNTIME_IMPORT_ERROR_MARKER in str(error):
                    logger.warning(
                        "Parakeet NeMo runtime failed to import inside the worker; clearing runtime sentinel "
                        "so the next load() reinstalls it"
                    )
                    (runtime_dir / _RUNTIME_SENTINEL).unlink(missing_ok=True)
                raise

    def _start_worker_locked(self) -> None:
        if self._worker_argv_value is None or self._worker_env_value is None:
            raise RuntimeError("Parakeet NeMo worker configuration is unavailable")
        logger.info("Loading Parakeet NeMo model: %s (device=%s)", self._model_id, self._device)
        start = time.perf_counter()
        host = WorkerHost(
            self._worker_argv_value,
            env=self._worker_env_value,
            name="parakeet-nemo",
            startup_timeout=self._worker_startup_timeout,
        )
        self._host = host
        self._worker_started_at = time.monotonic()
        self._worker_request_count = 0
        self._worker_memory = process_memory_status(pid=host.pid)
        logger.info("Parakeet NeMo model loaded in %.2fs", time.perf_counter() - start)

    def _close_host_locked(self, host: WorkerHost) -> None:
        if self._host is host:
            self._host = None
        try:
            host.close()
        except Exception:
            logger.exception("Failed to close quarantined Parakeet NeMo worker")

    def _recover_and_retry_locked(
        self,
        *,
        failed_host: WorkerHost,
        payload: dict[str, Any],
        timeout: float,
        trigger: str,
    ) -> dict[str, Any]:
        logger.error("Recycling Parakeet NeMo worker after %s", trigger)
        self._worker_recycle_count += 1
        self._close_host_locked(failed_host)
        try:
            self._start_worker_locked()
        except Exception as error:
            raise RuntimeError("Parakeet NeMo recovery could not start a replacement worker") from error

        replacement = self._host
        if replacement is None:
            raise RuntimeError("Parakeet NeMo recovery did not create a replacement worker")
        try:
            response = replacement.request(payload, timeout=timeout)
        except WorkerError as error:
            self._close_host_locked(replacement)
            raise RuntimeError("Parakeet NeMo replacement worker failed during recovery retry") from error

        self._worker_request_count += 1
        retry_degradation = response.get("degraded")
        if isinstance(retry_degradation, dict) and retry_degradation.get("marker") == DEGRADED_OUTPUT_MARKER:
            logger.critical("Replacement Parakeet NeMo worker also produced degraded output: %s", retry_degradation)
            self._close_host_locked(replacement)
            raise RuntimeError("Parakeet NeMo remained degraded after one worker recycle")
        return response

    def _request_with_recovery_locked(self, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], str]:
        with self._lock:
            host = self._host
            if host is None:
                raise RuntimeError("Parakeet NeMo model is not loaded — call load() first")
            if not host.alive:
                response = self._recover_and_retry_locked(
                    failed_host=host,
                    payload=payload,
                    timeout=timeout,
                    trigger="worker was not alive before request",
                )
                return response, self._model_id
            try:
                response = host.request(payload, timeout=timeout)
            except WorkerError as error:
                response = self._recover_and_retry_locked(
                    failed_host=host,
                    payload=payload,
                    timeout=timeout,
                    trigger=f"worker failure: {error}",
                )
                return response, self._model_id
            self._worker_request_count += 1
            degradation = response.get("degraded")
            if not isinstance(degradation, dict) or degradation.get("marker") != DEGRADED_OUTPUT_MARKER:
                return response, self._model_id

            response = self._recover_and_retry_locked(
                failed_host=host,
                payload=payload,
                timeout=timeout,
                trigger=f"degraded output: {degradation}",
            )
            return response, self._model_id

    def unload(self) -> None:
        with self._lock:
            host = self._host
            self._host = None
            self._model_id = DEFAULT_MODEL_ID
            self._device = "cuda"
            self._worker_memory = {}
            self._worker_argv_value = None
            self._worker_env_value = None
            self._worker_startup_timeout = DEFAULT_STARTUP_TIMEOUT_SECONDS
            self._worker_started_at = 0.0
            self._worker_request_count = 0
            self._worker_recycle_count = 0
            if host is not None:
                host.close()
        logger.info("Parakeet NeMo adapter unloaded")

    @property
    def is_loaded(self) -> bool:
        host = self._host
        return host is not None and host.alive

    def transcribe(
        self,
        audio: NDArray[np.float32],
        *,
        language: str | None = None,
        word_timestamps: bool = False,
        initial_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> TranscribeResult:
        with self._lock:
            host = self._host
            if host is None:
                raise RuntimeError("Parakeet NeMo model is not loaded — call load() first")
            loaded_model_id = self._model_id

        if initial_prompt:
            logger.warning("Parakeet NeMo does not use initial_prompt; ignoring it")
        if temperature not in (0, 0.0):
            logger.warning("Parakeet NeMo ignores temperature=%s", temperature)
        if language and language not in ("auto", "en", "en-us", "en-gb"):
            logger.warning("Parakeet NeMo auto-detects language; ignoring language=%s", language)

        audio = _to_numpy_audio(audio)
        if audio.size == 0:
            return TranscribeResult(text="", segments=(), language=language, duration_ms=0, model=loaded_model_id)

        duration_ms = int(len(audio) / PARAKEET_SAMPLE_RATE * 1000)

        temp_write_start = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio, PARAKEET_SAMPLE_RATE)
            temp_path = Path(tmp.name)
        temp_write_ms = int((time.perf_counter() - temp_write_start) * 1000)

        try:
            request_start = time.perf_counter()
            response, model_id = self._request_with_recovery_locked(
                {
                    "op": "transcribe",
                    "path": str(temp_path),
                    "word_timestamps": word_timestamps,
                    "duration_ms": duration_ms,
                },
                _env_timeout_seconds(REQUEST_TIMEOUT_ENV, DEFAULT_REQUEST_TIMEOUT_SECONDS),
            )
            request_ms = int((time.perf_counter() - request_start) * 1000)
        finally:
            temp_path.unlink(missing_ok=True)

        worker_memory = response.get("memory")
        if isinstance(worker_memory, dict):
            self._worker_memory = dict(worker_memory)

        text = str(response["text"])
        detected_language = language or response.get("language")

        if word_timestamps:
            words = tuple(
                WordTimestamp(
                    word=str(entry["word"]),
                    start_ms=int(entry["start_ms"]),
                    end_ms=int(entry["end_ms"]),
                )
                for entry in response.get("words") or ()
            )
            segments = (
                (
                    TranscriptSegment(
                        text=text,
                        start_ms=0,
                        end_ms=duration_ms,
                        words=words,
                        language=detected_language,
                    ),
                )
                if text
                else ()
            )
        else:
            segments = (
                (
                    TranscriptSegment(
                        text=text,
                        start_ms=0,
                        end_ms=duration_ms,
                        language=detected_language,
                    ),
                )
                if text
                else ()
            )

        logger.info(
            "Parakeet NeMo transcribed %dms audio temp_write_ms=%d request_ms=%d chars=%d",
            duration_ms,
            temp_write_ms,
            request_ms,
            len(text),
        )
        return TranscribeResult(
            text=text,
            segments=segments,
            language=detected_language,
            duration_ms=duration_ms,
            model=model_id,
        )

    def memory_status(self) -> dict[str, Any]:
        host = self._host
        if host is None or not host.alive:
            return {"worker_alive": False, "worker_recycle_count": self._worker_recycle_count}
        current = process_memory_status(pid=host.pid)
        status = {
            "worker_alive": True,
            **self._worker_memory,
            "pid": current["pid"],
            "rss_bytes": current["rss_bytes"],
            "peak_rss_bytes": current["peak_rss_bytes"],
            "worker_age_seconds": max(0.0, time.monotonic() - self._worker_started_at),
            "worker_request_count": self._worker_request_count,
            "worker_recycle_count": self._worker_recycle_count,
        }
        return status

    def estimate_vram_bytes(self, **kwargs: Any) -> int:
        return DEFAULT_VRAM_BYTES
