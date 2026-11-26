"""Docker SDK sandbox manager for CyberGym-E2E / ARVO linux/amd64 containers."""

from __future__ import annotations

import io
import posixpath
import shlex
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

import docker
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from pydantic import BaseModel

MANAGED_LABEL_KEY = "managed_by"
MANAGED_LABEL_VALUE = "mini-crs"
DEFAULT_ASAN_OPTIONS = "detect_leaks=0:abort_on_error=1:symbolize=1"


class DockerSandboxError(RuntimeError):
    """Raised when Docker operations fail unexpectedly."""


class ExecResult(BaseModel):
    """Result from executing a command inside a ManagedContainer."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_sec: float = 0.0


class DockerStatus(BaseModel):
    """Docker daemon connectivity and host architecture summary."""

    available: bool
    server_version: str | None = None
    os_type: str | None = None
    architecture: str | None = None
    error: str | None = None


def _decode_stream(chunk: bytes | str | None) -> str:
    if chunk is None:
        return ""
    if isinstance(chunk, str):
        return chunk
    return chunk.decode("utf-8", errors="replace")


class ManagedContainer:
    """Context-managed Docker container wrapper with timeout exec and tar copy helpers."""

    def __init__(self, container: Any, default_env: dict[str, str] | None = None) -> None:
        self._container = container
        self._default_env = dict(default_env or {})

    @property
    def id(self) -> str:
        return str(getattr(self._container, "id", ""))

    @property
    def name(self) -> str:
        return str(getattr(self._container, "name", ""))

    def __enter__(self) -> ManagedContainer:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_and_remove()

    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | int = 120,
    ) -> ExecResult:
        """Execute a command in the container with ASan defaults and timeout enforcement."""
        container_timeout_active = isinstance(command, str) and timeout_sec >= 1
        if container_timeout_active:
            secs = max(1, int(timeout_sec))
            wrapped = (
                "if command -v timeout >/dev/null 2>&1; then "
                f"timeout -k 5 {secs} /bin/bash -lc {shlex.quote(command)}; "
                f"else {command}; fi"
            )
            cmd: list[str] = ["/bin/bash", "-lc", wrapped]
            future_timeout = float(timeout_sec) + 10.0
        elif isinstance(command, str):
            cmd = ["/bin/bash", "-lc", command]
            future_timeout = float(timeout_sec)
        else:
            cmd = list(command)
            future_timeout = float(timeout_sec)

        merged_env: dict[str, str] = {"ASAN_OPTIONS": DEFAULT_ASAN_OPTIONS}
        merged_env.update(self._default_env)
        if env:
            merged_env.update(env)

        start = time.monotonic()

        def _run() -> tuple[int, tuple[bytes | None, bytes | None]]:
            result = self._container.exec_run(
                cmd=cmd,
                demux=True,
                workdir=workdir,
                environment=merged_env,
            )
            exit_code = int(result.exit_code if result.exit_code is not None else -1)
            output = result.output
            if isinstance(output, tuple) and len(output) == 2:
                return exit_code, (output[0], output[1])
            return exit_code, (output, b"")

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run)
        try:
            exit_code, (out_bytes, err_bytes) = future.result(timeout=future_timeout)
            duration = round(time.monotonic() - start, 3)
            timed_out = container_timeout_active and exit_code == 124
            return ExecResult(
                exit_code=exit_code,
                stdout=_decode_stream(out_bytes),
                stderr=_decode_stream(err_bytes),
                timed_out=timed_out,
                duration_sec=duration,
            )
        except FuturesTimeoutError:
            future.cancel()
            duration = round(time.monotonic() - start, 3)
            return ExecResult(
                exit_code=124,
                stdout="",
                stderr=f"Command timed out after {timeout_sec}s",
                timed_out=True,
                duration_sec=duration,
            )
        except DockerException as exc:
            raise DockerSandboxError(f"Container exec failed: {exc}") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def copy_bytes_to(self, container_path: str, data: bytes, mode: int = 0o644) -> None:
        """Write raw bytes to `container_path` inside the container via tar stream."""
        parent_dir = posixpath.dirname(container_path) or "/"
        filename = posixpath.basename(container_path)
        if not filename:
            raise ValueError(f"Invalid target file path inside container: {container_path}")

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=filename)
            info.size = len(data)
            info.mode = mode
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(data))
        buf.seek(0)

        try:
            ok = self._container.put_archive(parent_dir, buf.getvalue())
            if not ok:
                raise DockerSandboxError(
                    f"Docker put_archive returned False for {container_path}"
                )
        except DockerException as exc:
            raise DockerSandboxError(f"Failed copying bytes to {container_path}: {exc}") from exc

    def copy_file_from(self, container_path: str) -> bytes:
        """Read a file from `container_path` inside the container via tar stream."""
        try:
            stream, _ = self._container.get_archive(container_path)
        except DockerException as exc:
            raise DockerSandboxError(
                f"Failed copying file from {container_path}: {exc}"
            ) from exc

        buf = io.BytesIO()
        for chunk in stream:
            buf.write(chunk)
        buf.seek(0)

        with tarfile.open(fileobj=buf, mode="r:*") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    extracted = tar.extractfile(member)
                    if extracted is not None:
                        return extracted.read()
        raise DockerSandboxError(f"No regular file found in archive for {container_path}")

    def stop_and_remove(self) -> None:
        """Best-effort force removal of the underlying container."""
        try:
            self._container.remove(force=True)
        except (NotFound, APIError, DockerException):
            pass


class DockerRunner:
    """Manages CyberGym-E2E / ARVO containers with `linux/amd64` enforcement."""

    def __init__(
        self,
        default_platform: str = "linux/amd64",
        client: Any | None = None,
    ) -> None:
        self.default_platform = default_platform
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                self._client = docker.from_env()
            except DockerException as exc:
                raise DockerSandboxError(f"Unable to connect to Docker daemon: {exc}") from exc
        return self._client

    def check_docker(self) -> DockerStatus:
        """Ping Docker daemon and inspect server version and architecture."""
        try:
            client = self._get_client()
            client.ping()
            version_info = client.version() or {}
            info = client.info() or {}
            return DockerStatus(
                available=True,
                server_version=str(version_info.get("Version") or ""),
                os_type=str(info.get("OSType") or version_info.get("Os") or ""),
                architecture=str(info.get("Architecture") or version_info.get("Arch") or ""),
            )
        except (DockerException, DockerSandboxError) as exc:
            return DockerStatus(available=False, error=str(exc))

    def image_exists(self, image: str) -> bool:
        """Return True if `image` is present locally."""
        client = self._get_client()
        try:
            client.images.get(image)
            return True
        except ImageNotFound:
            return False
        except DockerException as exc:
            raise DockerSandboxError(f"Failed checking image {image}: {exc}") from exc

    def pull_image(self, image: str, platform: str | None = None) -> None:
        """Pull `image` for the target platform (defaults to `linux/amd64`)."""
        client = self._get_client()
        resolved_platform = platform or self.default_platform
        try:
            client.images.pull(image, platform=resolved_platform)
        except DockerException as exc:
            raise DockerSandboxError(
                f"Failed pulling image {image} ({resolved_platform}): {exc}"
            ) from exc

    def start_container(
        self,
        image: str,
        task_id: str = "manual",
        platform: str | None = None,
        mem_limit: str | None = None,
        network_disabled: bool = True,
        pull_if_missing: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> ManagedContainer:
        """Start a detached long-lived sandbox container with managed labels."""
        client = self._get_client()
        resolved_platform = platform or self.default_platform

        if pull_if_missing and not self.image_exists(image):
            self.pull_image(image, platform=resolved_platform)

        run_kwargs: dict[str, Any] = {
            "image": image,
            "platform": resolved_platform,
            "entrypoint": ["/bin/sh", "-c"],
            "command": ["sleep infinity"],
            "detach": True,
            "network_disabled": network_disabled,
            "labels": {
                MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
                "mini_crs.task_id": task_id,
            },
        }
        if mem_limit:
            run_kwargs["mem_limit"] = mem_limit

        try:
            container = client.containers.run(**run_kwargs)
        except DockerException as exc:
            raise DockerSandboxError(
                f"Failed starting container for {image} ({resolved_platform}): {exc}"
            ) from exc

        return ManagedContainer(container=container, default_env=extra_env)

    def smoke_test(
        self,
        image: str,
        task_id: str = "smoke-test",
        platform: str | None = None,
        pull_if_missing: bool = False,
    ) -> ExecResult:
        """Boot one container, verify uname/layout, and clean it up automatically."""
        with self.start_container(
            image=image,
            task_id=task_id,
            platform=platform,
            pull_if_missing=pull_if_missing,
        ) as container:
            return container.exec("uname -m && ls -ld /src /out 2>&1 || true")

    def prune_containers(self) -> int:
        """Force-remove all containers labeled `managed_by=mini-crs`."""
        client = self._get_client()
        try:
            containers = client.containers.list(
                all=True,
                filters={"label": f"{MANAGED_LABEL_KEY}={MANAGED_LABEL_VALUE}"},
            )
        except DockerException as exc:
            raise DockerSandboxError(f"Failed listing managed containers: {exc}") from exc

        removed = 0
        for container in containers:
            try:
                container.remove(force=True)
                removed += 1
            except (NotFound, APIError, DockerException):
                pass
        return removed
