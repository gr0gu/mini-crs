"""Unit tests for DockerRunner and ManagedContainer (mocked Docker SDK)."""

from __future__ import annotations

import io
import tarfile
import time
from types import SimpleNamespace
from typing import Any

import pytest

from mini_crs.sandbox.docker_runner import (
    DEFAULT_ASAN_OPTIONS,
    MANAGED_LABEL_KEY,
    MANAGED_LABEL_VALUE,
    DockerRunner,
)


class _FakeContainer:
    def __init__(self, cid: str = "ctr-123", name: str = "fake-ctr") -> None:
        self.id = cid
        self.name = name
        self.removed = False
        self.files: dict[str, bytes] = {}
        self.exec_calls: list[dict[str, Any]] = []
        self.exec_behavior: Any = None

    def exec_run(
        self,
        cmd: list[str],
        demux: bool = True,
        workdir: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> SimpleNamespace:
        self.exec_calls.append(
            {"cmd": cmd, "demux": demux, "workdir": workdir, "environment": environment}
        )
        if self.exec_behavior is not None:
            return self.exec_behavior(cmd, workdir, environment)
        return SimpleNamespace(exit_code=0, output=(b"x86_64\n", b""))

    def put_archive(self, path: str, data: bytes) -> bool:
        buf = io.BytesIO(data)
        with tarfile.open(fileobj=buf, mode="r:*") as tar:
            for member in tar.getmembers():
                extracted = tar.extractfile(member)
                if extracted is not None:
                    target = f"{path.rstrip('/')}/{member.name}"
                    self.files[target] = extracted.read()
        return True

    def get_archive(self, path: str) -> tuple[list[bytes], dict[str, Any]]:
        content = self.files[path]
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=path.rsplit("/", 1)[-1])
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        return [buf.getvalue()], {"size": len(content)}

    def remove(self, force: bool = False) -> None:
        self.removed = True


class _FakeContainersAPI:
    def __init__(self) -> None:
        self.run_calls: list[dict[str, Any]] = []
        self.created: list[_FakeContainer] = []

    def run(self, **kwargs: Any) -> _FakeContainer:
        self.run_calls.append(kwargs)
        ctr = _FakeContainer()
        self.created.append(ctr)
        return ctr

    def list(self, all: bool = False, filters: dict[str, Any] | None = None) -> list[_FakeContainer]:
        return list(self.created)


class _FakeImagesAPI:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.existing = existing or set()
        self.pulled: list[tuple[str, str | None]] = []

    def get(self, image: str) -> SimpleNamespace:
        from docker.errors import ImageNotFound

        if image not in self.existing:
            raise ImageNotFound(image)
        return SimpleNamespace(tags=[image])

    def pull(self, image: str, platform: str | None = None) -> None:
        self.pulled.append((image, platform))
        self.existing.add(image)


class _FakeDockerClient:
    def __init__(self, existing_images: set[str] | None = None) -> None:
        self.containers = _FakeContainersAPI()
        self.images = _FakeImagesAPI(existing_images)

    def ping(self) -> bool:
        return True

    def version(self) -> dict[str, Any]:
        return {"Version": "27.5.1", "Os": "linux", "Arch": "arm64"}

    def info(self) -> dict[str, Any]:
        return {"OSType": "linux", "Architecture": "aarch64"}


def test_start_container_sets_amd64_labels_and_cleans_up_on_exception() -> None:
    client = _FakeDockerClient(existing_images={"n132/arvo:47101-vul"})
    runner = DockerRunner(client=client)

    with pytest.raises(RuntimeError, match="boom"):
        with runner.start_container(
            image="n132/arvo:47101-vul",
            task_id="arvo:47101",
        ) as container:
            res = container.exec("uname -m", workdir="/src")
            assert res.exit_code == 0
            assert "x86_64" in res.stdout
            raise RuntimeError("boom")

    run_kwargs = client.containers.run_calls[0]
    assert run_kwargs["platform"] == "linux/amd64"
    assert run_kwargs["network_disabled"] is True
    assert run_kwargs["entrypoint"] == ["/bin/sh", "-c"]
    assert run_kwargs["command"] == ["sleep infinity"]
    assert run_kwargs["labels"] == {
        MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
        "mini_crs.task_id": "arvo:47101",
    }

    fake_ctr = client.containers.created[0]
    assert fake_ctr.removed is True
    assert fake_ctr.exec_calls[0]["environment"]["ASAN_OPTIONS"] == DEFAULT_ASAN_OPTIONS
    assert fake_ctr.exec_calls[0]["workdir"] == "/src"
    assert "timeout -k 5 120" in " ".join(fake_ctr.exec_calls[0]["cmd"])


def test_exec_container_exit_124_marks_timed_out() -> None:
    client = _FakeDockerClient(existing_images={"img:latest"})
    runner = DockerRunner(client=client)

    with runner.start_container(image="img:latest", task_id="test") as container:
        client.containers.created[0].exec_behavior = lambda *_: SimpleNamespace(
            exit_code=124, output=(b"", b"")
        )
        res = container.exec("sleep 999", timeout_sec=5)
        assert res.timed_out is True
        assert res.exit_code == 124


def test_exec_timeout_and_tar_copy_round_trip() -> None:
    client = _FakeDockerClient(existing_images={"img:latest"})
    runner = DockerRunner(client=client)

    with runner.start_container(image="img:latest", task_id="test") as container:
        payload = b"\x00\x01fuzz-seed\xff"
        container.copy_bytes_to("/tmp/poc.bin", payload)
        assert container.copy_file_from("/tmp/poc.bin") == payload

        def _slow_exec(*_: Any) -> SimpleNamespace:
            time.sleep(0.4)
            return SimpleNamespace(exit_code=0, output=(b"late", b""))

        client.containers.created[0].exec_behavior = _slow_exec
        timed_out_res = container.exec(["/out/fuzz"], timeout_sec=0.05)  # type: ignore[arg-type]
        assert timed_out_res.timed_out is True
        assert timed_out_res.exit_code == 124


def test_smoke_test_pulls_if_missing_and_prune() -> None:
    client = _FakeDockerClient(existing_images=set())
    runner = DockerRunner(client=client)

    res = runner.smoke_test("n132/arvo:47101-vul", task_id="arvo:47101", pull_if_missing=True)
    assert res.exit_code == 0
    assert client.images.pulled == [("n132/arvo:47101-vul", "linux/amd64")]
    assert client.containers.created[0].removed is True

    removed_count = runner.prune_containers()
    assert removed_count == 1
