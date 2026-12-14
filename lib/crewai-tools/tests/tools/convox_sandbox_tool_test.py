from __future__ import annotations

import base64
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from crewai_tools import ConvoxExecTool, ConvoxFileTool, ConvoxPythonTool
from crewai_tools.tools.convox_sandbox_tool.convox_base_tool import ConvoxBaseTool


class FakeNotFound(Exception):
    pass


@dataclass
class FakeArtifacts:
    stdout: str

    def model_dump(self) -> dict[str, Any]:
        return {"stdout": self.stdout, "charts": []}


@dataclass
class FakeProcess:
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    exit_code: int = 0
    result: str = "ok\n"
    timed_out: bool = False
    truncated: bool = False

    def exec(self, command: str, **kwargs: Any) -> Any:
        self.calls.append((command, kwargs))
        return SimpleNamespace(
            exit_code=self.exit_code,
            result=self.result,
            timed_out=self.timed_out,
            truncated=self.truncated,
            artifacts=None,
        )

    def code_run(self, code: str, params: Any = None, timeout: int | None = None) -> Any:
        self.calls.append((code, {"params": params, "timeout": timeout}))
        return SimpleNamespace(
            exit_code=0, result="45\n", timed_out=False, truncated=False, artifacts=FakeArtifacts(stdout="45\n")
        )


@dataclass
class FakeFS:
    files: dict[str, bytes] = field(default_factory=dict)
    folders: list[tuple[str, str]] = field(default_factory=list)

    def upload_file(self, data: bytes, path: str) -> None:
        self.files[path] = data

    def download_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FakeNotFound(path)
        return self.files[path]

    def get_file_info(self, path: str) -> Any:
        if path not in self.files:
            raise FakeNotFound(path)
        return SimpleNamespace(
            name=path.rsplit("/", 1)[-1], path=path, size=len(self.files[path]), permissions="0644",
            is_dir=False, is_symlink=False, mod_time="2026-11-06T00:00:00Z", owner="convox", group="convox",
        )

    def list_files(self, path: str) -> list[Any]:
        return [self.get_file_info(p) for p in sorted(self.files) if p.rsplit("/", 1)[0] == path]

    def delete_file(self, path: str, recursive: bool = False) -> None:
        self.files.pop(path, None)

    def create_folder(self, path: str, mode: str) -> None:
        self.folders.append((path, mode))

    def move_files(self, source: str, destination: str) -> None:
        self.files[destination] = self.files.pop(source)

    def find_files(self, path: str, pattern: str) -> list[Any]:
        return [
            SimpleNamespace(file=p, line=1, content=d.decode())
            for p, d in self.files.items()
            if pattern.encode() in d
        ]

    def search_files(self, path: str, pattern: str) -> Any:
        return SimpleNamespace(files=[p for p in self.files if p.endswith(pattern.lstrip("*"))])

    def set_file_permissions(self, path: str, **kwargs: str) -> None:
        self.permissions = (path, kwargs)

    def replace_in_files(self, files: list[str], pattern: str, new_value: str) -> list[Any]:
        return [SimpleNamespace(file=f, success=f in self.files, error=None) for f in files]


@dataclass
class FakeSandbox:
    id: str
    process: FakeProcess = field(default_factory=FakeProcess)
    fs: FakeFS = field(default_factory=FakeFS)
    deleted: bool = False

    def delete(self, timeout: float | None = None) -> None:
        self.deleted = True


class FakeClient:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.created: list[FakeSandbox] = []
        self.create_params: list[Any] = []

    def create(self, params: Any = None, timeout: float = 60) -> FakeSandbox:
        self.create_params.append(params)
        sandbox = FakeSandbox(id=f"sb-{len(self.created) + 1}")
        self.created.append(sandbox)
        return sandbox

    def get(self, id_or_name: str) -> FakeSandbox:
        return FakeSandbox(id=id_or_name)


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    clients: list[FakeClient] = []

    def make_client(config: Any) -> FakeClient:
        client = FakeClient(config)
        clients.append(client)
        return client

    sdk = {
        "Convox": make_client,
        "ConvoxConfig": lambda **kw: kw,
        "ConvoxNotFoundError": FakeNotFound,
        "CreateSandboxFromSnapshotParams": lambda **kw: kw,
        "clients": clients,
    }
    monkeypatch.setattr(ConvoxBaseTool, "_sdk_cache", sdk)
    monkeypatch.setattr("atexit.register", lambda fn: None)
    return sdk


def test_ephemeral_creates_and_deletes_per_call(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxExecTool(deploy_key="key")
    first = tool.run(command="echo hi")
    tool.run(command="echo again")

    client = fake_sdk["clients"][0]
    assert first == {"exit_code": 0, "result": "ok\n", "timed_out": False, "truncated": False, "artifacts": None}
    assert len(client.created) == 2
    assert all(sb.deleted for sb in client.created)
    assert tool.active_sandbox_id is None


def test_config_comes_from_fields(fake_sdk: dict[str, Any]) -> None:
    ConvoxExecTool(deploy_key="key", api_url="https://console.test", target="m-1").run(command="true")
    assert fake_sdk["clients"][0].config == {
        "source": "crewai-tools",
        "deploy_key": "key",
        "api_url": "https://console.test",
        "target": "m-1",
    }


def test_config_falls_back_to_env(fake_sdk: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONVOX_DEPLOY_KEY", "env-key")
    monkeypatch.setenv("CONVOX_TARGET", "rack-1")
    ConvoxExecTool().run(command="true")
    assert fake_sdk["clients"][0].config["deploy_key"] == "env-key"
    assert fake_sdk["clients"][0].config["target"] == "rack-1"


def test_persistent_reuses_one_sandbox_until_close(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxExecTool(deploy_key="key", persistent=True)
    tool.run(command="pip install httpx")
    tool.run(command="python -c 'import httpx'")

    client = fake_sdk["clients"][0]
    assert len(client.created) == 1
    assert tool.active_sandbox_id == "sb-1"
    assert not client.created[0].deleted

    tool.close()
    assert client.created[0].deleted
    assert tool.active_sandbox_id is None


def test_attach_never_deletes(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxFileTool(deploy_key="key", sandbox_id="my-sandbox")
    tool.run(action="write", path="/home/convox/a.txt", content="x")
    assert fake_sdk["clients"][0].created == []
    assert tool.active_sandbox_id == "my-sandbox"


def test_create_params_are_forwarded(fake_sdk: dict[str, Any]) -> None:
    ConvoxExecTool(deploy_key="key", create_params={"language": "python", "labels": {"owner": "crew"}}).run(
        command="true"
    )
    assert fake_sdk["clients"][0].create_params == [{"language": "python", "labels": {"owner": "crew"}}]


def test_exec_passes_arguments(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxExecTool(deploy_key="key", persistent=True)
    tool.run(command="make", cwd="/home/convox", env={"A": "1"}, timeout=30)
    sandbox = fake_sdk["clients"][0].created[0]
    assert sandbox.process.calls == [("make", {"cwd": "/home/convox", "env": {"A": "1"}, "timeout": 30})]


def test_exec_reports_timeouts_and_truncation(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxExecTool(deploy_key="key", persistent=True)
    tool.run(command="true")
    process = fake_sdk["clients"][0].created[0].process
    process.exit_code, process.timed_out, process.truncated = 124, True, True
    result = tool.run(command="sleep 60", timeout=1)
    assert result["exit_code"] == 124
    assert result["timed_out"] is True
    assert result["truncated"] is True


def test_python_tool_builds_code_run_params(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxPythonTool(deploy_key="key", persistent=True)
    result = tool.run(code="print(sum(range(10)))")
    assert result == {
        "exit_code": 0,
        "result": "45\n",
        "timed_out": False,
        "truncated": False,
        "artifacts": {"stdout": "45\n", "charts": []},
    }

    tool.run(code="import sys; print(sys.argv)", argv=["a"], env={"B": "2"}, timeout=5)
    _, kwargs = fake_sdk["clients"][0].created[0].process.calls[-1]
    assert kwargs["timeout"] == 5
    assert kwargs["params"].argv == ["a"]
    assert kwargs["params"].env == {"B": "2"}


def test_file_tool_read_write_and_binary(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxFileTool(deploy_key="key", persistent=True)
    assert tool.run(action="write", path="/home/convox/a.txt", content="héllo") == {
        "status": "written",
        "path": "/home/convox/a.txt",
        "bytes": len("héllo".encode()),
    }
    assert tool.run(action="read", path="/home/convox/a.txt")["content"] == "héllo"

    raw = bytes(range(256))
    tool.run(action="write", path="/home/convox/b.bin", content=base64.b64encode(raw).decode(), binary=True)
    read = tool.run(action="read", path="/home/convox/b.bin")
    assert read["encoding"] == "base64"
    assert base64.b64decode(read["content"]) == raw


def test_file_tool_append_uses_a_server_side_concat(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxFileTool(deploy_key="key", persistent=True)
    tool.run(action="write", path="/home/convox/big.txt", content="")
    result = tool.run(action="append", path="/home/convox/big.txt", content="chunk")
    assert result["status"] == "appended"
    assert result["appended_bytes"] == 5
    command, _ = fake_sdk["clients"][0].created[0].process.calls[-1]
    assert command.startswith("cat /tmp/.crewai-append-")
    assert ">> /home/convox/big.txt" in command


def test_file_tool_exists_and_metadata(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxFileTool(deploy_key="key", persistent=True)
    assert tool.run(action="exists", path="/home/convox/missing") == {"path": "/home/convox/missing", "exists": False}
    tool.run(action="write", path="/home/convox/a.py", content="TODO: x")
    assert tool.run(action="exists", path="/home/convox/a.py")["exists"] is True
    info = tool.run(action="info", path="/home/convox/a.py")
    assert info["permissions"] == "0644"
    assert info["size"] == 7
    assert [e["name"] for e in tool.run(action="list", path="/home/convox")["entries"]] == ["a.py"]


def test_file_tool_other_actions(fake_sdk: dict[str, Any]) -> None:
    tool = ConvoxFileTool(deploy_key="key", persistent=True)
    tool.run(action="write", path="/home/convox/a.py", content="TODO: x")
    assert tool.run(action="mkdir", path="/home/convox/src") == {"status": "created", "path": "/home/convox/src", "mode": "0755"}
    assert tool.run(action="find", path="/home/convox", pattern="TODO")["matches"][0]["file"] == "/home/convox/a.py"
    assert tool.run(action="search", path="/home/convox", pattern="*.py")["files"] == ["/home/convox/a.py"]
    assert tool.run(action="chmod", path="/home/convox/a.py", mode="755")["mode"] == "755"
    replaced = tool.run(action="replace", paths=["/home/convox/a.py"], pattern="TODO", replacement="DONE")
    assert replaced["results"][0]["success"] is True
    assert tool.run(action="move", path="/home/convox/a.py", destination="/home/convox/b.py")["to"] == "/home/convox/b.py"
    assert tool.run(action="delete", path="/home/convox/b.py") == {"status": "deleted", "path": "/home/convox/b.py"}


def test_file_tool_validates_action_arguments() -> None:
    from crewai_tools.tools.convox_sandbox_tool.convox_file_tool import ConvoxFileToolSchema

    with pytest.raises(ValueError, match="requires 'path'"):
        ConvoxFileToolSchema(action="read")
    with pytest.raises(ValueError, match="requires 'destination'"):
        ConvoxFileToolSchema(action="move", path="/a")
    with pytest.raises(ValueError, match="at least one of"):
        ConvoxFileToolSchema(action="chmod", path="/a")


def test_missing_sdk_has_a_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    monkeypatch.setattr(ConvoxBaseTool, "_sdk_cache", {})
    real_import = builtins.__import__

    def no_convox(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "convox_sandbox":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_convox)
    with pytest.raises(ImportError, match="pip install convox-sandbox"):
        ConvoxExecTool(deploy_key="key").run(command="true")
