import json

import pytest

from quantjudge.runtime import results
from quantjudge.runtime.registry import Registry
from quantjudge.runtime.vllm_docker import DockerVLLM, VLLMSpec


@pytest.fixture
def registry(tmp_path, monkeypatch):
    # The real server uses SQLite; a file store is enough to exercise the registry logic.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    return Registry(f"file://{tmp_path}/mlruns", "test-judge")


def log_run(registry: Registry, tmp_path, name: str) -> str:
    (tmp_path / name).mkdir()
    (tmp_path / name / "weights.txt").write_text(name)
    # Set explicitly: MLflow remembers the last experiment across tests in one process.
    registry.mlflow.set_experiment("registry-test")
    with registry.mlflow.start_run(run_name=name) as run:
        registry.mlflow.log_artifacts(str(tmp_path / name), artifact_path="int8")
    return run.info.run_id


def test_register_promote_and_rollback(registry, tmp_path):
    assert registry.champion() is None
    v1 = registry.register(
        log_run(registry, tmp_path, "a"),
        "int8",
        precision="int8",
        reference_accuracy=0.71,
        batches=[1],
    )
    registry.promote(v1.version)
    assert registry.champion().version == v1.version
    assert registry.champion().reference_accuracy == pytest.approx(0.71)
    assert registry.champion().batches == [1]

    v2 = registry.register(
        log_run(registry, tmp_path, "b"),
        "int8",
        precision="fp16",
        reference_accuracy=0.74,
        batches=[1, 2],
    )
    registry.promote(v2.version)
    assert registry.champion().version == v2.version
    assert registry.get("previous").version == v1.version
    assert registry.champion().precision == "fp16"

    back = registry.rollback()
    assert back.version == v1.version
    assert registry.champion().version == v1.version
    assert registry.get("previous").version == v2.version


def test_download_a_registered_version(registry, tmp_path):
    v = registry.register(
        log_run(registry, tmp_path, "c"),
        "int8",
        precision="int8",
        reference_accuracy=0.7,
        batches=[1],
    )
    local = registry.download(v.source, tmp_path / "dl")
    assert (local / "weights.txt").read_text() == "c"


def test_rollback_without_previous_fails(registry):
    with pytest.raises(RuntimeError, match="no previous"):
        registry.rollback()


def test_results_round_trip_on_local_paths(tmp_path):
    uri = results.write(str(tmp_path), "cycle-3", {"status": "deployed", "version": 4})
    assert uri.endswith("results/cycle-3.json")
    got = results.read(str(tmp_path), "cycle-3")
    assert got["status"] == "deployed" and got["version"] == 4 and "written_at" in got
    assert results.read(str(tmp_path), "missing") is None


def test_vllm_spec_command_for_judge_and_chat():
    judge = VLLMSpec(model="/work/m", port=8101, image="vllm", name="judge")
    cmd = judge.command()
    assert cmd[cmd.index("--runner") + 1] == "pooling"
    assert cmd[cmd.index("--max-model-len") + 1] == "3072"
    chat = VLLMSpec(
        model="Qwen/Qwen2.5-1.5B-Instruct", port=8000, image="vllm", name="chat", pooling=False
    )
    assert "--runner" not in chat.command() and "--enable-prefix-caching" in chat.command()


class FakeContainers:
    def __init__(self):
        self.runs, self.removed = [], []

    def run(self, image, **kwargs):
        self.runs.append((image, kwargs))

    def get(self, name):
        import docker

        raise docker.errors.NotFound(name)


def test_docker_vllm_mounts_model_and_requests_gpu():
    pytest.importorskip("docker")
    client = type("C", (), {"containers": FakeContainers()})()
    DockerVLLM(client).start(VLLMSpec(model="/work/m", port=8101, image="img", name="judge"))
    image, kwargs = client.containers.runs[0]
    assert image == "img" and kwargs["network_mode"] == "host"
    assert kwargs["volumes"]["/work/m"]["mode"] == "ro"
    assert kwargs["device_requests"][0].capabilities == [["gpu"]]
    assert json.dumps(kwargs["command"])  # serializable command line
