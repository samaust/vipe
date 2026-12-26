import json
from pathlib import Path
from typing import Any

import huggingface_hub.hub_mixin as hub_mixin
import pytest
import torch
from huggingface_hub import PyTorchModelHubMixin
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.torch import save_file

from vipe.utils import hub

REPO_ID = "org/model"


class _Model(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(config["size"], 1, bias=False)


class _FakeHub:
    """``hf_hub_download`` with a remote repo and a local cache, which counts the online requests."""

    def __init__(self, root: Path) -> None:
        self.remote = root / "remote"
        self.cache = root / "cache"
        self.remote.mkdir()
        self.cache.mkdir()
        (self.remote / "config.json").write_text(json.dumps({"size": 3}))
        save_file({"linear.weight": torch.ones(1, 3)}, self.remote / "model.safetensors")
        self.online: list[str] = []

    def __call__(self, repo_id: str, filename: str, local_files_only: bool = False, **kwargs: Any) -> str:
        assert repo_id == REPO_ID
        path = self.cache / filename
        if not local_files_only:
            self.online.append(filename)
            path.write_bytes((self.remote / filename).read_bytes())
        if not path.exists():
            raise LocalEntryNotFoundError(f"{filename} is not cached")
        return str(path)


@pytest.fixture
def fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeHub:
    fake = _FakeHub(tmp_path)
    monkeypatch.setattr(hub, "hf_hub_download", fake)
    monkeypatch.setattr(hub_mixin, "hf_hub_download", fake)
    return fake


@pytest.mark.parametrize("cached", [[], ["config.json"], ["model.safetensors"]])
def test_model_loads_from_incomplete_cache(fake_hub: _FakeHub, cached: list[str]) -> None:
    for filename in cached:
        fake_hub(REPO_ID, filename)

    model = hub.load_model_local_first(_Model, REPO_ID)

    assert torch.equal(model.linear.weight, torch.ones(1, 3))


def test_cached_model_loads_without_network(fake_hub: _FakeHub) -> None:
    hub.load_model_local_first(_Model, REPO_ID)
    fake_hub.online.clear()

    hub.load_model_local_first(_Model, REPO_ID)

    assert fake_hub.online == []
