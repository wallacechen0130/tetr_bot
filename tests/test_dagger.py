"""DAgger 資料收集與 manifest 合併測試。"""

from __future__ import annotations

from agents.random_agent import RandomAgent
from datasets.reader import DatasetReader
from scripts.aggregate_dagger import collect


def test_dagger_creates_and_appends_dataset(tmp_path):
    root = tmp_path / "dagger-ds"
    agent = RandomAgent(seed=0)

    first = collect(agent, root=root, episodes=1, beta=0.5, max_pieces=6, seed=0, show_progress=False)
    assert first["added_samples"] > 0
    assert first["total_samples"] == first["added_samples"]
    reader = DatasetReader(root)
    assert len(reader.arrays()["action"]) == first["added_samples"]

    second = collect(agent, root=root, episodes=1, beta=0.0, max_pieces=6, seed=1, show_progress=False)
    assert second["total_samples"] == first["added_samples"] + second["added_samples"]
    assert DatasetReader(root).manifest.num_samples == second["total_samples"]
    assert DatasetReader(root).arrays()["action"].shape[0] == second["total_samples"]


def test_dagger_samples_have_valid_labels(tmp_path):
    root = tmp_path / "dagger-ds"
    collect(RandomAgent(seed=1), root=root, episodes=1, beta=1.0, max_pieces=8, seed=2, show_progress=False)
    arrays = DatasetReader(root).arrays()
    mask = arrays["mask"].astype(bool)
    actions = arrays["action"].astype(int)
    assert mask.shape[1] == 80
    assert all(mask[i, action] for i, action in enumerate(actions)), "教師標籤必須落在 action mask 內"
