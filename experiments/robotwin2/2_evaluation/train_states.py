"""Resolve converted RoboTwin 2.0 training episodes whose scenes are rebuilt from their seeds."""

import hashlib
import json
from pathlib import Path


def resolve_train_states(args, tasks: list[str]) -> dict:
    """Freeze the selected training episodes (and their seeds) before scheduling or resuming trials."""
    options = (args.train_dataset_root, args.train_episodes, args.train_manifest)
    if args.init_mode == "random":
        if any(value is not None for value in options):
            raise ValueError("Training data options require init_mode=train_state")
        return {}
    if args.train_manifest:
        if args.train_dataset_root is not None or args.train_episodes is not None:
            raise ValueError("Use train_manifest or train_dataset_root + train_episodes")
        manifest_path = Path(args.train_manifest).expanduser().resolve()
        entries = json.loads(manifest_path.read_text())
        base = manifest_path.parent
    else:
        if len(tasks) != 1 or args.train_dataset_root is None:
            raise ValueError("Specify one task and train_dataset_root, or train_manifest")
        entries = {tasks[0]: {"dataset_root": args.train_dataset_root, "episodes": args.train_episodes}}
        base = Path.cwd()
    selections = {}
    for task in tasks:
        entry = entries[task]
        root = (base / Path(entry["dataset_root"]).expanduser()).resolve()
        info = json.loads((root / "meta/info.json").read_text())
        provenance = json.loads((root / "meta/extras/provenance.json").read_text())
        if provenance["task"] != task:
            raise ValueError(f"{task}: dataset task does not match evaluation")
        if provenance["task_config"] != args.task_config:
            raise ValueError(f"{task}: dataset task_config {provenance['task_config']} differs from {args.task_config}")
        available = {json.loads(line)["episode_index"] for line in
                     (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()}
        ids = entry.get("episodes")
        if ids is None:
            ids = sorted(available)
        if (not ids or any(type(i) is not int or i < 0 for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"{task}: episodes must be a nonempty list of distinct nonnegative IDs")
        if set(ids) - available:
            raise ValueError(f"{task}: unknown converted episode IDs {sorted(set(ids) - available)}")
        seeds = []
        for episode_id in ids:
            scene = json.loads((root / "meta/extras" / f"episode_{episode_id:06d}" / "sim_scene.json").read_text())
            if scene["task"] != task:
                raise ValueError(f"{root}: episode {episode_id} scene does not match {task}")
            seeds.append(int(scene["seed"]))
        identity = json.dumps({"info": info, "provenance": provenance}, sort_keys=True)
        selections[task] = dict(
            dataset_root=str(root), episodes=list(ids), seeds=seeds,
            dataset_fingerprint=hashlib.sha256(identity.encode()).hexdigest(),
            control_freq=info["fps"],
        )
    return selections
