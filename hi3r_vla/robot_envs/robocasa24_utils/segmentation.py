"""One fine-region mask with a lossless lookup to parent instance IDs.

Rules describe fixture components, not tasks. Geometry names distinguish
controls sharing a body; body ancestry captures unnamed meshes on moving parts.
Opaque object meshes remain whole objects. IDs are episode-local and stable
for a fixed model, independent of simulator state or camera visibility.
"""
import re

import numpy as np


SEGMENTATION_CONTRACT = {
    "schema_version": 2,
    "mask_level": "fine_region",
    "mask_dtype": "uint16",
    "background_id": 0,
    "render_geom_groups": [1],
    "metadata_file": "instances.json",
    "parent_lookup": "fine_to_parent",
}


def _local(name, parent):
    return (name or "").removeprefix(parent + "_").lower()


def _named_part(cls, geom, bodies):
    """Return a component key and category from known fixture naming schemes."""
    names = [geom, *bodies]
    cabinet = cls in {"Drawer", "SingleCabinet", "HingeCabinet", "PanelCabinet", "OpenCabinet"}
    if cabinet:
        side = next((side for side in ("left", "right")
                     if any(side + "_door" in n or "hinge" + side + "door" in n for n in names)), "")
        prefix = side + "_" if side else ""
        if any("handle" in n for n in names):
            return prefix + "handle", "handle"
        if any("door" in n for n in names):
            return prefix + ("front" if cls == "Drawer" else "door"), "front" if cls == "Drawer" else "door"
        if cls == "Drawer" and any(n.startswith("inner_") for n in names):
            return "box", "box"
        if any(n.startswith("shelf") for n in names):
            return "shelf", "shelf"
    if cls == "Sink":
        # Check handle before spout: handle bodies can descend from the spout.
        for token, label in (("handle", "faucet_handle"), ("spout", "spout")):
            if any(token in n for n in names):
                return label, label
    if cls in {"Stove", "Stovetop", "Oven"}:
        for token in ("knob", "burner"):
            for name in names:
                match = re.match(rf"({token}(?:_(?:front|rear|left|right|center))*)", name)
                if match:
                    return match[1], token
    if cls in {"Microwave", "CoffeeMachine", "Stove", "Oven", "Fridge", "Dishwasher"}:
        for name in names:
            match = re.search(r"(?:^|_)((?:start_|stop_|power_)?button)(?:_|$)", name)
            if match:
                return match[1], match[1]
        for token in ("handle", "door", "tray", "spout", "rack"):
            if any(re.search(rf"(?:^|_){token}(?:_|$)", n) for n in names):
                return token, token
    return None


def build_fine_instance_table(model, parents):
    """Partition every parent geometry, retaining exact coarse reconstruction.

    ``model`` is a MuJoCo model (or a metadata-only adapter with its name,
    body-parent, and joint arrays). No rendering or simulation is performed.
    Unrecognized articulated components use joint-body names, and otherwise
    unrecognized fixture child bodies use body names with unknown semantics.
    """
    lookup = np.zeros(model.ngeom, dtype=np.int32)
    fine_to_parent = [0]
    records = []
    for parent in parents["instances"]:
        name = parent["instance_name"]
        cls = parent.get("robosuite_class", "")
        parent_label = parent.get("semantic_label", "unknown")
        geoms = parent["geom_ids"]
        chains = {}
        for geom in geoms:
            chain = []
            body = int(model.geom_bodyid[geom])
            while body:
                chain.append(body)
                body = int(model.body_parentid[body])
            chains[geom] = chain + [0]
        # Lowest common ancestor bounds the hierarchy of this parent instance.
        common = set(chains[geoms[0]]).intersection(*(set(c) for c in chains.values()))
        root = next(body for body in chains[geoms[0]] if body in common)
        groups = {}
        for geom in geoms:
            chain = chains[geom]
            chain = chain[:chain.index(root) + 1]
            body_names = [_local(model.body_id2name(b), name) for b in chain]
            part = _named_part(cls, _local(model.geom_id2name(geom), name), body_names)
            source = "fixture_component_names"
            if part is None:
                # Ignore a free joint: it moves a whole object, not a part.
                moving = next((b for b in chain if b != root and any(
                    int(model.jnt_type[j]) != 0 for j in range(
                        int(model.body_jntadr[b]), int(model.body_jntadr[b] + model.body_jntnum[b])))), None)
                if moving is not None:
                    part = (f"body:{model.body_id2name(moving) or moving}", "articulated_component")
                    source = "joint_body"
                elif cls and chain[0] != root:
                    part = (f"body:{model.body_id2name(chain[0]) or chain[0]}", "unclassified_component")
                    source = "fixture_body"
                else:
                    part = ("remainder", "remainder")
                    source = "parent_remainder"
            key, label = part
            group = groups.setdefault(key, {"part_label": label, "label_source": source, "geom_ids": []})
            group["geom_ids"].append(geom)
        divided = len(groups) > 1
        for key, group in sorted(groups.items()):
            index = len(records) + 1
            part_label = group["part_label"] if divided else None
            instance_name = f"{name}/{key}" if divided else name
            semantic = f"{parent_label}_{part_label}" if divided and parent_label != "unknown" else parent_label
            record = {
                "id": index, "instance_name": instance_name, "label": semantic,
                "entity_type": "part" if divided else "object", "part_label": part_label,
                "part_name": key if divided else None, "semantic_label": semantic,
                "label_source": group["label_source"] if divided else "parent_instance",
                "parent_instance_id": parent["id"], "parent_instance_name": name,
                "parent_instance_label": parent_label,
                "robosuite_class": cls or None, "task_roles": list(parent.get("task_roles", [])),
                "geom_ids": group["geom_ids"],
                # Collision-only controls may be named but have no RGB-visible
                # geometry. Keep that distinction explicit in the metadata.
                "render_geom_ids": [g for g in group["geom_ids"] if int(model.geom_group[g]) == 1],
                "body_ids": sorted({int(model.geom_bodyid[g]) for g in group["geom_ids"]}),
            }
            records.append(record)
            lookup[group["geom_ids"]] = index
            fine_to_parent.append(parent["id"])
    if len(records) > np.iinfo(np.uint16).max:
        raise ValueError("Too many fine regions for uint16 masks")
    coarse = np.asarray(parents["geom_to_instance"])
    if np.any(lookup == 0) or not np.array_equal(np.asarray(fine_to_parent)[lookup], coarse):
        raise ValueError("Fine segmentation must cover and preserve every parent geometry")
    return lookup, {
        **SEGMENTATION_CONTRACT, "instances": records,
        "parent_instances": parents["instances"], "fine_to_parent": fine_to_parent,
        "geom_to_instance": lookup.tolist(), "geom_to_parent": coarse.tolist(),
    }
