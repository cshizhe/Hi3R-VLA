"""Enrich instance metadata without changing geometry or pixel IDs."""
from copy import deepcopy
import re


def enrich_instances(table, episode_metadata):
    """Add categories and named task references from saved episode metadata.

    Fixture-reference names describe roles, not necessarily manipulation targets
    (for example, a task may also reference a supporting counter). Unknown
    categories remain unknown rather than being inferred from instance names.
    Existing annotations take precedence.
    """
    result = deepcopy(table)
    fixtures = episode_metadata.get("fixtures", {})
    objects = {obj["name"]: obj for obj in episode_metadata.get("object_cfgs", [])}
    references = episode_metadata.get("fixture_refs", {})
    for record in result["instances"]:
        name = record["instance_name"]
        fixture_class = fixtures.get(name, {}).get("cls")
        category = objects.get(name, {}).get("info", {}).get("cat")
        if fixture_class:
            # Keep fixture subclasses distinct, e.g. SingleCabinet -> single_cabinet.
            category = re.sub(r"(?<!^)(?=[A-Z])", "_", fixture_class).lower()
            record.setdefault("robosuite_class", fixture_class)
        if category:
            record.setdefault("semantic_label", category)
            record.setdefault("semantic_source", "ep_meta.fixtures.cls" if fixture_class
                              else "ep_meta.object_cfgs.info.cat")
        record.setdefault("task_roles", sorted(role for role, target in references.items()
                                              if target == name))
    return result
