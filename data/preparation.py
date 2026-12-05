import csv
import json
from pathlib import Path
from typing import Any


def load_samples(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_records(path, key):
    if not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return {record[key]: record for record in records}


def append_record(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_decomposition(data: Any) -> None:
    if not isinstance(data, dict):
        raise ValueError("decomposition must be a JSON object")
    if set(data.keys()) != {"entities", "global", "negative"}:
        raise ValueError("decomposition must contain exactly entities/global/negative")
    if not isinstance(data["entities"], dict):
        raise ValueError("entities must be an object")
    for entity, clauses in data["entities"].items():
        if not isinstance(entity, str) or not entity:
            raise ValueError("entity names must be non-empty strings")
        if not isinstance(clauses, list) or not all(isinstance(c, str) for c in clauses):
            raise ValueError("entity clauses must be string lists")
    for key in ("global", "negative"):
        if not isinstance(data[key], list) or not all(isinstance(c, str) for c in data[key]):
            raise ValueError(f"{key} must be a string list")


def validate_verification(data: Any, decomposition: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError("verification must be a JSON object")
    if set(data.keys()) != {"entities", "global", "negative"}:
        raise ValueError("verification must contain exactly entities/global/negative")
    if list(data["entities"].keys()) != list(decomposition["entities"].keys()):
        raise ValueError("verification entity order/names do not match decomposition")
    for entity, clauses in decomposition["entities"].items():
        expected_keys = ["_exist", *_unique_preserve_order(clauses)]
        entity_result = data["entities"].get(entity)
        if not isinstance(entity_result, dict):
            raise ValueError(f"entity result for {entity} must be an object")
        if list(entity_result.keys()) != expected_keys:
            raise ValueError(f"verification clauses for {entity} do not match decomposition")
        _validate_binary_values(entity_result)
    for key in ("global", "negative"):
        expected_keys = _unique_preserve_order(decomposition[key])
        section = data[key]
        if not isinstance(section, dict):
            raise ValueError(f"{key} verification must be an object")
        if list(section.keys()) != expected_keys:
            raise ValueError(f"{key} clauses do not match decomposition")
        _validate_binary_values(section)


def _validate_binary_values(values: dict[str, Any]) -> None:
    for key, value in values.items():
        if value not in (0, 1):
            raise ValueError(f"{key} must be 0 or 1")


def _unique_preserve_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def build_verification_template(decomposition: dict[str, Any]) -> dict[str, Any]:
    return {
        "entities": {
            entity: {"_exist": None, **{clause: None for clause in _unique_preserve_order(clauses)}}
            for entity, clauses in decomposition["entities"].items()
        },
        "global": {clause: None for clause in _unique_preserve_order(decomposition["global"])},
        "negative": {clause: None for clause in _unique_preserve_order(decomposition["negative"])},
    }


def normalize_verification_to_template(data: Any, decomposition: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    template = build_verification_template(decomposition)
    normalized = build_verification_template(decomposition)
    partial = False
    issues: list[str] = []

    if not isinstance(data, dict):
        return _partial_template(normalized, "verification must be a JSON object")
    for section_name in ("entities", "global", "negative"):
        if section_name not in data:
            partial = True
            issues.append(f"missing section: {section_name}")
        elif not isinstance(data[section_name], dict):
            partial = True
            issues.append(f"section is not an object: {section_name}")

    entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
    for entity, expected_values in template["entities"].items():
        entity_result = entities.get(entity)
        if not isinstance(entity_result, dict):
            partial = True
            issues.append(f"missing entity result: {entity}")
            for key in expected_values:
                normalized["entities"][entity][key] = 0
            continue
        for key in expected_values:
            value = entity_result.get(key)
            if value in (0, 1):
                normalized["entities"][entity][key] = value
            else:
                partial = True
                issues.append(f"missing or invalid value: entities.{entity}.{key}")
                normalized["entities"][entity][key] = 0

    for section_name in ("global", "negative"):
        section = data.get(section_name) if isinstance(data.get(section_name), dict) else {}
        for key in template[section_name]:
            value = section.get(key)
            if value in (0, 1):
                normalized[section_name][key] = value
            else:
                partial = True
                issues.append(f"missing or invalid value: {section_name}.{key}")
                normalized[section_name][key] = 0

    validate_verification(normalized, decomposition)
    return normalized, partial, issues


def _partial_template(template: dict[str, Any], issue: str) -> tuple[dict[str, Any], bool, list[str]]:
    for entity_result in template["entities"].values():
        for key in entity_result:
            entity_result[key] = 0
    for section_name in ("global", "negative"):
        for key in template[section_name]:
            template[section_name][key] = 0
    return template, True, [issue]
