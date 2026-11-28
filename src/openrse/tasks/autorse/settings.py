"""Validate candidate settings before invoking the task's upstream model."""
import json
import math


class InvalidSettingsAction(ValueError):
    """A proposal or plan describes an invalid bounded configuration action."""


def settings_patch(raw, allowed):
    """Decode a bounded model.json edit to the same typed assignment throughout 01 and 02."""
    patch = decode_patch(raw)
    if not patch.keys() <= allowed.keys():
        raise InvalidSettingsAction("Use declared model.json keys for a configuration action, or leave action empty for a source hypothesis")
    for key, value in patch.items():
        if type(value) is not type(allowed[key][0]) or value not in allowed[key]:
            raise InvalidSettingsAction(f"Invalid model.json setting: {key}")
    return patch


def decode_patch(raw):
    patch = raw
    if isinstance(raw, dict) and set(raw) in ({"file", "set"}, {"path", "set"}):
        if raw.get("file", raw.get("path")) != "model.json":
            raise InvalidSettingsAction("A settings action must target model.json")
        patch = raw["set"]
    elif isinstance(raw, dict) and set(raw) == {"editable_file", "patch"}:
        operation = raw["patch"]
        if (raw["editable_file"] != "model.json" or not isinstance(operation, dict)
                or set(operation) != {"op", "path", "value"} or operation["op"] != "replace"
                or not isinstance(operation["path"], str) or not operation["path"].startswith("/")):
            raise InvalidSettingsAction("Expected a replacement of a declared model.json setting")
        patch = {operation["path"][1:]: operation["value"]}
    if not isinstance(patch, dict) or not patch:
        raise InvalidSettingsAction("Expected nonempty model.json assignments")
    return patch

def validate_settings(task, allowed, raw, *, source=False):
    if source:
        if not isinstance(raw, dict) or not allowed.keys() <= raw.keys():
            raise ValueError(f"Missing launcher settings for {task}")
        json.dumps(raw, allow_nan=False)
        for key, defaults in allowed.items():
            value = raw[key]
            if type(defaults[0]) is int and set(defaults) == {0, 1}:
                valid = type(value) is int and value in (0, 1)
            elif isinstance(defaults[0], int):
                valid = type(value) is int and value > 0
            else:
                valid = type(value) in (float, int) and math.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"Invalid {task} launcher setting: {key}")
        return raw
    if not isinstance(raw, dict) or raw.keys() != allowed.keys():
        raise ValueError(f"Unexpected settings for {task}")
    for key, values in allowed.items():
        if type(raw[key]) is not type(values[0]) or raw[key] not in values:
            raise ValueError(f"Invalid {task} action: {key}")
    return raw
