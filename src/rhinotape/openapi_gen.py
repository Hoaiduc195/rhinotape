"""OpenAPI 3.1.0 JSON Schema inference and API contract generator from cassettes."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "OPENAPI_SPEC_VERSION",
    "generate_openapi_spec",
    "infer_schema_from_samples",
    "render_openapi_json",
]

OPENAPI_SPEC_VERSION = "3.1.0"
_OP_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9]+")
_INTEGER_SEGMENT = re.compile(r"-?[0-9]+")
_UUID_SEGMENT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_TOKEN_SEGMENT = re.compile(r"(?:thread|run|file|resp|msg)_[A-Za-z0-9][A-Za-z0-9_-]*")
_API_KEY_SCHEMES = {
    "x-api-key": "apiKeyAuth",
    "x-goog-api-key": "googApiKeyAuth",
    "api-key": "azureApiKeyAuth",
}


def _sample_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def infer_schema_from_samples(samples: Sequence[Any]) -> dict[str, Any]:
    """Infer an OpenAPI 3.1.0 / JSON Schema Draft 2020-12 object from sample values."""
    if not samples:
        return {}

    by_kind: dict[str, list[Any]] = defaultdict(list)
    for item in samples:
        by_kind[_sample_kind(item)].append(item)

    if "integer" in by_kind and "number" in by_kind:
        by_kind["number"].extend(by_kind.pop("integer"))

    variants: list[dict[str, Any]] = []
    for kind in sorted(by_kind):
        vals = by_kind[kind]
        if kind == "object":
            dict_vals = [v for v in vals if isinstance(v, dict)]
            all_keys = sorted({str(k) for d in dict_vals for k in d})
            key_sets = [{str(k) for k in d} for d in dict_vals]
            required = sorted(set.intersection(*key_sets)) if key_sets else []
            props: dict[str, Any] = {}
            for k in all_keys:
                k_samples = [d[k] for d in dict_vals if k in d]
                props[k] = infer_schema_from_samples(k_samples)
            obj_schema: dict[str, Any] = {"type": "object", "properties": props}
            if required:
                obj_schema["required"] = required
            variants.append(obj_schema)
        elif kind == "array":
            flat_items: list[Any] = []
            prev_seq: list[Any] | None = None
            for seq in vals:
                if not isinstance(seq, list):
                    continue
                if prev_seq is not None:
                    if seq == prev_seq:
                        continue
                    plen = len(prev_seq)
                    if len(seq) > plen and seq[:plen] == prev_seq:
                        flat_items.extend(seq[plen:])
                        prev_seq = seq
                        continue
                flat_items.extend(seq)
                prev_seq = seq
            arr_schema: dict[str, Any] = {"type": "array"}
            if flat_items:
                arr_schema["items"] = infer_schema_from_samples(flat_items)
            variants.append(arr_schema)
        else:
            variants.append({"type": kind})

    if len(variants) == 1:
        return variants[0]
    if all(set(v.keys()) == {"type"} and isinstance(v["type"], str) for v in variants):
        return {"type": [str(v["type"]) for v in variants]}
    return {"anyOf": variants}


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> list[Interaction]:
    if isinstance(target, Cassette):
        return list(target.interactions)
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            return list(Cassette.load(path, encryption_key=encryption_key).interactions)
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return merged
    return list(target)


def _make_operation_id(method: str, path: str) -> str:
    slug = _OP_ID_SANITIZE_RE.sub("_", path.strip("/")).strip("_") or "root"
    return f"{method.lower()}_{slug}"


def _path_template(path: str) -> tuple[str, dict[str, str]]:
    segments = path.split("/")
    params: dict[str, str] = {}
    occurrences: dict[str, int] = defaultdict(int)
    for index, value in enumerate(segments):
        if _INTEGER_SEGMENT.fullmatch(value):
            kind = "integer"
        elif _UUID_SEGMENT.fullmatch(value):
            kind = "uuid"
        elif _TOKEN_SEGMENT.fullmatch(value):
            kind = "string"
        else:
            continue

        # Name the slot from the route, so different ID formats share the same template.
        parent = segments[index - 1] if index else ""
        name = "id"
        if parent and not parent.startswith("{"):
            resource = _OP_ID_SANITIZE_RE.sub("_", parent).strip("_").lower()
            if resource.endswith("ies"):
                resource = resource[:-3] + "y"
            elif resource.endswith("s") and not resource.endswith(("ss", "us")):
                resource = resource[:-1]
            if resource:
                name = resource + "_id"
        occurrences[name] += 1
        if occurrences[name] > 1:
            name = f"{name}_{occurrences[name]}"
        segments[index] = "{" + name + "}"
        params[name] = kind
    return "/".join(segments), params


def _path_parameter(name: str, kinds: set[str]) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string"}
    if kinds == {"uuid"}:
        schema["format"] = "uuid"
    elif kinds == {"integer"}:
        schema["type"] = "integer"
    elif "integer" in kinds:
        schema["type"] = ["integer", "string"]
    return {"name": name, "in": "path", "required": True, "schema": schema}


def generate_openapi_spec(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    title: str = "Recorded LLM & Agent API",
    version: str = "1.0.0",
    server_url: str | None = None,
    encryption_key: str | None = None,
    parameterize_paths: bool = False,
) -> dict[str, Any]:
    """Synthesize an OpenAPI 3.1.0 specification from recorded HTTP/LLM interactions."""
    interactions = _load_interactions(target, encryption_key=encryption_key)
    servers_seen: list[str] = []
    if server_url:
        servers_seen.append(server_url)

    security_schemes: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str], list[Interaction]] = defaultdict(list)
    query_keys_by_op: dict[tuple[str, str], set[str]] = defaultdict(set)
    parameter_kinds: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(dict)
    auth_by_operation: dict[tuple[str, str], dict[str, None]] = defaultdict(dict)

    for inter in interactions:
        parsed = urlsplit(inter.request.url)
        if not server_url and parsed.scheme and parsed.netloc:
            origin = f"{parsed.scheme}://{parsed.netloc}"
            if origin not in servers_seen:
                servers_seen.append(origin)
        path_str = parsed.path or "/"
        method = inter.request.method.lower()
        if parameterize_paths:
            path_str, params = _path_template(path_str)
            for name, kind in params.items():
                parameter_kinds[(path_str, method)].setdefault(name, set()).add(kind)
        key = (path_str, method)
        grouped[key].append(inter)
        if parsed.query:
            query_keys_by_op[key].update(parse_qs(parsed.query).keys())

        for hk, hv in inter.request.headers.items():
            low = hk.lower().strip()
            if low == "authorization" and hv.lower().startswith("bearer "):
                scheme = "bearerAuth"
                security_schemes[scheme] = {"type": "http", "scheme": "bearer"}
            elif low in _API_KEY_SCHEMES:
                scheme = _API_KEY_SCHEMES[low]
                security_schemes[scheme] = {"type": "apiKey", "in": "header", "name": low}
            else:
                continue
            auth_by_operation[key][scheme] = None

    paths: dict[str, dict[str, Any]] = {}
    operation_ids: set[str] = set()
    for (path_str, method_low), group in sorted(grouped.items()):
        query_keys = sorted(query_keys_by_op.get((path_str, method_low), ()))
        req_json_samples = [
            inter.request.body
            for inter in group
            if inter.request.body is not None and isinstance(inter.request.body, (dict, list))
        ]
        req_text_samples = [
            inter.request.body
            for inter in group
            if inter.request.body is not None and isinstance(inter.request.body, str)
        ]

        responses: dict[str, dict[str, Any]] = {}
        by_status: dict[str, list[Interaction]] = defaultdict(list)
        for inter in group:
            by_status[str(inter.response.status_code)].append(inter)

        for code_str, resp_group in sorted(by_status.items()):
            content_map: dict[str, dict[str, Any]] = {}
            stream_items = [i for i in resp_group if i.response.stream_chunks is not None]
            json_items = [
                i.response.body
                for i in resp_group
                if i.response.stream_chunks is None and isinstance(i.response.body, (dict, list))
            ]
            text_items = [
                i.response.body
                for i in resp_group
                if i.response.stream_chunks is None and isinstance(i.response.body, str)
            ]
            if stream_items:
                content_map["text/event-stream"] = {"schema": {"type": "string"}}
            if json_items:
                content_map["application/json"] = {"schema": infer_schema_from_samples(json_items)}
            if text_items and not json_items:
                content_map["text/plain"] = {"schema": {"type": "string"}}

            resp_entry: dict[str, Any] = {"description": f"HTTP {code_str} response"}
            if content_map:
                resp_entry["content"] = content_map
            responses[code_str] = resp_entry

        if not responses:
            responses["200"] = {"description": "OK"}

        operation_id = _make_operation_id(method_low, path_str)
        if parameterize_paths:
            base_id = operation_id
            suffix = 2
            while operation_id in operation_ids:
                operation_id = f"{base_id}_{suffix}"
                suffix += 1
            operation_ids.add(operation_id)
        op_obj: dict[str, Any] = {
            "operationId": operation_id,
            "summary": f"{method_low.upper()} {path_str}",
            "responses": responses,
        }
        key = (path_str, method_low)
        parameters = [_path_parameter(name, kinds) for name, kinds in parameter_kinds[key].items()]
        parameters.extend(
            {"name": qk, "in": "query", "required": False, "schema": {"type": "string"}}
            for qk in query_keys
        )
        if parameters:
            op_obj["parameters"] = parameters
        if req_json_samples:
            op_obj["requestBody"] = {
                "required": True,
                "content": {
                    "application/json": {"schema": infer_schema_from_samples(req_json_samples)}
                },
            }
        elif req_text_samples:
            op_obj["requestBody"] = {
                "required": True,
                "content": {"text/plain": {"schema": {"type": "string"}}},
            }
        if key in auth_by_operation:
            op_obj["security"] = [{scheme: []} for scheme in auth_by_operation[key]]

        paths.setdefault(path_str, {})[method_low] = op_obj

    spec: dict[str, Any] = {
        "openapi": OPENAPI_SPEC_VERSION,
        "info": {"title": title, "version": version},
        "servers": [{"url": u} for u in servers_seen],
        "paths": paths,
    }
    if security_schemes:
        spec["components"] = {"securitySchemes": security_schemes}
    return spec


def render_openapi_json(spec: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize an OpenAPI 3.1.0 specification dictionary to formatted JSON."""
    return json.dumps(spec, indent=indent, ensure_ascii=False) + "\n"


def run_openapi_cli(
    target: Path,
    *,
    title: str = "Recorded LLM & Agent API",
    spec_version: str = "1.0.0",
    server_url: str | None = None,
    output: Path | None = None,
    encryption_key: str | None = None,
    parameterize_paths: bool = False,
) -> int:
    """Execute `rhinotape openapi` CLI subcommand."""
    spec = generate_openapi_spec(
        target,
        title=title,
        version=spec_version,
        server_url=server_url,
        encryption_key=encryption_key,
        parameterize_paths=parameterize_paths,
    )
    rendered = render_openapi_json(spec)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0
