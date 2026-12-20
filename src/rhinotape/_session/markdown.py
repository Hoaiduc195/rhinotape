"""Extract and validate external image destinations in Markdown output."""

from __future__ import annotations

import fnmatch
import html
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

_MD_REF_DEF_RE = re.compile(
    r"(?m)^[ \t]{0,3}\[([^\]\r\n]{1,256})\]:[ \t]*\r?\n?[ \t]*<?([^\s>]+)>?"
)
_SPECIAL_NET_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp"})
_SCHEME_SLASH_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):(.*)$")
_GLOB_META_CHARS = frozenset("*?[")


def _norm_md_ref_label(label: str) -> str:
    return " ".join(label.strip().split()).casefold()


def _skip_md_title_and_close_paren(text: str, pos: int) -> bool:
    n = len(text)
    k = pos
    while k < n and text[k] in " \t\r\n":
        k += 1
    if k < n and text[k] == ")":
        return True
    if k == pos or k >= n:
        return False
    quote = text[k]
    if quote in ('"', "'", "("):
        close_ch = ")" if quote == "(" else quote
        k += 1
        while k < n:
            if text[k] == "\\" and k + 1 < n:
                k += 2
                continue
            if text[k] == close_ch:
                k += 1
                break
            k += 1
        else:
            return False
        while k < n and text[k] in " \t\r\n":
            k += 1
        return k < n and text[k] == ")"
    return False


def _unescape_md_destination(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == "\\" and i + 1 < n and raw[i + 1] in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return "".join(out)


def _extract_markdown_image_urls(text: str) -> list[str]:
    ref_map: dict[str, str] = {}
    for m in _MD_REF_DEF_RE.finditer(text):
        key = _norm_md_ref_label(m.group(1))
        if key and key not in ref_map:
            ref_map[key] = m.group(2)

    urls: list[str] = []
    n = len(text)
    i = 0
    while i < n - 1:
        bang = text.find("![", i)
        if bang == -1:
            break
        bs = 0
        p = bang - 1
        while p >= 0 and text[p] == "\\":
            bs += 1
            p -= 1
        if bs % 2 == 1:
            i = bang + 2
            continue

        # Scan balanced [...] for alt text
        depth = 1
        j = bang + 2
        while j < n and depth > 0:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
            j += 1
        if depth != 0:
            i = bang + 2
            continue

        alt_text = text[bang + 2 : j - 1]
        if j < n and text[j] == "(":
            k = j + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == "<":
                end_angle = k + 1
                valid_angle = False
                while end_angle < n:
                    if text[end_angle] == "\\" and end_angle + 1 < n:
                        end_angle += 2
                        continue
                    if text[end_angle] in "\r\n<":
                        break
                    if text[end_angle] == ">":
                        valid_angle = True
                        break
                    end_angle += 1
                if valid_angle and _skip_md_title_and_close_paren(text, end_angle + 1):
                    urls.append(_unescape_md_destination(text[k + 1 : end_angle]))
            else:
                dest_start = k
                paren_depth = 0
                while k < n:
                    ch = text[k]
                    if ch == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if ch in " \t\r\n":
                        break
                    if ch == "(":
                        paren_depth += 1
                    elif ch == ")":
                        if paren_depth == 0:
                            break
                        paren_depth -= 1
                    k += 1
                if paren_depth == 0 and _skip_md_title_and_close_paren(text, k):
                    raw_dest = text[dest_start:k]
                    # Preserve scheme/protocol backslashes like https:\\evil.com or \\evil.com
                    if "\\" in raw_dest and (
                        raw_dest.startswith("\\") or ":\\" in raw_dest or "\\@" in raw_dest
                    ):
                        urls.append(raw_dest)
                    else:
                        urls.append(_unescape_md_destination(raw_dest))
        elif j < n and text[j] == "[":
            end_ref = j + 1
            while end_ref < n and text[end_ref] not in "]\r\n":
                if text[end_ref] == "\\" and end_ref + 1 < n:
                    end_ref += 2
                    continue
                end_ref += 1
            if end_ref < n and text[end_ref] == "]":
                ref_raw = text[j + 1 : end_ref]
                ref_key = _norm_md_ref_label(ref_raw if ref_raw else alt_text)
                if ref_key in ref_map:
                    urls.append(ref_map[ref_key])
        elif ref_map:
            ref_key = _norm_md_ref_label(alt_text)
            if ref_key in ref_map:
                urls.append(ref_map[ref_key])

        i = bang + 2
    return urls


def _extract_external_image_host(raw_url: str) -> str | None:
    unescaped = html.unescape(raw_url).strip()
    cleaned = "".join(ch for ch in unescaped if ord(ch) > 0x1F and ord(ch) != 0x7F).strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    low = cleaned.lower()
    if low.startswith(("data:", "blob:", "cid:", "about:")):
        return None

    norm = cleaned.replace("\\", "/")
    scheme_m = _SCHEME_SLASH_RE.match(norm)
    if scheme_m:
        scheme = scheme_m.group(1).lower()
        rest = scheme_m.group(2)
        if scheme in _SPECIAL_NET_SCHEMES and rest.startswith("/"):
            norm = f"{scheme}://{rest.lstrip('/')}"
    elif norm.startswith("//"):
        norm = "//" + norm.lstrip("/")

    try:
        parsed = urlsplit(norm)
    except ValueError:
        return "<malformed-url>"
    host = (parsed.hostname or "").lower().rstrip(".")
    return host or None


def _normalize_allowed_domains(allowed_domains: Iterable[str]) -> list[str]:
    if isinstance(allowed_domains, (str, bytes)):
        raise ValueError(
            "allowed_domains must be an iterable of domain strings, not a bare string."
        )
    normalized: list[str] = []
    for raw in allowed_domains:
        if not isinstance(raw, str):
            raise ValueError("Each item in allowed_domains must be a string.")
        cleaned = raw.strip().lower().rstrip(".")
        if not cleaned:
            continue
        if "://" in cleaned or "/" in cleaned or "@" in cleaned:
            raise ValueError(
                f"Invalid allowed_domains entry {raw!r}: pass bare hostnames or '*.example.com'."
            )
        if not cleaned.startswith("*."):
            cleaned = cleaned.lstrip(".")
        if cleaned:
            normalized.append(cleaned)
    return normalized


def _is_host_allowed(host: str, allowed: list[str]) -> bool:
    host_labels = host.split(".")
    for dom in allowed:
        if dom == "*":
            return True
        if dom.startswith("*."):
            suffix = dom[1:]
            if len(suffix) > 1 and host.endswith(suffix) and len(host) > len(suffix):
                return True
            continue
        if any(ch in _GLOB_META_CHARS for ch in dom):
            dom_labels = dom.split(".")
            if len(host_labels) == len(dom_labels) and all(
                fnmatch.fnmatchcase(hl, dl) for hl, dl in zip(host_labels, dom_labels, strict=True)
            ):
                return True
            continue
        if host == dom:
            return True
    return False
