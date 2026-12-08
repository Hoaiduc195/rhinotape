"""WCAG 2.2 / EAA accessibility auditor for LLM-generated HTML/JSX UI and Markdown output."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape, unescape
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "AccessibilityIssue",
    "AccessibilityReport",
    "audit_accessibility",
    "render_accessibility_markdown",
    "render_accessibility_text",
]

_CODE_FENCE_RE = re.compile(r"```([^\n`]*)\n([\s\S]*?)```")
_MD_IMAGE_RE = re.compile(r"(?<!\\)!\[(?P<image_alt>[^\]]*)\]\(([^)]+)\)")
_MD_LINK_RE = re.compile(r"(?<![!\\])\[(?P<link_label>[^\]]+)\]\(([^)]+)\)")
_MD_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})\s+\S", re.MULTILINE)

_ATTRS_TAG_BODY = r"(?:[^>{}'\"]|\"[^\"]*\"|'[^']*'|\{(?:[^{}]|\{[^{}]*\})*\})*"
_HTML_IMG_RE = re.compile(rf"<img\b({_ATTRS_TAG_BODY})/?>", re.IGNORECASE | re.DOTALL)
_HTML_BUTTON_RE = re.compile(
    rf"<button\b({_ATTRS_TAG_BODY})>([\s\S]*?)</button>", re.IGNORECASE | re.DOTALL
)
_HTML_ANCHOR_RE = re.compile(rf"<a\b({_ATTRS_TAG_BODY})>([\s\S]*?)</a>", re.IGNORECASE | re.DOTALL)
_HTML_CONTROL_RE = re.compile(
    rf"<(input|select|textarea)\b({_ATTRS_TAG_BODY})(?:/>|>([\s\S]*?)</\1>|(?<!/)>)",
    re.IGNORECASE | re.DOTALL,
)
_HTML_CLICKABLE_NONSEMANTIC_RE = re.compile(
    rf"<(div|span)\b({_ATTRS_TAG_BODY})/?>", re.IGNORECASE | re.DOTALL
)
_HTML_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>", re.IGNORECASE)
_HTML_LABEL_FOR_RE = re.compile(
    r"<label\b[^>]*\b(?:for|htmlFor)\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|\{['\"]([^'\"]+)['\"]\})",
    re.IGNORECASE,
)
_HTML_LABEL_BLOCK_RE = re.compile(r"<label\b[^>]*>([\s\S]*?)</label>", re.IGNORECASE)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_JS_STRING = r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"""
_TAG_START = r"""<!--.*?(?:-->|$)|<!\[CDATA\[.*?(?:\]\]>|$)|<(/?)([A-Za-z][\w:.-]*)"""
_HTML_TAG_START = _TAG_START + r"(?=[ \t\n\f\r/{>])"
_HTML_TAG_TOKEN = r"""[^<>'"]|"[^"]*"|'[^']*'"""
_HTML_UI_TAG_RE = re.compile(_HTML_TAG_START + rf"((?:{_HTML_TAG_TOKEN})*)>", re.DOTALL)
_JSX_UI_TAG_RE = re.compile(_TAG_START + r"(?=[\s/{>])", re.DOTALL)
_QUOTED_TAG_DELIMITER = re.compile(r""""[^"]*"|'[^']*'|[{}<>]""", re.DOTALL)
_LABEL_TAG_DELIMITER = re.compile(_QUOTED_TAG_DELIMITER.pattern + """|(?P<open_quote>["'])""")
_JSX_COMMENT = r"(?:/\*(?:[^*]|\*(?!/))*\*/|//[^\r\n\u2028\u2029]*)"
_JSX_OUTER_DELIMITER = re.compile(_JSX_COMMENT + "|" + _QUOTED_TAG_DELIMITER.pattern, re.DOTALL)
_JSX_TRIVIA = rf"(?:\s|{_JSX_COMMENT})*"
_JSX_VALUE_TOKEN = re.compile(_JS_STRING + "|" + _JSX_COMMENT, re.DOTALL)
# Regex literals in expression positions can contain braces, e.g. url.split(/[{]/).
_JS_REGEX_LITERAL = (
    r"(?:(?<=[({\[=,:;?&|])|(?<==>))" + _JSX_TRIVIA + rf"(?:!{_JSX_TRIVIA})*/(?![/*])"
    r"(?:\\.|\[(?:\\.|[^\]\\\r\n])*\]|[^/\\[\r\n])+/[a-z]*"
)
_JSX_TAG_DELIMITER = re.compile(
    _JS_REGEX_LITERAL + "|" + _JSX_VALUE_TOKEN.pattern + r"|\\.|[{}<>]", re.DOTALL
)
_JSX_SPREAD = re.compile(_JSX_TRIVIA + r"\.\.\.")
_UNFENCED_UI_TAG_RE = re.compile(_HTML_TAG_START, re.DOTALL)
_JSX_TEXT_CHILD = re.compile(
    rf"""\{{((?:{_JSX_COMMENT}|{_JS_STRING}|[^{{}}'"`/]|/(?![*/]))*)\}}""", re.DOTALL
)
_JSX_ENTITY = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]+|#[0-9]+|#[xX][0-9A-Fa-f]+);")
_MARKDOWN_UI_RE = re.compile(
    _HTML_UI_TAG_RE.pattern
    + r"|(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t\r]*\n).)*?(?<!`)(?P=ticks)(?!`)"
    + r"|\\\\|\\(?P<escaped>[<`])"
    + "|"
    + _MD_IMAGE_RE.pattern
    + "|"
    + _MD_LINK_RE.pattern,
    re.DOTALL,
)
_TITLE_MARKUP_RE = re.compile(r"<!--.*?(?:-->|$)|<!\[CDATA\[(.*?)\]\]>|<[^>]+>", re.DOTALL)
_TITLE_TOKEN = r"<!--.*?(?:-->|$)|<!\[CDATA\[.*?(?:\]\]>|$)|(?P<end></title\s*>)"
_SVG_TITLE_END = re.compile(_TITLE_TOKEN, re.IGNORECASE | re.DOTALL)
_JSX_TITLE_END = re.compile(_JSX_TEXT_CHILD.pattern + "|" + _TITLE_TOKEN, re.DOTALL)
_JS_ESCAPE_RE = re.compile(
    r"\\(?:u\{([0-9a-fA-F]{1,6})\}|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(\r\n|.))", re.DOTALL
)
_JS_RADIX_INTEGER_RE = re.compile(
    r"0(?:[xX][\da-fA-F](?:_?[\da-fA-F])*|[oO][0-7](?:_?[0-7])*|[bB][01](?:_?[01])*)",
    re.ASCII,
)
_JS_DIGITS = r"[0-9](?:_?[0-9])*"
_JS_DECIMAL_RE = re.compile(
    rf"[+-]?(?:{_JS_DIGITS}(?:\.(?:{_JS_DIGITS})?)?|\.{_JS_DIGITS})(?:[eE][+-]?{_JS_DIGITS})?"
)
_RAW_END_TAGS = {
    tag: re.compile(rf"</{tag}\s*>", re.IGNORECASE)
    for tag in ("iframe", "script", "style", "textarea", "title")
}
_VOID_TAGS = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
_CLOSE_P = frozenset(
    "address article aside blockquote details dialog div dl fieldset figcaption figure footer "
    "form h1 h2 h3 h4 h5 h6 header hgroup hr main menu nav ol p pre search section table ul".split()
)
_OPTIONAL_END_TAGS = {
    "li": ({"li"}, {"ul", "ol", "menu"}),
    "dt": ({"dt", "dd"}, {"dl"}),
    "dd": ({"dt", "dd"}, {"dl"}),
    "td": ({"td", "th"}, {"tr", "table"}),
    "th": ({"td", "th"}, {"tr", "table"}),
    "tr": ({"caption", "colgroup", "tr"}, {"thead", "tbody", "tfoot", "table"}),
    "thead": ({"caption", "colgroup"}, {"table"}),
    "colgroup": ({"caption", "colgroup"}, {"table"}),
    "tbody": ({"caption", "colgroup", "thead", "tbody"}, {"table"}),
    "tfoot": ({"caption", "colgroup", "thead", "tbody"}, {"table"}),
    "option": ({"option"}, {"optgroup", "select", "datalist"}),
    "optgroup": ({"optgroup"}, {"select"}),
}
_CHILD_ARIA_OR_TITLE_RE = re.compile(
    r'\b(?:aria-label|title)\s*=\s*(?:"([^"]+)"|\'([^\']+)\')',
    re.IGNORECASE,
)

_ATTR_START = r"([A-Za-z_:][A-Za-z0-9_.:-]*)(?:\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|"
_ATTR_END = r"|([^\s\"'>]+)))?"
_ATTR_RE = re.compile(_ATTR_START + r"\{([^}]*)\}" + _ATTR_END, re.DOTALL)
_UI_ATTR_START = r"""([^\s"'<>/={}]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|"""
_HTML_ATTR_RE = re.compile(
    r"""\{\s*\}|([^ \t\n\f\r"'<>/={}]+)"""
    r"""(?:[ \t\n\f\r]*=[ \t\n\f\r]*(?:"([^"]*)"|'([^']*)'|([^ \t\n\f\r"'>]+)))?""",
    re.DOTALL,
)
_JSX_ATTR_RE = re.compile(r"\{\s*\}|" + _UI_ATTR_START + r"\{([^}]*)\}" + _ATTR_END, re.DOTALL)


_GENERIC_ALT_RE = re.compile(
    r"(?i)^(?:(?:image|img|photo|picture|pic|screenshot|graphic|icon|logo|banner|avatar)"
    r"(?:[-_\s]*\d*)?(?:\.(?:png|jpe?g|gif|webp|svg|avif|bmp))?"
    r"|[^/\s]+\.(?:png|jpe?g|gif|webp|svg|avif|bmp))$"
)
_AMBIGUOUS_LINK_TEXTS: frozenset[str] = frozenset(
    {"click here", "here", "read more", "more", "link", "this link", "click", "tap here"}
)
_UI_FENCE_LANGS: frozenset[str] = frozenset({"html", "htm", "jsx", "tsx", "vue", "svelte", "xml"})

_BOX_DRAWING_LINE_RE = re.compile(r"[\u2500-\u257f]")
_ASCII_BOX_LINE_RE = re.compile(r"^\s*\+(?:[-=+]{3,}\+)+\s*$")
_EMOJI_UNIT_RE = re.compile(
    r"(?:[\U0001F300-\U0001FAFF\u2600-\u27BF](?:[\ufe0f\u200d][\U0001F300-\U0001FAFF\u2600-\u27BF]?)*)"
)
_SKIP_INPUT_TYPES: frozenset[str] = frozenset({"hidden", "submit", "button", "reset"})


@dataclass(frozen=True)
class AccessibilityIssue:
    """Single WCAG 2.2 / EAA accessibility finding inside assistant output."""

    turn_index: int
    rule_id: str
    severity: str
    wcag_criterion: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize accessibility issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "wcag_criterion": self.wcag_criterion,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AccessibilityReport:
    """Aggregated WCAG 2.2 / EAA accessibility audit report."""

    cassette_path: str
    evaluated_turns: int
    checked_images: int
    checked_controls: int
    checked_links: int
    issues: list[AccessibilityIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity accessibility issues remain."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize accessibility report to a JSON-compatible dict."""
        return {
            "cassette_path": self.cassette_path,
            "evaluated_turns": self.evaluated_turns,
            "checked_images": self.checked_images,
            "checked_controls": self.checked_controls,
            "checked_links": self.checked_links,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Accessibility audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_assistant_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if not isinstance(body, Mapping):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
            if isinstance(first.get("text"), str):
                return str(first["text"])
    content = body.get("content")
    if isinstance(content, list):
        parts = [
            str(b.get("text"))
            for b in content
            if isinstance(b, Mapping) and isinstance(b.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    if isinstance(body.get("output_text"), str):
        return str(body["output_text"])
    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates:
        cand = candidates[0]
        if isinstance(cand, Mapping):
            ccontent = cand.get("content")
            if isinstance(ccontent, Mapping) and isinstance(ccontent.get("parts"), list):
                gparts = [
                    str(p.get("text"))
                    for p in ccontent["parts"]
                    if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                ]
                if gparts:
                    return "\n".join(gparts)
    return ""


def _parse_attrs(raw_attrs: str) -> dict[str, str | None]:
    attrs: dict[str, str | None] = {}
    for match in _ATTR_RE.finditer(raw_attrs):
        name = match.group(1).lower()
        val: str | None = None
        for g in (match.group(2), match.group(3), match.group(4), match.group(5)):
            if g is not None:
                val = g
                break
        attrs[name] = val
    return attrs


def _has_nonempty_accessible_attr(attrs: Mapping[str, str | None]) -> bool:
    for key in ("aria-label", "aria-labelledby", "title"):
        val = attrs.get(key)
        if val is not None and val.strip():
            return True
    return False


def _inner_visible_text(inner_html: str) -> str:
    stripped = _HTML_TAG_STRIP_RE.sub(" ", inner_html) if "<" in inner_html else inner_html
    return " ".join(stripped.split())


def _inner_has_accessible_child(inner_html: str) -> bool:
    if "<" not in inner_html:
        return False
    for img_m in _HTML_IMG_RE.finditer(inner_html):
        attrs = _parse_attrs(img_m.group(1))
        alt = attrs.get("alt")
        if alt is not None and alt.strip():
            return True
    for attr_m in _CHILD_ARIA_OR_TITLE_RE.finditer(inner_html):
        val = attr_m.group(1) or attr_m.group(2) or ""
        if val.strip():
            return True
    return False


def _check_markdown_headings(
    prose: str,
    *,
    turn_idx: int,
    strict_headings: bool,
    issues: list[AccessibilityIssue],
) -> None:
    prev_level: int | None = None
    severity = "error" if strict_headings else "warning"
    for line in prose.splitlines():
        m = _MD_HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        if prev_level is not None and level - prev_level > 1:
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC003",
                    severity=severity,
                    wcag_criterion="1.3.1 Info and Relationships",
                    detail=(
                        f"Markdown heading skips level(s) from H{prev_level} directly to H{level}."
                    ),
                )
            )
        prev_level = level


def _decode_js_escape(m: re.Match[str]) -> str:
    digits = m[1] or m[2] or m[3]
    if digits:
        point = int(digits, 16)
        return chr(point) if point <= sys.maxunicode else m[0]
    if m[4] in {"\r", "\n", "\r\n", "\u2028", "\u2029"}:
        return ""
    return {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}.get(m[4], m[4])


def _simple_jsx_value(expr: str, attr: str = "") -> str:
    """Keep simple values; opaque expressions can supply a name but not a numeric tab order."""
    if "/" in expr:
        expr = _JSX_VALUE_TOKEN.sub(lambda m: " " if m[0].startswith("/") else m[0], expr).strip()
    if expr in {"", "null", "undefined"}:
        return ""
    if re.fullmatch(_JS_STRING, expr, re.DOTALL) and not (
        expr.startswith("`") and re.search(r"(?<!\\)(?:\\\\)*\$\{", expr)
    ):
        return _JS_ESCAPE_RE.sub(_decode_js_escape, expr[1:-1])
    if attr == "hidden":
        if _JS_DECIMAL_RE.fullmatch(expr):
            return "true" if float(expr) else ""
        if _JS_RADIX_INTEGER_RE.fullmatch(expr):
            return "true" if expr[2:].strip("0_") else ""
        return "true" if expr == "true" else ""
    if attr == "title" and expr in {"true", "false"}:
        return ""
    if expr in {"true", "false"} or re.fullmatch(r"[+-]?[0-9]+", expr):
        return expr
    if attr.lower() == "tabindex":
        if _JS_RADIX_INTEGER_RE.fullmatch(expr):
            return "1" if expr[2:].strip("0_") else "0"
        if _JS_DECIMAL_RE.fullmatch(expr):
            number = float(expr)
            return "1" if number.is_integer() and number > 0 else "0"
    # Dynamic values may supply a name, but cannot prove a literal role or focus order.
    return "?"


def _ui_tag_attrs(source: str, pos: int, end: int, *, jsx: bool) -> tuple[int, str | None]:
    """Read one tag's attributes. An expression stays opaque while locating the closing >."""
    parts: list[str] = []
    depth = 0
    expr_start = 0
    attribute_boundary = offset = pos
    outer = _JSX_OUTER_DELIMITER if jsx else _QUOTED_TAG_DELIMITER
    if end < len(source):
        outer = _LABEL_TAG_DELIMITER
    while token := (_JSX_TAG_DELIMITER if depth else outer).search(source, offset, end):
        offset = token.end()
        char = token[0]
        if token.lastgroup == "open_quote":
            # The label ended inside an attribute. Its literal > cannot close this tag.
            return offset, None
        if not depth and jsx and char.startswith(("//", "/*")):
            parts.append(source[pos : token.start()])
            parts.append(" " * len(char))
            pos = token.end()
        elif not depth and char.startswith(('"', "'")):
            attribute_boundary = offset
        elif char == "{":
            if not depth and not jsx:
                start = token.start()
                if not _JSX_SPREAD.match(source, offset) or (
                    start != attribute_boundary
                    and (
                        source[start - 1] not in " \t\n\f\r"
                        or source[pos:start].rstrip(" \t\n\f\r").endswith("=")
                    )
                ):
                    continue
            if not depth:
                parts.append(source[pos : token.start()])
                expr_start = token.end()
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if not depth:
                # Preserve source offsets so each attribute can read its own expression.
                parts.append("{" + " " * (token.start() - expr_start) + "}")
                attribute_boundary = pos = token.end()
        elif not depth and char == ">":
            return token.end(), "".join((*parts, source[pos : token.start()]))
        elif not depth and char == "<":
            return token.start(), None
    return end, None


def _check_embedded_elements(
    html: str,
    turn_idx: int,
    issues: list[AccessibilityIssue],
    *,
    language: str,
    link_labels: list[range],
) -> tuple[int, int]:
    """Check names and focus order while tracking which element owns an SVG title."""
    jsx = language in {"jsx", "tsx"}
    images = controls = 0
    labels = iter(link_labels)
    label = next(labels, None)
    parents: list[str] = []
    paragraph_depth: int | None = None
    hidden_depth: int | None = None
    unnamed_svg_depth: int | None = None
    pos = 0
    tags = _JSX_UI_TAG_RE if jsx else (_HTML_UI_TAG_RE if language else _UNFENCED_UI_TAG_RE)
    while match := tags.search(html, pos):
        pos = match.end()
        if match[2] is None:  # HTML comment
            continue
        while label is not None and label.stop <= match.start():
            label = next(labels, None)
        inside_link = label is not None and match.start() in label
        if jsx or not language:
            limit = label.stop if inside_link and label is not None else len(html)
            pos, raw_attrs = _ui_tag_attrs(html, pos, limit, jsx=jsx)
            original_attrs = html[match.end() : pos - 1]
            if raw_attrs is None:
                continue
        else:
            original_attrs = raw_attrs = match[3]
        tag = match[2] if jsx else match[2].lower()
        end_tag = tag if match[1] else None
        if not end_tag and not jsx and tag in _OPTIONAL_END_TAGS:
            peers, boundaries = _OPTIONAL_END_TAGS[tag]
            nearest = next((p for p in reversed(parents) if p in peers or p in boundaries), None)
            if nearest in peers:
                end_tag = nearest
        if not end_tag and not jsx and tag in _CLOSE_P and paragraph_depth is not None:
            end_tag = "p"
        if end_tag:
            if parents and (parents[-1] == end_tag or end_tag in parents):
                while parents.pop() != end_tag:
                    pass
                if paragraph_depth is not None and len(parents) < paragraph_depth:
                    paragraph_depth = None
                if unnamed_svg_depth is not None and len(parents) < unnamed_svg_depth:
                    unnamed_svg_depth = None
                    issues.append(_unnamed_svg_issue(turn_idx))
                if hidden_depth is not None and len(parents) < hidden_depth:
                    hidden_depth = None
            if match[1]:
                continue

        attrs: dict[str, str | None] = {}
        spread = False
        self_closing = raw_attrs.endswith("/")
        for attr in (_JSX_ATTR_RE if jsx else _HTML_ATTR_RE).finditer(raw_attrs):
            if attr[1] is None:
                if jsx or not language:
                    spread |= bool(_JSX_SPREAD.match(original_attrs, attr.start() + 1))
                continue
            name = attr[1].lower()
            literal = next((value for value in attr.groups()[1:] if value is not None), None)
            if jsx and attr[4] is not None:
                literal = _simple_jsx_value(
                    original_attrs[attr.start(4) : attr.end(4)].strip(), name
                )
            elif literal is not None:
                literal = (
                    _JSX_ENTITY.sub(lambda m: unescape(m[0]), literal) if jsx else unescape(literal)
                )
            elif jsx and name.startswith("aria-"):
                literal = "true"
            if jsx and name == "hidden" and literal == "":
                continue
            attrs[name] = literal
            # A slash attached to an unquoted HTML value is part of the value.
            if not jsx and attr[4] is not None and attr.end() == len(raw_attrs):
                self_closing = False
        tabindex = (attrs.get("tabindex") or "").strip()
        intrinsic = not jsx or (tag[0].islower() and "." not in tag)
        if intrinsic and re.fullmatch(r"\+?0*[1-9][0-9]*", tabindex):
            issues.append(
                AccessibilityIssue(
                    turn_idx,
                    "ACC002",
                    "warning",
                    "2.4.3 Focus Order",
                    f"Positive tabindex on <{tag}> overrides the natural focus order.",
                )
            )
        hidden = hidden_depth is not None or (
            intrinsic
            and ("hidden" in attrs or (attrs.get("aria-hidden") or "").strip().lower() == "true")
        )
        if tag == "iframe":
            controls += 1
            role = (attrs.get("role") or "").strip().lower()
            if not (
                hidden
                or role in {"presentation", "none"}
                or spread
                or _has_nonempty_accessible_attr(attrs)
            ):
                issues.append(
                    AccessibilityIssue(
                        turn_idx,
                        "ACC002",
                        "error",
                        "4.1.2 Name, Role, Value",
                        "HTML <iframe> is missing a title, aria-label, or aria-labelledby.",
                    )
                )
        if (
            tag == "svg"
            and not inside_link
            and not any(p in {"a", "button", "svg"} for p in parents)
        ):
            images += 1
            role = (attrs.get("role") or "").strip().lower()
            if not (
                hidden
                or role in {"presentation", "none"}
                or any((attrs.get(k) or "").strip() for k in ("aria-label", "aria-labelledby"))
            ):
                if self_closing:
                    issues.append(_unnamed_svg_issue(turn_idx))
                else:
                    unnamed_svg_depth = len(parents) + 1

        direct_title = tag == "title" and unnamed_svg_depth == len(parents)
        if self_closing or tag in _VOID_TAGS:
            continue
        if tag in _RAW_END_TAGS:
            if tag == "title" and "svg" in parents:
                tokens = _JSX_TITLE_END if jsx else _SVG_TITLE_END
                end = next((m for m in tokens.finditer(html, pos) if m["end"]), None)
            else:
                end = _RAW_END_TAGS[tag].search(html, pos)
            if direct_title:
                title = html[pos : end.start() if end else len(html)].strip()
                if jsx:
                    title = _JSX_TEXT_CHILD.sub(
                        lambda m: escape(_simple_jsx_value(m[1].strip(), "title")), title
                    )
                title = _TITLE_MARKUP_RE.sub(lambda m: escape(m[1] or ""), title)
                title = (
                    _JSX_ENTITY.sub(lambda m: unescape(m[0]), title) if jsx else unescape(title)
                ).strip()
                if title:
                    unnamed_svg_depth = None
            pos = end.end() if end else len(html)
        else:
            parents.append(tag)
            if not jsx and tag == "p":
                paragraph_depth = len(parents)
            if hidden and hidden_depth is None:
                hidden_depth = len(parents)

    if unnamed_svg_depth is not None:
        issues.append(_unnamed_svg_issue(turn_idx))
    return images, controls


def _unnamed_svg_issue(turn_idx: int) -> AccessibilityIssue:
    return AccessibilityIssue(
        turn_idx,
        "ACC001",
        "error",
        "1.1.1 Non-text Content",
        "Standalone <svg> has no title child, aria-label, or aria-labelledby.",
    )


def _mask_markdown_literal(match: re.Match[str]) -> str:
    """Hide tag openers in literal Markdown without joining markup across a delimiter."""
    if match["ticks"] or match["escaped"] or match["image_alt"] is not None:
        return match[0].replace("<", " ")
    if match["link_label"] is not None:
        label = _MARKDOWN_UI_RE.sub(_mask_markdown_literal, match["link_label"])
        suffix = match.end("link_label") - match.start()
        return "[" + label + match[0][suffix:].replace("<", " ")
    return match[0]


def _check_html_fragment(
    html: str,
    *,
    turn_idx: int,
    strict_headings: bool,
    issues: list[AccessibilityIssue],
    language: str,
    link_labels: list[range],
) -> tuple[int, int, int]:
    """Audit one HTML/JSX fragment and return (images, controls, links) checked."""
    imgs = 0
    controls = 0
    links = 0
    html_lower = html.lower()
    if "<iframe" in html_lower or "tabindex" in html_lower or "<svg" in html_lower:
        markup = (
            _MARKDOWN_UI_RE.sub(_mask_markdown_literal, html)
            if not language and ("`" in html or "](" in html or "\\<" in html)
            else html
        )
        imgs, controls = _check_embedded_elements(
            markup, turn_idx, issues, language=language, link_labels=link_labels
        )

    label_for_ids: set[str] = set()
    wrapped_control_spans: list[tuple[int, int]] = []
    if "<label" in html_lower:
        for lm in _HTML_LABEL_FOR_RE.finditer(html):
            for g in lm.groups():
                if g and g.strip():
                    label_for_ids.add(g.strip())
        wrapped_control_spans = [(m.start(), m.end()) for m in _HTML_LABEL_BLOCK_RE.finditer(html)]

    # ACC001: HTML/JSX <img>
    img_matches = _HTML_IMG_RE.finditer(html) if "<img" in html_lower else ()
    for m in img_matches:
        imgs += 1
        attrs = _parse_attrs(m.group(1))
        if "alt" not in attrs or attrs["alt"] is None:
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail="HTML <img> element is missing an alt attribute.",
                )
            )
            continue
        alt_val = attrs["alt"].strip()
        role_val = (attrs.get("role") or "").strip().lower()
        aria_hidden = (attrs.get("aria-hidden") or "").strip().lower() == "true"
        if alt_val == "":
            if role_val in {"presentation", "none"} or aria_hidden:
                continue
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail=(
                        'HTML <img> has empty alt="" without role="presentation" or '
                        'aria-hidden="true".'
                    ),
                )
            )
        elif _GENERIC_ALT_RE.match(alt_val):
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail=f"HTML <img> uses generic or filename-only alt text ({alt_val!r}).",
                )
            )

    # ACC002: <button>
    btn_matches = _HTML_BUTTON_RE.finditer(html) if "<button" in html_lower else ()
    for m in btn_matches:
        controls += 1
        attrs = _parse_attrs(m.group(1))
        inner = m.group(2)
        if _has_nonempty_accessible_attr(attrs):
            continue
        if _inner_visible_text(inner) or _inner_has_accessible_child(inner):
            continue
        issues.append(
            AccessibilityIssue(
                turn_index=turn_idx,
                rule_id="ACC002",
                severity="error",
                wcag_criterion="4.1.2 Name, Role, Value",
                detail="HTML <button> has no visible text, aria-label, or accessible icon alt.",
            )
        )

    # ACC002 & ACC003: <a> links
    anchor_matches = _HTML_ANCHOR_RE.finditer(html) if "<a" in html_lower else ()
    for m in anchor_matches:
        links += 1
        attrs = _parse_attrs(m.group(1))
        inner = m.group(2)
        visible = _inner_visible_text(inner)
        if not _has_nonempty_accessible_attr(attrs):
            if not visible and not _inner_has_accessible_child(inner):
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC002",
                        severity="error",
                        wcag_criterion="4.1.2 Name, Role, Value",
                        detail="HTML <a> link has no visible label or aria-label.",
                    )
                )
                continue
        norm_text = visible.lower().rstrip(".!?:").strip()
        if norm_text in _AMBIGUOUS_LINK_TEXTS and not (attrs.get("aria-label") or "").strip():
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC003",
                    severity="error",
                    wcag_criterion="2.4.4 Link Purpose",
                    detail=f"HTML <a> uses non-descriptive ambiguous link text ({visible!r}).",
                )
            )

    # ACC002: Form controls (<input>, <select>, <textarea>)
    ctrl_matches = (
        _HTML_CONTROL_RE.finditer(html)
        if ("<input" in html_lower or "<select" in html_lower or "<textarea" in html_lower)
        else ()
    )
    for m in ctrl_matches:
        tag = m.group(1).lower()
        attrs = _parse_attrs(m.group(2))
        input_type = (attrs.get("type") or "text").strip().lower()
        if tag == "input" and input_type in _SKIP_INPUT_TYPES:
            continue
        controls += 1
        if tag == "input" and input_type == "image":
            alt_val = (attrs.get("alt") or "").strip()
            if not alt_val and not _has_nonempty_accessible_attr(attrs):
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC001",
                        severity="error",
                        wcag_criterion="1.1.1 Non-text Content",
                        detail='<input type="image"> is missing alt or aria-label.',
                    )
                )
            continue

        if _has_nonempty_accessible_attr(attrs):
            continue
        ctrl_id = (attrs.get("id") or "").strip()
        if ctrl_id and ctrl_id in label_for_ids:
            continue
        pos = m.start()
        if any(s <= pos <= e for s, e in wrapped_control_spans):
            continue
        issues.append(
            AccessibilityIssue(
                turn_index=turn_idx,
                rule_id="ACC002",
                severity="error",
                wcag_criterion="4.1.2 Name, Role, Value",
                detail=(
                    f"Form control <{tag}> lacks an associated <label>, aria-label, "
                    "or aria-labelledby."
                ),
            )
        )

    # ACC002: Non-semantic clickable <div> / <span> with onClick
    click_matches = _HTML_CLICKABLE_NONSEMANTIC_RE.finditer(html) if "onclick" in html_lower else ()
    for m in click_matches:
        tag = m.group(1).lower()
        attrs = _parse_attrs(m.group(2))
        if "onclick" not in attrs:
            continue
        controls += 1
        has_role = bool((attrs.get("role") or "").strip())
        has_tabindex = "tabindex" in attrs and (attrs.get("tabindex") or "").strip() != ""
        if not (has_role and has_tabindex):
            missing = []
            if not has_role:
                missing.append("role")
            if not has_tabindex:
                missing.append("tabIndex")
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC002",
                    severity="error",
                    wcag_criterion="2.1.1 Keyboard",
                    detail=(
                        f"Clickable <{tag} onClick=...> is missing keyboard/ARIA attribute(s): "
                        + ", ".join(missing)
                        + "."
                    ),
                )
            )

    # ACC003: HTML heading jumps
    if "<h" in html_lower:
        prev_level: int | None = None
        severity = "error" if strict_headings else "warning"
        for hm in _HTML_HEADING_RE.finditer(html):
            level = int(hm.group(1))
            if prev_level is not None and level - prev_level > 1:
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC003",
                        severity="warning" if severity == "warning" else "error",
                        wcag_criterion="1.3.1 Info and Relationships",
                        detail=(
                            f"HTML heading skips level(s) from <h{prev_level}> directly to "
                            f"<h{level}>."
                        ),
                    )
                )
            prev_level = level

    return imgs, controls, links


def audit_accessibility(
    target: Cassette | Path | str,
    *,
    strict_headings: bool = False,
    max_consecutive_emoji: int = 5,
    encryption_key: str | bytes | None = None,
) -> AccessibilityReport:
    """Audit assistant Markdown and HTML/JSX output for WCAG 2.2 / EAA accessibility issues."""
    if max_consecutive_emoji < 1:
        raise ValueError("max_consecutive_emoji must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[AccessibilityIssue] = []
    evaluated_turns = 0
    checked_images = 0
    checked_controls = 0
    checked_links = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            text = _extract_assistant_text(inter)
            if not text.strip():
                continue
            evaluated_turns += 1

            ui_fragments: list[tuple[str, str]] = []
            if "```" in text:
                for fm in _CODE_FENCE_RE.finditer(text):
                    lang = fm.group(1).strip().lower().split()[0] if fm.group(1).strip() else ""
                    if lang in _UI_FENCE_LANGS:
                        ui_fragments.append((fm.group(2), lang))
                prose = _CODE_FENCE_RE.sub("", text)
            else:
                prose = text

            # ACC001: Markdown images outside code fences
            if "![" in prose:
                for im in _MD_IMAGE_RE.finditer(prose):
                    checked_images += 1
                    alt = im.group(1).strip()
                    if not alt:
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC001",
                                severity="error",
                                wcag_criterion="1.1.1 Non-text Content",
                                detail="Markdown image has empty alt text: ![](...).",
                            )
                        )
                    elif _GENERIC_ALT_RE.match(alt):
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC001",
                                severity="error",
                                wcag_criterion="1.1.1 Non-text Content",
                                detail=(
                                    f"Markdown image uses generic or filename-only alt text "
                                    f"({alt!r})."
                                ),
                            )
                        )

            link_labels: list[range] = []
            # ACC003: Markdown ambiguous links
            if "](" in prose:
                for lm in _MD_LINK_RE.finditer(prose):
                    checked_links += 1
                    link_labels.append(range(*lm.span(1)))
                    label = lm.group(1).strip()
                    norm_label = label.lower().rstrip(".!?:").strip()
                    if norm_label in _AMBIGUOUS_LINK_TEXTS:
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC003",
                                severity="error",
                                wcag_criterion="2.4.4 Link Purpose",
                                detail=f"Markdown link uses ambiguous text ({label!r}).",
                            )
                        )

            # ACC003: Markdown heading jumps
            if "#" in prose:
                _check_markdown_headings(
                    prose,
                    turn_idx=turn_idx,
                    strict_headings=strict_headings,
                    issues=issues,
                )

            # HTML/JSX checks in unfenced prose and UI code fences
            for fragment, language in [(prose, ""), *ui_fragments]:
                if "<" not in fragment:
                    continue
                imgs, ctrls, lnks = _check_html_fragment(
                    fragment,
                    turn_idx=turn_idx,
                    strict_headings=strict_headings,
                    issues=issues,
                    language=language,
                    link_labels=[] if language else link_labels,
                )
                checked_images += imgs
                checked_controls += ctrls
                checked_links += lnks

            prose_is_ascii = prose.isascii()

            # ACC004: Unfenced box-drawing / ASCII-art tables
            if not prose_is_ascii or "+" in prose:
                box_lines = 0
                for line in prose.splitlines():
                    if (
                        not prose_is_ascii and _BOX_DRAWING_LINE_RE.search(line)
                    ) or _ASCII_BOX_LINE_RE.match(line):
                        box_lines += 1
                if box_lines >= 2:
                    issues.append(
                        AccessibilityIssue(
                            turn_index=turn_idx,
                            rule_id="ACC004",
                            severity="warning",
                            wcag_criterion="1.1.1 Non-text Content",
                            detail=(
                                f"Detected {box_lines} unfenced box-drawing/ASCII-art lines "
                                "outside code blocks; use semantic Markdown tables instead."
                            ),
                        )
                    )

            # ACC004: Consecutive emoji flood outside code blocks
            if not prose_is_ascii:
                run_count = 0
                last_end = -1
                max_run = 0
                for em in _EMOJI_UNIT_RE.finditer(prose):
                    if last_end != -1 and prose[last_end : em.start()].strip() == "":
                        run_count += 1
                    else:
                        run_count = 1
                    last_end = em.end()
                    if run_count > max_run:
                        max_run = run_count
                if max_run > max_consecutive_emoji:
                    issues.append(
                        AccessibilityIssue(
                            turn_index=turn_idx,
                            rule_id="ACC004",
                            severity="warning",
                            wcag_criterion="1.1.1 Non-text Content",
                            detail=(
                                f"Detected {max_run} consecutive emojis "
                                f"(cap={max_consecutive_emoji}), causing excessive "
                                "screen-reader speech verbosity."
                            ),
                        )
                    )

    cpath_str = str(target.path) if isinstance(target, Cassette) else str(target)
    return AccessibilityReport(
        cassette_path=cpath_str,
        evaluated_turns=evaluated_turns,
        checked_images=checked_images,
        checked_controls=checked_controls,
        checked_links=checked_links,
        issues=issues,
    )


def render_accessibility_text(report: AccessibilityReport) -> str:
    """Render human-readable text summary of WCAG 2.2 accessibility audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Accessibility Audit [{status}] ({report.cassette_path})",
        f"Turns: {report.evaluated_turns} | Images: {report.checked_images} | "
        f"Controls: {report.checked_controls} | Links: {report.checked_links} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"(WCAG {issue.wcag_criterion}): {issue.detail}"
        )
    return "\n".join(lines)


def render_accessibility_markdown(report: AccessibilityReport) -> str:
    """Render Markdown summary of WCAG 2.2 accessibility audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## WCAG 2.2 / EAA Accessibility Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Evaluated turns**: {report.evaluated_turns}",
        f"- **Checked images / controls / links**: "
        f"{report.checked_images} / {report.checked_controls} / {report.checked_links}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | WCAG | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"{i.wcag_criterion} | {i.detail} |"
            )
    return "\n".join(lines)


def run_a11y_audit_cli(
    target: Path,
    *,
    strict_headings: bool = False,
    max_consecutive_emoji: int = 5,
    fail_on_warnings: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape a11y-audit`."""
    try:
        report = audit_accessibility(
            target,
            strict_headings=strict_headings,
            max_consecutive_emoji=max_consecutive_emoji,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_accessibility_markdown(report)
    else:
        rendered = render_accessibility_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    if not report.passed:
        return 1
    if fail_on_warnings and report.issues:
        return 1
    return 0
