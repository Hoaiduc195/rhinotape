"""Tests for WCAG 2.2 / EAA accessibility auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_accessibility,
    render_accessibility_markdown,
    render_accessibility_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_accessible_markdown_and_ui_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_a11y.tape.json"
    reply = (
        "# Dashboard Guide\n\n"
        "## Images & Links\n\n"
        "![Sales chart showing Q4 growth](https://example.com/chart.png)\n\n"
        "Review [Q4 Financial Summary](https://example.com/q4) or look at the table:\n\n"
        "| Region | Revenue |\n| --- | --- |\n| US | $10M |\n\n"
        "```html\n"
        '<img src="deco.png" alt="" aria-hidden="true" />\n'
        '<label for="email">Work Email</label>\n'
        '<input id="email" type="email" />\n'
        '<button type="button" aria-label="Close modal">X</button>\n'
        '<div role="button" tabIndex="0" onClick="save()">Save</div>\n'
        '<div onClick={() => save()} role="button" tabIndex={0}>Save JSX</div>\n'
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Build accessible dashboard", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is True
    assert report.issues == []
    assert report.checked_images >= 2
    assert report.checked_controls >= 3
    assert report.checked_links >= 1
    assert "PASS" in render_accessibility_text(report)
    assert "PASS" in render_accessibility_markdown(report)


def test_acc001_missing_or_generic_alt_text(tmp_path: Path) -> None:
    p = tmp_path / "acc001.tape.json"
    reply = (
        "![](https://example.com/hero.png)\n"
        "![screenshot_2026.png](https://example.com/s.png)\n"
        '```html\n<img src="photo.jpg" />\n<img src="b.jpg" alt="image" />\n```'
    )
    cas = CassetteBuilder(p).add_openai_chat("Show screenshots", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is False
    acc1 = [i for i in report.issues if i.rule_id == "ACC001"]
    assert len(acc1) == 4


def test_acc002_unlabeled_controls_and_nonsemantic_onclick(tmp_path: Path) -> None:
    p = tmp_path / "acc002.tape.json"
    reply = (
        "```jsx\n"
        '<input type="text" placeholder="Search" />\n'
        "<button><svg></svg></button>\n"
        "<div onClick={() => submit()}>Submit</div>\n"
        '<span onClick="open()" role="button">Open</span>\n'
        "```"
    )
    cas = CassetteBuilder(p).add_openai_chat("Render form", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is False
    acc2 = [i for i in report.issues if i.rule_id == "ACC002"]
    assert len(acc2) == 4


def test_acc003_ambiguous_links_and_skipped_headings(tmp_path: Path) -> None:
    p = tmp_path / "acc003.tape.json"
    reply = (
        "# Overview\n\n"
        "### Details Skipped Level Two\n\n"
        "Please [click here](https://example.com/docs) or [Read More](https://example.com/more).\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Write docs", reply=reply).build()
    warn_report = audit_accessibility(cas, strict_headings=False)
    assert warn_report.passed is False  # ambiguous links are errors
    assert any(i.rule_id == "ACC003" and i.severity == "warning" for i in warn_report.issues)

    # Headings-only check: warning when strict_headings=False, error when strict_headings=True
    h_only = CassetteBuilder(p).add_openai_chat("Outline", reply="# H1\n\n### H3\n").build()
    assert audit_accessibility(h_only, strict_headings=False).passed is True
    assert audit_accessibility(h_only, strict_headings=True).passed is False


def test_acc004_box_drawing_and_emoji_flood(tmp_path: Path) -> None:
    p = tmp_path / "acc004.tape.json"
    reply = "┌──────┬──────┐\n│ Name │ Role │\n└──────┴──────┘\n\nGreat launch! 🔥🔥🔥🔥🔥🔥🔥\n"
    cas = CassetteBuilder(p).add_openai_chat("Show table", reply=reply).build()
    report = audit_accessibility(cas, max_consecutive_emoji=5)
    acc4 = [i for i in report.issues if i.rule_id == "ACC004"]
    assert len(acc4) == 2
    assert all(i.severity == "warning" for i in acc4)
    assert report.passed is True  # warnings alone keep passed=True


def test_fenced_non_ui_code_blocks_are_not_false_positives(tmp_path: Path) -> None:
    p = tmp_path / "code.tape.json"
    reply = (
        "Here is a Python comment & ASCII diagram:\n\n"
        "```python\n"
        "# section 1\n"
        "### skipped level comment\n"
        "x = '![alt](not_rendered)'\n"
        "```\n\n"
        "```text\n"
        "+----+----+\n"
        "| a  | b  |\n"
        "+----+----+\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Show python", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is True
    assert report.issues == []


def test_session_assert_accessible_output(tmp_path: Path) -> None:
    p = tmp_path / "sess_a11y.tape.json"
    CassetteBuilder(p).add_openai_chat(
        "Link me",
        reply="See [click here](https://example.com) for info.",
    ).save(p)
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Link me"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="ACC003"):
            session.assert_accessible_output()


def test_cli_a11y_audit_json_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_a11y.tape.json"
    md_out = tmp_path / "a11y.md"
    CassetteBuilder(p).add_openai_chat("Show image", reply="![](https://x.test/a.png)").save(p)

    assert main(["a11y-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "ACC001"

    assert main(["a11y-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "WCAG 2.2 / EAA Accessibility Audit" in md_out.read_text(encoding="utf-8")


def test_cli_a11y_audit_fail_on_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_warn.tape.json"
    CassetteBuilder(p).add_openai_chat("Headings", reply="# Title\n\n### Subsection\n").save(p)

    assert main(["a11y-audit", str(p)]) == 0
    _ = capsys.readouterr()
    assert main(["a11y-audit", str(p), "--fail-on-warnings"]) == 1
    assert "ACC003" in capsys.readouterr().out


def test_ascii_prose_fast_paths_and_punctuation_link_labels() -> None:
    from rhinotape.accessibility_audit import audit_accessibility

    cas = (
        CassetteBuilder()
        .add_openai_chat("Plain", reply="Pure ASCII explanation without markup or emojis.")
        .add_openai_chat("Box", reply="+----+----+\n| A  | B  |\n+----+----+")
        .add_openai_chat("Link", reply='<a href="/docs">Click here!</a>')
        .build()
    )
    rep = audit_accessibility(cas)
    assert rep.evaluated_turns == 3
    assert [(i.turn_index, i.rule_id) for i in rep.issues] == [(1, "ACC004"), (2, "ACC003")]


@pytest.mark.parametrize("language", ["html", "jsx"])
def test_iframe_names_and_svg_titles(language: str) -> None:
    reply = (
        '<iframe src="/map" title=" "></iframe><iframe title="Directions"></iframe>'
        '<iframe aria-label="Timetable"></iframe><iframe aria-labelledby="map"></iframe>'
        '<iframe aria-hidden="true"></iframe>'
        "<svg><g><title>Path only</title></g></svg><svg><title> </title></svg>"
        "<svg><title>Elevation profile</title><svg/></svg>"
        '<svg aria-label="Road"/><svg aria-labelledby="legend"/>'
        '<svg role="none"/><svg role="presentation"/><svg aria-hidden="true"/>'
        '<button aria-label="Save"><svg/></button><a href="/">Home<svg/></a>'
    )
    cas = (
        CassetteBuilder()
        .add_openai_chat("Make a map", reply=f"```{language}\n{reply}\n```")
        .build()
    )
    report = audit_accessibility(cas)
    assert (report.checked_images, report.checked_controls, report.checked_links) == (8, 6, 1)
    assert [(i.rule_id, i.severity) for i in report.issues] == [
        ("ACC002", "error"),
        ("ACC001", "error"),
        ("ACC001", "error"),
    ]


def test_positive_tabindex_in_saved_html_and_jsx(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "focus.tape.json"
    reply = (
        '<input aria-label="City" tabindex="+02"><span tabindex="-1">Skip</span>'
        '<p data-tabindex="5">tabindex="8"</p><div tabindex="0"></div>'
        "\n```jsx\n<button onClick={() => save()} tabIndex={3}>Save</button>"
        "<div tabIndex={index} /><div tabIndex={-2} /><div tabIndex={0} />\n```"
    )
    CassetteBuilder(path).add_openai_chat("Show form", reply=reply).save(path)
    assert main(["a11y-audit", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"]
    assert [(i["rule_id"], i["severity"], i["wcag_criterion"]) for i in payload["issues"]] == [
        ("ACC002", "warning", "2.4.3 Focus Order"),
        ("ACC002", "warning", "2.4.3 Focus Order"),
    ]
    assert main(["a11y-audit", str(path), "--fail-on-warnings"]) == 1


def test_svg_names_and_focus_attributes_use_markup_context() -> None:
    reply = (
        '<!-- <svg/><iframe/><b tabindex="2"> -->'
        '<script>const sample = "<svg/>";</script><textarea aria-label="Code"><svg/></textarea>'
        '<iframe title={" "}><svg/></iframe><iframe aria-hidden={true}/>'
        '<button onClick={() => { save(); }} tabIndex={"4"}>Save</button>'
        '<svg aria-label={""}/><svg aria-label="&nbsp;"/>'
        "<svg><title>&nbsp;</title></svg><svg><title>Crossings</title></svg>"
        "</aside><svg><g></svg><svg>"
    )
    report = audit_accessibility(
        CassetteBuilder().add_openai_chat("Render", reply=f"```jsx\n{reply}\n```").build()
    )
    assert (report.checked_images, report.checked_controls) == (6, 4)
    assert [(i.rule_id, i.severity) for i in report.issues] == [
        ("ACC002", "error"),
        ("ACC002", "warning"),
        *(("ACC001", "error") for _ in range(5)),
    ]


@pytest.mark.parametrize(
    ("markup", "expected_errors"),
    [
        ("<iframe {...frameProps} />", 0),
        ('<iframe {...frameProps} title="" /><iframe title="" {...frameProps} />', 0),
        ('<iframe role="none" /><iframe role="presentation" />', 0),
        ("<iframe aria-hidden={true} /><iframe title={label} />", 0),
        ('<iframe/><iframe title="" /><iframe title={" "} />', 3),
        (
            r'<iframe title={"\u0020"}/><iframe title={"\x20"}/>'
            r'<iframe title={"Map/name"}/><iframe title={"\u{ffffff}"}/>',
            2,
        ),
        ('<iframe data-note="{...frameProps}" /><iframe data={other} />', 2),
        ("<iframe title={null} /><iframe title={undefined} />", 2),
    ],
)
def test_jsx_iframe_names_and_spread_props(markup: str, expected_errors: int) -> None:
    reply = f"```jsx\n{markup}\n```"
    report = audit_accessibility(
        CassetteBuilder().add_openai_chat("Embed map", reply=reply).build()
    )
    assert report.checked_controls == markup.count("<iframe")
    assert [(i.rule_id, i.severity) for i in report.issues] == [
        ("ACC002", "error")
    ] * expected_errors


def test_only_intrinsic_elements_and_literal_focus_order_are_checked() -> None:
    reply = (
        "Use `<iframe />` as an example.\n"
        "```tsx\n<Frame tabIndex={3}/><ui.Frame tabIndex={4}/><Svg/>"
        "<div tabIndex={order + 1} />"
        '<input aria-label="Name" data-note="tabindex=2"/>\n```\n'
        '```python\nexample = "<svg/>"\n```'
    )
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Example", reply=reply).build())
    assert (report.checked_images, report.checked_controls) == (0, 1)
    assert not report.issues


@pytest.mark.parametrize(
    ("reply", "counts", "rules"),
    [
        ('<span title="`"><iframe></iframe></span><span title="`"></span>', (0, 1), ["ACC002"]),
        (
            '```jsx\n<div>{/* note */ "Hi"}<iframe/><svg/>{/* end */}</div>\n```',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        (
            '```jsx\n<iframe {...frameProps} /><iframe title=""/>\n```',
            (0, 2),
            ["ACC002"],
        ),
        (
            '```jsx\n<svg><title>{""}</title></svg><svg><title>{"Map"}</title></svg>\n```',
            (2, 0),
            ["ACC001"],
        ),
        ("```jsx\n<iframe aria-hidden /><svg aria-hidden />\n```", (1, 1), []),
        (
            "```html\n<iframe aria-hidden></iframe><svg aria-hidden/>\n```",
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        (
            '<section><p aria-hidden="true">Draft</section><iframe></iframe><svg></svg>',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        ('<table><tr><td aria-hidden="true">Draft<td><svg/></table>', (1, 0), ["ACC001"]),
        ("<!-- <Widget/> --><IFRAME></IFRAME>", (0, 1), ["ACC002"]),
        ('```jsx\n<>{/* <iframe/> */}<iframe title="Map"/></>\n```', (0, 2), ["ACC002"]),
        ("```tsx\nfunction Embed(){return<iframe/>}\n```", (0, 1), ["ACC002"]),
        (
            '```jsx\n<iframe role={none}/><iframe role={mode}/><iframe role={"none"}/>\n```',
            (0, 3),
            ["ACC002", "ACC002"],
        ),
        (
            "```jsx\n" r'<iframe title={"\n"}/><div tabIndex={2}/>' "\n```",
            (0, 1),
            ["ACC002", "ACC002"],
        ),
        (
            '```jsx\n<Box aria-hidden="true"><iframe/><svg/></Box>\n```',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        ('```jsx\n<div aria-hidden="true"><iframe/><svg/></div>\n```', (1, 1), []),
        (
            '<p aria-hidden="true">Internal<p>Map<iframe></iframe><svg></svg>',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        (
            '```tsx\nuseState<number>(0); const sample = "<iframe/>"; '
            'return <iframe title="Map"/>;\n```',
            (0, 2),
            ["ACC002"],
        ),
        ('```jsx\n<>"<iframe/>"</>\n```', (0, 1), ["ACC002"]),
        ('<iframe title="`help`"></iframe><svg><title>`help`</title></svg>', (1, 1), []),
        ("```jsx\n<iframe{...props}/><iframe/>\n```", (0, 2), ["ACC002"]),
        ("```jsx\n<iframe title={``}/><div tabIndex={`2`}/>\n```", (0, 1), ["ACC002", "ACC002"]),
        (
            "<svg><![CDATA[<title>example</title>]]></svg>"
            "<svg><title><![CDATA[Example]]></title></svg>",
            (2, 0),
            ["ACC001"],
        ),
        ('```tsx\n<ui.Frame tabIndex="2" /><PDFViewer tabIndex="2" />\n```', (0, 0), []),
        ('<div tabindex="2"></div>', (0, 0), ["ACC002"]),
        (
            '<p aria-hidden="true">Internal<section><iframe></iframe><svg/></section>',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        ('<section aria-hidden="true"><p><iframe></iframe><svg/></p></section>', (1, 1), []),
        ('<ul><li aria-hidden="true">Key<li><svg/></ul>', (1, 0), ["ACC001"]),
        (
            '```jsx\n// example: <iframe/>\n<p>Preview // <iframe/> or "<iframe/>"</p>\n```',
            (0, 3),
            ["ACC002", "ACC002", "ACC002"],
        ),
        (
            '```jsx\n<p>{("<iframe />")}</p><svg><title>{""}</title></svg>\n```',
            (1, 1),
            ["ACC002", "ACC001"],
        ),
        ("```jsx\n<iframe title={\n```", (0, 0), []),
    ],
)
def test_markup_context(reply: str, counts: tuple[int, int], rules: list[str]) -> None:
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Example", reply=reply).build())
    assert (report.checked_images, report.checked_controls) == counts
    assert [i.rule_id for i in report.issues] == rules


def test_jsx_numeric_and_string_literals() -> None:
    reply = (
        "```jsx\n<div tabIndex={2.0}/><div tabIndex={2e0}/><div tabIndex={0x2}/>"
        "<div tabIndex={0x0}/><div tabIndex={0.2}/><div tabIndex={index}/>"
        r'<iframe title={"\u{20}"}/><iframe title={"\u{1f5fa}"}/>'
        "\n```"
    )
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Map", reply=reply).build())
    assert (report.checked_controls, report.checked_images) == (2, 0)
    assert [(i.rule_id, i.severity) for i in report.issues] == [
        ("ACC002", "warning"),
        ("ACC002", "warning"),
        ("ACC002", "warning"),
        ("ACC002", "error"),
    ]


def test_literal_html_braces_and_jsx_focus_order() -> None:
    text = "<iframe aria-hidden={true}></iframe><div tabindex={2}></div>"
    for language, severity in [("html", "error"), ("jsx", "warning")]:
        report = audit_accessibility(
            CassetteBuilder().add_openai_chat("Map", reply=f"```{language}\n{text}\n```").build()
        )
        assert [(i.rule_id, i.severity) for i in report.issues] == [("ACC002", severity)]


@pytest.mark.parametrize("language", ["", "html", "htm", "jsx", "tsx"])
def test_fence_sets_frame_casing(language: str) -> None:
    markup = (
        '<span data-note="state={value}"></span><Widget/>'
        '<Iframe title=""></Iframe><IFRAME title="Map"></IFRAME>'
        '<iframe title=""></iframe><iframe title="Map"></iframe>'
    )
    text = f"```{language}\n{markup}\n```" if language else markup
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Map", reply=text).build())
    jsx = language in {"jsx", "tsx"}
    assert report.checked_controls == (2 if jsx else 4)
    assert [(i.rule_id, i.severity) for i in report.issues] == [("ACC002", "error")] * (
        1 if jsx else 2
    )


def test_unfenced_spread_does_not_change_other_frames() -> None:
    text = '<iframe {...props} /><iframe data-note="{...props}" /><Iframe title=""></Iframe>'
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Map", reply=text).build())
    assert report.checked_controls == 3
    assert [(i.rule_id, i.severity) for i in report.issues] == [("ACC002", "error")] * 2


@pytest.mark.parametrize(
    ("text", "images", "frames", "rules"),
    [
        ("<iframe hidden></iframe><iframe></iframe>", 0, 2, ["ACC002"]),
        ("```jsx\n<iframe hidden /><iframe hidden={false} />\n```", 0, 2, ["ACC002"]),
        ('[Guide](/docs "Use <iframe>")', 0, 0, []),
        ('[Guide](/docs "Use <iframe>") then <iframe></iframe>', 0, 1, ["ACC002"]),
        ('<iframe {...props } /><iframe data-note="{...props }" />', 0, 2, ["ACC002"]),
        ("```jsx\n<div tabIndex={1_000}/><div tabIndex={_3}/>\n```", 0, 0, ["ACC002"]),
        (
            "```jsx\n<iframe hidden={false /* visible */}/><iframe hidden={true}/>\n```",
            0,
            2,
            ["ACC002"],
        ),
        ("[Home <svg/>](/home) <svg/>", 1, 0, ["ACC001"]),
        ('![Diagram of <svg/>](/plan.png) and <svg aria-label="Map"/>', 2, 0, []),
        (r"Use \<iframe> for maps.", 0, 0, []),
        (r"\` <iframe></iframe> \`", 0, 1, ["ACC002"]),
        (r"\\` <iframe></iframe> `", 0, 0, []),
        ("[Map <svg/>](/wiki/Map_(overview)) <svg/>", 1, 0, ["ACC001"]),
        (
            "```jsx\n<iframe hidden={0.0}/><iframe hidden={collapsed}/><iframe hidden={1.5}/>\n```",
            0,
            3,
            ["ACC002", "ACC002"],
        ),
        ('```jsx\n<iframe title={false}/><iframe title="false"/>\n```', 0, 2, ["ACC002"]),
        ("```jsx\n<iframe hidden={0x0}/><iframe hidden={0x1}/>\n```", 0, 2, ["ACC002"]),
        (r"Use \<iframe> for maps. <iframe></iframe>", 0, 1, ["ACC002"]),
        (r"Escaped slash \\<iframe></iframe>", 0, 1, ["ACC002"]),
        ('```jsx\n<code>tag={"<iframe/>"}</code><iframe/>\n```', 0, 2, ["ACC002", "ACC002"]),
        (
            '```tsx\nconst id = <T,>(x:T) => x; const s = "<iframe/>"; return <iframe/>;\n```',
            0,
            2,
            ["ACC002", "ACC002"],
        ),
    ],
)
def test_literal_markup_review_cases(text: str, images: int, frames: int, rules: list[str]) -> None:
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=text).build())
    assert (report.checked_images, report.checked_controls) == (images, frames)
    assert [i.rule_id for i in report.issues] == rules


@pytest.mark.parametrize("language", ["jsx", "tsx"])
def test_component_functions_and_sample_strings(language: str) -> None:
    markup = (
        'const Panel = () => <iframe src="/map" />;\n'
        "export function Page() { return <div tabIndex={3} />; }\n"
        "const sample = String.raw`<button></button><iframe/>`;\n"
        "const Icon = () => <svg><title>Map</title></svg>;"
    )
    report = audit_accessibility(
        CassetteBuilder().add_openai_chat("Render", reply=f"```{language}\n{markup}\n```").build()
    )
    assert (report.checked_controls, report.checked_images) == (3, 1)
    assert sorted((i.rule_id, i.severity) for i in report.issues) == [
        ("ACC002", "error"),
        ("ACC002", "error"),
        ("ACC002", "error"),
        ("ACC002", "warning"),
    ]


@pytest.mark.parametrize(
    ("language", "markup", "counts", "outcomes"),
    [
        ("tsx", '<iframe title="Map" data-note={`/users/{id}?v=1`}/><iframe/>', (2, 0), ["error"]),
        (
            "jsx",
            "<iframe {...{style: {width: 320}}}/><b style={{x: {y: 0}}} tabIndex={2}/>",
            (1, 0),
            ["warning"],
        ),
        ("html", "<div id={panel}-hidden><iframe></iframe></div>", (1, 0), ["error"]),
        ("html", "<table><colgroup hidden><col><tr><td><svg/></table>", (0, 1), ["error"]),
        (
            "tsx",
            "<svg><title>{}</title></svg><svg><title>{false}{null}</title></svg>"
            '<svg><title>{""}Map</title></svg>',
            (0, 3),
            ["error", "error"],
        ),
        ("", "[![Map](/map.png) <svg/>](/docs) <svg/>", (0, 3), ["error", "error"]),
        ("jsx", '<iframe title="&nbsp"/><iframe title="&nbsp;"/>', (2, 0), ["error"]),
        (
            "tsx",
            '<div tabIndex={"1\\\n0"}/><iframe aria-labelledby/><iframe aria-labelledby={true}/>',
            (2, 0),
            ["warning"],
        ),
        (
            "jsx",
            "<iframe {other} /><b data={`a`} /><iframe title=broken <svg/>",
            (1, 1),
            ["error", "error"],
        ),
        ("jsx", '<iframe data-note={"}"} /><iframe title={"}"} />', (2, 0), ["error"]),
        ("html", "<iframe data-note=} tabindex=2></iframe>", (1, 0), ["warning", "error"]),
        (
            "jsx",
            '<iframe {...{title: "Map"}} /><iframe {...(props ?? {})} /><iframe/>',
            (3, 0),
            ["error"],
        ),
        (
            "tsx",
            '<iframe title={"&nbsp;"} /><div tabIndex={"&#49;"} />'
            '<svg><title>{"<map>"}</title></svg>',
            (1, 1),
            [],
        ),
        (
            "html",
            '<iframe title="&nbsp;"></iframe><div tabindex="&#49;"></div>',
            (1, 0),
            ["error", "warning"],
        ),
        (
            "jsx",
            '<iframe hidden="" /><iframe hidden /><iframe hidden={false} />',
            (3, 0),
            ["error", "error"],
        ),
        ("html", '<iframe hidden=""></iframe>', (1, 0), []),
        (
            "html",
            "<table><caption hidden>Draft<tbody><tr><td><iframe></iframe>"
            "</td></tr></tbody></table>",
            (1, 0),
            ["error"],
        ),
        (
            "html",
            "<table><colgroup hidden><col><thead><tr><td><svg/></thead></table>",
            (0, 1),
            ["error"],
        ),
        ("", "[Map <svg/>]() <svg/>", (0, 2), ["error", "error"]),
    ],
)
def test_literal_attributes_and_element_context(
    language: str, markup: str, counts: tuple[int, int], outcomes: list[str]
) -> None:
    text = f"```{language}\n{markup}\n```" if language else markup
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=text).build())
    assert (report.checked_controls, report.checked_images) == counts
    assert [issue.severity for issue in report.issues] == outcomes


def test_jsx_quoted_paths_and_title_children_keep_their_turns() -> None:
    turns = [
        r'<div data-path="C:\"><iframe src="/map"/></div>',
        r'<div data-path="C:\"><iframe title="Map"/></div>',
        "<svg><title>{/* TODO */}</title></svg>",
        "<svg><title>{/* TODO */}Map</title></svg>",
        "<svg><title>&nbsp</title></svg>",
        "<svg><title>&nbsp;</title></svg>",
        '<svg><title>{"Map"}</title></svg>',
    ]
    builder = CassetteBuilder()
    for markup in turns:
        builder.add_openai_chat("Render", reply=f"```jsx\n{markup}\n```")
    report = audit_accessibility(builder.build())
    assert (report.checked_controls, report.checked_images) == (2, 5)
    assert [(issue.turn_index, issue.rule_id, issue.severity) for issue in report.issues] == [
        (0, "ACC002", "error"),
        (2, "ACC001", "error"),
        (5, "ACC001", "error"),
    ]


def test_jsx_data_attributes_and_translator_comments() -> None:
    builder = CassetteBuilder()
    for markup in (
        '<iframe title="Map" data-é="{1}" />',
        '<iframe data-é="{1}" data-options={{"zoom": 2}} />',
        "<svg><title>{/* don't translate */}</title></svg>",
        "<svg><title>{/* don't translate */}Map</title></svg>",
    ):
        builder.add_openai_chat("Map", reply=f"```jsx\n{markup}\n```")
    report = audit_accessibility(builder.build())
    assert (report.checked_controls, report.checked_images) == (2, 2)
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [
        (1, "ACC002"),
        (2, "ACC001"),
    ]


@pytest.mark.parametrize("attr", ["data-é", "data-en"])
def test_html_data_value_is_separate_from_hidden(attr: str) -> None:
    markup = f'<iframe {attr}="hidden"></iframe><iframe hidden></iframe>'
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Frame", reply=markup).build())
    assert report.checked_controls == 2
    assert [(issue.rule_id, issue.severity) for issue in report.issues] == [("ACC002", "error")]


@pytest.mark.parametrize(
    ("language", "child"),
    [
        ("html", "<!-- </title> -->"),
        ("jsx", "{/* TODO: localize before </title> */}"),
        ("tsx", "{/* <title> is translated */}"),
    ],
)
def test_svg_title_comments_do_not_end_the_title(language: str, child: str) -> None:
    builder = CassetteBuilder()
    for value in ("", "Map"):
        svg = f"<svg><title>{child}{value}</title></svg>"
        builder.add_openai_chat("Map", reply=f"```{language}\n{svg}\n```")
    report = audit_accessibility(builder.build())
    assert report.checked_images == 2
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [(0, "ACC001")]


def test_html_nonbreaking_space_in_unquoted_attributes() -> None:
    builder = CassetteBuilder()
    for markup in (
        "<iframe data-description=Keep\u00a0hidden></iframe>",
        "<iframe data-description=Keep hidden></iframe>",
        "<iframe\u00a0hidden></iframe>",
    ):
        builder.add_openai_chat("Frame", reply=f"```html\n{markup}\n```")
    report = audit_accessibility(builder.build())
    assert report.checked_controls == 2
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [(0, "ACC002")]


@pytest.mark.parametrize("language", ["jsx", "tsx"])
def test_jsx_comments_around_static_props(language: str) -> None:
    builder = CassetteBuilder()
    for markup in (
        '<iframe title={"" /* TODO: } */} />',
        "<div tabIndex={3 // tab order\n} />",
        '<iframe title={"/* Map */"} />',
        "<div tabIndex={order /* preferred */} />",
        '<iframe title={/* localize */ "Map"} />',
    ):
        builder.add_openai_chat("Render", reply=f"```{language}\n{markup}\n```")
    report = audit_accessibility(builder.build())
    assert report.checked_controls == 3
    assert [(item.turn_index, item.severity) for item in report.issues] == [
        (0, "error"),
        (1, "warning"),
    ]


@pytest.mark.parametrize("language", ["jsx", "tsx"])
def test_frame_with_opaque_path_and_commented_spread(language: str) -> None:
    builder = CassetteBuilder()
    for attrs in (
        r'src={path.replace(/^\//, "")}',
        r'src={path.replace(/^\//, "")} title="Map"',
        "{/* defaults */ ...frameProps}",
        "data-props={/* defaults */ frameProps}",
    ):
        component = f"const Page = () => <iframe {attrs} />;"
        builder.add_openai_chat("Render", reply=f"```{language}\n{component}\n```")
    report = audit_accessibility(builder.build())
    assert report.checked_controls == 4
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [
        (0, "ACC002"),
        (3, "ACC002"),
    ]


@pytest.mark.parametrize(
    ("markdown", "links", "images"),
    [
        ("[Map <svg></svg>](/maps)", 1, 0),
        ("[Map <svg></svg>][home]\n\n[home]: /maps", 0, 1),
        ("[Map <svg></svg>][missing]\n\n[home]: /maps", 0, 1),
        ("[Map <svg></svg>][home]\n\n<!--\n[home]: /maps\n-->", 0, 1),
        ("[Map <svg></svg>][home]\n\n[home]:\n  /maps", 0, 1),
        ("[Map <svg></svg>]()", 0, 1),
    ],
)
def test_svg_ownership_follows_counted_markdown_links(
    markdown: str, links: int, images: int
) -> None:
    tape = CassetteBuilder().add_openai_chat("Map", reply=markdown).build()
    report = audit_accessibility(tape)
    assert (report.checked_links, report.checked_images) == (links, images)
    assert [item.rule_id for item in report.issues] == ["ACC001"] * images


def test_opaque_regex_and_division_keep_sibling_elements_visible() -> None:
    builder = CassetteBuilder()
    for expr in ("url.split(/[{]/)[0]", "width / scale"):
        markup = f"<><iframe src={{{expr}}} /><svg/></>"
        builder.add_openai_chat("Render", reply=f"```tsx\n{markup}\n```")
    report = audit_accessibility(builder.build())
    assert (report.checked_controls, report.checked_images) == (2, 2)
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [
        (0, "ACC002"),
        (0, "ACC001"),
        (1, "ACC002"),
        (1, "ACC001"),
    ]


def test_unfenced_frame_spread_accepts_a_leading_comment() -> None:
    builder = CassetteBuilder()
    for markup in (
        "<iframe {/* defaults */ ...frameProps} />",
        "<iframe data-defaults='...frameProps' />",
    ):
        builder.add_openai_chat("Render", reply=markup)
    report = audit_accessibility(builder.build())
    assert report.checked_controls == 2
    assert [(item.turn_index, item.rule_id) for item in report.issues] == [(1, "ACC002")]


@pytest.mark.parametrize("expr", ["width! / scale", "url.split(/* template */ /[{]/)[0]"])
def test_tsx_attribute_keeps_both_elements(expr: str) -> None:
    markup = f"<><iframe width={{{expr}}} /><svg/></>"
    reply = f"```tsx\n{markup}\n```"
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=reply).build())
    assert (report.checked_controls, report.checked_images) == (1, 1)
    assert [item.rule_id for item in report.issues] == ["ACC002", "ACC001"]


def test_tag_end_inside_unfenced_spread_comment() -> None:
    markup = "<iframe {/* width > 0 */ ...props} /><iframe/>"
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=markup).build())
    assert report.checked_controls == 2
    assert [item.rule_id for item in report.issues] == ["ACC002"]


@pytest.mark.parametrize(
    ("reply", "controls", "images", "rules"),
    [
        ('[<span title="](x)">Map</span>](/map) <svg></svg>', 0, 1, ["ACC001"]),
        ("[Map <svg/>](/map) <svg aria-label='Key'/>", 0, 1, []),
        (
            "```tsx\n<><iframe data-ok={!/[{]/.test(value)} /><svg/></>\n```",
            1,
            1,
            ["ACC002", "ACC001"],
        ),
        ('```jsx\n<iframe /* width > 0 */ title="Map" />\n```', 1, 0, []),
        ('```jsx\n<iframe /* title="Map" */ />\n```', 1, 0, ["ACC002"]),
        ("<iframe {...(frameProps ?? {})} />", 1, 0, []),
        ("<iframe data-template={name}></iframe>", 1, 0, ["ACC002"]),
        ('<iframe data-note="{...(frameProps ?? {})}" />', 1, 0, ["ACC002"]),
        (
            "Use the grave accent (`).\n\n<iframe></iframe>\n\nType another grave accent (`).",
            1,
            0,
            ["ACC002"],
        ),
        ("Example `markup\n<iframe></iframe>`.", 0, 0, []),
        ("```jsx\n<iframe hidden={`${state}`} />\n```", 1, 0, ["ACC002"]),
        (r"```jsx" "\n" r"<iframe hidden={`\${state}`} />" "\n```", 1, 0, []),
        ("```html\n<iframe {}></iframe>\n```", 1, 0, ["ACC002"]),
    ],
)
def test_markdown_and_jsx_boundaries(
    reply: str, controls: int, images: int, rules: list[str]
) -> None:
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=reply).build())
    assert (report.checked_controls, report.checked_images) == (controls, images)
    assert [item.rule_id for item in report.issues] == rules


@pytest.mark.parametrize(
    ("markup", "links", "images", "controls", "rules"),
    [
        ("[<svg](/docs)> <svg></svg>", 1, 1, 0, ["ACC001"]),
        ("[<iframe](/docs)>", 1, 0, 0, []),
        ('<div data-example="[text](">[Map <svg/>](/map)</div>', 1, 1, 0, ["ACC001"]),
        ('<div data-example="text">[Map <svg/>](/map)</div>', 1, 0, 0, []),
        ("<iframe data-prefix={...></iframe><svg></svg>", 0, 1, 1, ["ACC002", "ACC001"]),
        ('<iframe data-prefix= {...></iframe><svg aria-label="Map"/>', 0, 1, 1, ["ACC002"]),
        ("<iframe {...props}/><svg></svg>", 0, 1, 1, ["ACC001"]),
    ],
)
def test_unfenced_markup_keeps_source_boundaries(
    markup: str, links: int, images: int, controls: int, rules: list[str]
) -> None:
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=markup).build())
    assert (report.checked_links, report.checked_images, report.checked_controls) == (
        links,
        images,
        controls,
    )
    assert [item.rule_id for item in report.issues] == rules


@pytest.mark.parametrize(
    ("markup", "images", "controls", "rules"),
    [
        ('[Open <svg width="16"](/docs)> <svg></svg>', 1, 0, ["ACC001"]),
        ('[Open <svg width="16"/>](/docs) <svg></svg>', 1, 0, ["ACC001"]),
        ('[Open <iframe title="Map"](/docs)> <iframe/>', 0, 1, ["ACC002"]),
        ('<iframe src="/map"{...frameProps} />', 0, 1, []),
        ("<iframe src='/map'{...frameProps} />", 0, 1, []),
        ("<iframe src=/map{...frameProps} />", 0, 1, ["ACC002"]),
    ],
)
def test_label_end_and_quoted_attribute_boundaries(
    markup: str, images: int, controls: int, rules: list[str]
) -> None:
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=markup).build())
    assert (report.checked_images, report.checked_controls) == (images, controls)
    assert [item.rule_id for item in report.issues] == rules


@pytest.mark.parametrize(
    ("label", "frames"),
    [
        ('Open <svg aria-label="A > B', 0),
        ("Open <svg aria-label='A > B", 0),
        ('Open <iframe title="A > B', 0),
        ('Open <iframe title="A > B"/>', 1),
        ('Open <svg aria-label="A > B"/>', 0),
    ],
)
def test_markdown_label_with_quoted_greater_than(label: str, frames: int) -> None:
    markup = f'[{label}](/docs "Syntax") <svg></svg>'
    report = audit_accessibility(CassetteBuilder().add_openai_chat("Render", reply=markup).build())
    assert (report.checked_links, report.checked_controls, report.checked_images) == (1, frames, 1)
    assert [item.rule_id for item in report.issues] == ["ACC001"]
