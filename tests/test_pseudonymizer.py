"""Tests for Wave 15 keyed deterministic format-preserving PII pseudonymizer."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    LLMCallSummary,
    Pseudonymizer,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.pseudonymize import PII_IPV6, PII_UUID_RE
from rhinotape.scrubbing import (
    PII_CREDIT_CARD,
    PII_EMAIL,
    PII_IPV4,
    PII_JWT,
    PII_PHONE,
    PII_SSN,
    decode_body_with_encoding,
    encode_body_with_encoding,
    fingerprint_request,
)


def _luhn_valid(number_str: str) -> bool:
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13:
        return False
    checksum = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = d * 2
            checksum += doubled - 9 if doubled > 9 else doubled
        else:
            checksum += d
    return checksum % 10 == 0


def test_pseudonymizer_determinism_format_preservation_and_luhn() -> None:
    sample_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWxpY2UifQ.secretSignature99"
    sample_uuid = "123e4567-e89b-12d3-a456-426614174000"
    raw = (
        f"Email Alice@example.com or alice@example.com, "
        f"phone +1-415-555-9876, ssn 123-45-6789, "
        f"card 4532-0151-1283-0366, ip 10.24.88.7, "
        f"jwt {sample_jwt}, uuid {sample_uuid}."
    )

    p1 = Pseudonymizer("salt-alpha")
    p2 = Pseudonymizer("salt-alpha")
    p_diff = Pseudonymizer("salt-beta")

    out1, count1 = p1.pseudonymize_text(raw)
    out2, count2 = p2.pseudonymize_text(raw)
    out_diff, _ = p_diff.pseudonymize_text(raw)

    assert count1 == 8 and count2 == 8
    assert out1 == out2
    assert out1 != out_diff

    # Case-insensitive email mapping ensures referential consistency
    emails = PII_EMAIL.findall(out1)
    assert len(emails) == 2 and emails[0] == emails[1] and emails[0].endswith("@example.invalid")

    assert len(PII_PHONE.findall(out1)) == 1 and "+1-202-555-01" in out1
    assert len(PII_SSN.findall(out1)) == 1 and "900-00-" in out1
    cards = PII_CREDIT_CARD.findall(out1)
    assert len(cards) == 1 and _luhn_valid(cards[0])
    ips = PII_IPV4.findall(out1)
    assert len(ips) == 1 and ips[0].startswith("198.51.100.")
    assert len(PII_JWT.findall(out1)) == 1 and ".pseudo" not in out1
    uuids = PII_UUID_RE.findall(out1)
    assert len(uuids) == 1 and re.match(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", uuids[0]
    )

    # Original PII gone
    for orig in (
        "alice@example.com",
        "415-555-9876",
        "123-45-6789",
        "4532-0151",
        "10.24.88.7",
        sample_jwt,
        sample_uuid,
    ):
        assert orig.lower() not in out1.lower()


def test_pseudonymize_cassette_sse_tools_replay_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "pii_agent.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Look up customer bob@corp.com (UUID 550e8400-e29b-41d4-a716-446655440000)",
        reply="Ticket updated for bob@corp.com at 10.0.1.9.",
        tool_calls=[
            {"name": "lookup", "arguments": {"email": "bob@corp.com", "ip": "10.0.1.9"}},
        ],
    ).add_openai_chat(
        "Stream email for bob@corp.com",
        reply="Sent mail to bob@corp.com",
        stream=True,
    ).save(cas_path)

    cas = Cassette.load(cas_path)
    p = Pseudonymizer("test-salt")
    updated, count = p.pseudonymize_cassette(cas, rehash=True)
    assert count >= 6
    updated.save()

    reloaded = Cassette.load(cas_path)
    assert "bob@corp.com" not in json.dumps(reloaded.interactions[0].request.body)
    assert "bob@corp.com" not in reloaded.interactions[0].llm.text
    pseudo_email = reloaded.interactions[0].llm.tool_calls[0].arguments["email"]
    assert pseudo_email.endswith("@example.invalid")
    # Same pseudonym across calls & turns!
    assert pseudo_email in reloaded.interactions[1].llm.text

    # Rehashed pseudonymized cassette replays cleanly offline with the pseudonymized request!
    req_prompt = reloaded.interactions[0].request.body["messages"][0]["content"]
    with tape(cas_path, mode="replay"):
        with httpx.Client() as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": req_prompt}]},
            )
            assert resp.status_code == 200
            assert pseudo_email in resp.json()["choices"][0]["message"]["content"]

    # CLI test with env salt + --categories + --dry-run + --json
    cli_cas = tmp_path / "cli.tape.json"
    CassetteBuilder(cli_cas).add_openai_chat(
        "Reach carol@example.org on 10.9.8.7",
        reply="Okay carol@example.org",
    ).save(cli_cas)
    monkeypatch.setenv("RHINOTAPE_PSEUDO_SALT", "cli-secret-salt")

    assert (
        cli_main(["pseudonymize", str(cli_cas), "--categories", "email", "--dry-run", "--json"])
        == 0
    )
    dry_res: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert dry_res["total_replacements"] >= 2
    assert "carol@example.org" in cli_cas.read_text(encoding="utf-8")

    assert cli_main(["pseudonymize", str(cli_cas), "--categories", "email"]) == 0
    assert "carol@example.org" not in cli_cas.read_text(encoding="utf-8")
    assert "10.9.8.7" in cli_cas.read_text(encoding="utf-8")

    # Errors: missing/empty salt, invalid category
    monkeypatch.delenv("RHINOTAPE_PSEUDO_SALT", raising=False)
    with pytest.raises(TapeError):
        Pseudonymizer()
    with pytest.raises(ValueError):
        Pseudonymizer("k", categories=("bogus",))


def test_pseudonymize_uuid_single_pass_and_sweep_zero_pii_leaks(tmp_path: Path) -> None:
    v5_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
    p = Pseudonymizer("salt-alpha")

    target_uuid = "00000000-0000-0000-0000-000000000725"
    out, count = p.pseudonymize_text(target_uuid)
    assert count == 1
    assert len(out) == 36
    assert v5_re.fullmatch(out) is not None
    assert PII_CREDIT_CARD.findall(out) == []
    assert PII_PHONE.findall(out) == []
    assert p.pseudonymize_text(target_uuid.upper()) == (out, 1)

    # Sweep across 1,800 deterministic UUIDs (covers multiple raw 16-digit hex collisions)
    for idx in range(1800):
        u_in = f"00000000-0000-0000-0000-{idx:012d}"
        u_out, u_cnt = p.pseudonymize_text(u_in)
        assert u_cnt == 1
        assert len(u_out) == 36
        assert v5_re.fullmatch(u_out) is not None
        assert PII_CREDIT_CARD.findall(u_out) == []
        assert PII_PHONE.findall(u_out) == []

    # Overlapping token priority: email starting with 16 digits is pseudonymized once as email
    sixteen_digits = "".join(["4532", "0151", "1283", "0366"])
    overlap_email = f"{sixteen_digits}@corp.example"
    em_out, em_cnt = p.pseudonymize_text(overlap_email)
    assert em_cnt == 1
    assert em_out.endswith("@example.invalid")
    assert PII_CREDIT_CARD.findall(em_out) == []

    # Saved UUID-pseudonymized cassette passes `rhinotape verify --check-secrets --check-pii`
    uuid_cas = tmp_path / "uuid_only.tape.json"
    CassetteBuilder(uuid_cas).add_openai_chat(
        f"Fetch trace {target_uuid}",
        reply=f"Trace {target_uuid} ok",
    ).save(uuid_cas)
    updated_cas, cas_cnt = p.pseudonymize_cassette(Cassette.load(uuid_cas))
    assert cas_cnt == 2
    updated_cas.save()
    assert cli_main(["verify", str(uuid_cas), "--check-secrets", "--check-pii"]) == 0


def test_pseudonymize_mixed_categories_referential_integrity_and_metadata(
    tmp_path: Path,
) -> None:
    p = Pseudonymizer("salt-alpha")
    raw_email = "@".join(["dana.ops", "acme.example"])
    raw_uuid = "00000000-0000-0000-0000-000000000725"
    raw_ip = ".".join(["172", "16", "42", "9"])
    raw_ssn = "-".join(["123", "45", "6789"])

    line = f"user={raw_email} id={raw_uuid} ip={raw_ip} ssn={raw_ssn}"
    out_line, line_cnt = p.pseudonymize_text(line)
    assert line_cnt == 4
    assert len(PII_EMAIL.findall(out_line)) == 1
    assert len(PII_UUID_RE.findall(out_line)) == 1
    assert len(PII_IPV4.findall(out_line)) == 1
    assert len(PII_SSN.findall(out_line)) == 1
    assert PII_CREDIT_CARD.findall(out_line) == []

    cas_path = tmp_path / "mixed_turns.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        line,
        reply=f"Confirmed {raw_email.upper()} ({raw_uuid.upper()}) from {raw_ip}",
    ).add_openai_chat(
        "Follow-up with no PII in request",
        reply=f"SSN on file {raw_ssn} for {raw_email} ({raw_uuid})",
    ).save(cas_path)

    cas = Cassette.load(cas_path)
    cas.metadata["owner"] = raw_email
    # Signature whose hex contains 16 decimal digits must be stripped, never scanned/corrupted
    cas.metadata["signature"] = "hmac-sha256:" + ("1234567890123456" + "ab" * 24)
    untouched_turn1_fp = cas.interactions[1].request.fingerprint

    updated, total = p.pseudonymize_cassette(cas, rehash=True)
    # 1 metadata + (4 req + 3 resp in turn 0) + (0 req + 3 resp in turn 1) == 11
    assert total == 11
    assert "signature" not in updated.metadata

    p_email, _ = p.pseudonymize_text(raw_email)
    p_uuid, _ = p.pseudonymize_text(raw_uuid)
    p_ip, _ = p.pseudonymize_text(raw_ip)
    p_ssn, _ = p.pseudonymize_text(raw_ssn)

    assert updated.metadata["owner"] == p_email
    assert p_email in updated.interactions[0].llm.text
    assert p_uuid in updated.interactions[0].llm.text
    assert p_ip in updated.interactions[0].llm.text
    assert p_ssn in updated.interactions[1].llm.text
    assert p_email in updated.interactions[1].llm.text
    assert p_uuid in updated.interactions[1].llm.text

    # Turn 0 request changed -> fingerprint recomputed; Turn 1 request unchanged -> preserved
    assert updated.interactions[0].request.fingerprint != cas.interactions[0].request.fingerprint
    assert updated.interactions[0].request.fingerprint == fingerprint_request(
        updated.interactions[0].request.method,
        updated.interactions[0].request.url,
        updated.interactions[0].request.body,
        headers=updated.interactions[0].request.headers,
    )
    assert updated.interactions[1].request.fingerprint == untouched_turn1_fp

    no_rehash_cas, _ = p.pseudonymize_cassette(cas, rehash=False)
    assert (
        no_rehash_cas.interactions[0].request.fingerprint == cas.interactions[0].request.fingerprint
    )


def test_pseudonymize_cassette_preserves_base64_and_empty_bodies(tmp_path: Path) -> None:
    sixteen_b64 = "".join(["4532", "0151", "1283", "0366"])
    raw_binary = b"\xff\xd8\xff" + base64.b64decode(sixteen_b64) + b"\xfe\xed\xfa"
    b64_body, enc = decode_body_with_encoding(raw_binary)
    assert enc == "base64"
    assert PII_CREDIT_CARD.findall(b64_body) == [sixteen_b64]

    raw_email = "@".join(["audio.user", "corp.example"])
    url = f"https://api.openai.com/v1/audio/speech?user={raw_email}"
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/octet-stream"},
        body=b64_body,
        fingerprint=fingerprint_request("POST", url, b64_body),
        body_encoding="base64",
    )
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "audio/mpeg", "x-owner": raw_email},
        body=b64_body,
        body_encoding="base64",
    )
    empty_req = RecordedRequest(
        method="GET",
        url="https://api.openai.com/v1/models",
        headers={},
        body=None,
        fingerprint=fingerprint_request("GET", "https://api.openai.com/v1/models", None),
        body_encoding="empty",
    )
    empty_resp = RecordedResponse(
        status_code=204,
        headers={},
        body=None,
        body_encoding="empty",
    )
    cas = Cassette(
        path=tmp_path / "binary_audio.tape.json",
        interactions=[
            Interaction(request=req, response=resp, latency_ms=12.0, llm=LLMCallSummary()),
            Interaction(
                request=empty_req, response=empty_resp, latency_ms=3.0, llm=LLMCallSummary()
            ),
        ],
    )

    p = Pseudonymizer("salt-alpha")
    updated, count = p.pseudonymize_cassette(cas, rehash=True)
    # Only the 2 emails (query param + response header) are replaced; base64 bodies stay untouched
    assert count == 2
    assert updated.interactions[0].request.body == b64_body
    assert updated.interactions[0].response.body == b64_body
    assert (
        encode_body_with_encoding(
            updated.interactions[0].request.body,
            updated.interactions[0].request.body_encoding,
        )
        == raw_binary
    )
    assert (
        encode_body_with_encoding(
            updated.interactions[0].response.body,
            updated.interactions[0].response.body_encoding,
        )
        == raw_binary
    )
    assert updated.interactions[1] is cas.interactions[1]


def test_pseudonymize_ipv6_rfc3849_documentation_space() -> None:
    """IPv6 addresses are mapped to RFC 3849 documentation prefix 2001:db8::/32."""
    p = Pseudonymizer("salt-ipv6-test")

    # Test various IPv6 formats (excluding ::1 which is too short for the regex)
    test_cases = [
        "2607:f8b0:4004:800::200e",  # Google DNS
        "2001:4860:4860::8888",  # Google DNS
        "fe80::1",  # Link-local
        "2001:db8::1",  # Documentation address
        "2607:f8b0:4004:800:0:0:0:200e",  # Expanded form
        "2607:f8b0:4004:800::200e",  # Compressed form
    ]

    for ipv6 in test_cases:
        out, count = p.pseudonymize_text(ipv6)
        assert count == 1, f"Expected 1 replacement for {ipv6}"
        # Check that output is in RFC 3849 documentation space
        assert out.startswith("2001:db8:"), f"IPv6 {ipv6} -> {out} not in RFC 3849 space"
        # Verify it's a valid IPv6 format
        assert PII_IPV6.match(out), f"Output {out} is not a valid IPv6"
        # Original should be gone
        assert ipv6.lower() not in out.lower()


def test_pseudonymize_ipv4_rfc5737_all_three_blocks() -> None:
    """IPv4 addresses are mapped across all three RFC 5737 TEST-NET ranges."""
    p = Pseudonymizer("salt-ipv4-test")

    # Generate many distinct IPs to verify they span all three blocks
    test_ips = [f"10.{i}.{j}.{k}" for i in range(1, 4) for j in range(1, 10) for k in range(1, 10)]

    blocks_found = set()
    for ip in test_ips:
        out, count = p.pseudonymize_text(ip)
        assert count == 1, f"Expected 1 replacement for {ip}"
        # Check which RFC 5737 block
        if out.startswith("192.0.2."):
            blocks_found.add("192.0.2.0/24")
        elif out.startswith("198.51.100."):
            blocks_found.add("198.51.100.0/24")
        elif out.startswith("203.0.113."):
            blocks_found.add("203.0.113.0/24")
        else:
            pytest.fail(f"IPv4 {ip} -> {out} not in RFC 5737 space")

    # With enough distinct IPs, we should see all three blocks
    assert "192.0.2.0/24" in blocks_found, "Missing TEST-NET-1 (192.0.2.0/24)"
    assert "198.51.100.0/24" in blocks_found, "Missing TEST-NET-2 (198.51.100.0/24)"
    assert "203.0.113.0/24" in blocks_found, "Missing TEST-NET-3 (203.0.113.0/24)"


def test_pseudonymize_ipv4_determinism_and_pool_size() -> None:
    """IPv4 pseudonymization is deterministic and uses 762-address pool."""
    p1 = Pseudonymizer("salt-deterministic")
    p2 = Pseudonymizer("salt-deterministic")

    # Same salt produces same output
    for ip in ["10.0.0.1", "172.16.0.1", "192.168.1.1", "8.8.8.8"]:
        out1, _ = p1.pseudonymize_text(ip)
        out2, _ = p2.pseudonymize_text(ip)
        assert out1 == out2, f"Non-deterministic for {ip}: {out1} != {out2}"

    # Different salts produce different outputs
    p_diff = Pseudonymizer("salt-different")
    out1, _ = p1.pseudonymize_text("10.0.0.1")
    out2, _ = p_diff.pseudonymize_text("10.0.0.1")
    assert out1 != out2, "Different salts should produce different outputs"

    # Verify pool size: 762 addresses (254 per block * 3 blocks)
    # Generate enough IPs to cover the pool multiple times
    seen_ips = set()
    for i in range(1000):
        ip = f"10.0.{i // 256}.{i % 256 + 1}"
        out, _ = p1.pseudonymize_text(ip)
        seen_ips.add(out)

    # Should have at most 762 unique pseudonyms (pool size)
    assert len(seen_ips) <= 762, f"Pool size exceeded: {len(seen_ips)} unique IPs"


def test_pseudonymize_ipv6_determinism() -> None:
    """IPv6 pseudonymization is deterministic."""
    p1 = Pseudonymizer("salt-ipv6-det")
    p2 = Pseudonymizer("salt-ipv6-det")

    test_ipv6s = [
        "2607:f8b0:4004:800::200e",
        "2001:4860:4860::8888",
        "fe80::1",
        "::1",
    ]

    for ipv6 in test_ipv6s:
        out1, _ = p1.pseudonymize_text(ipv6)
        out2, _ = p2.pseudonymize_text(ipv6)
        assert out1 == out2, f"Non-deterministic for {ipv6}: {out1} != {out2}"

    # Different salts produce different outputs
    p_diff = Pseudonymizer("salt-ipv6-diff")
    out1, _ = p1.pseudonymize_text("2607:f8b0:4004:800::200e")
    out2, _ = p_diff.pseudonymize_text("2607:f8b0:4004:800::200e")
    assert out1 != out2, "Different salts should produce different IPv6 outputs"


def test_pseudonymize_cache_multi_turn_parity(tmp_path: Path) -> None:
    """Repeated PII tokens across multi-turn messages use cached replacements."""
    # Build a cassette with repeated PII across multiple turns
    cas_path = tmp_path / "cache_parity.tape.json"

    # Same email appears in multiple turns
    CassetteBuilder(cas_path).add_openai_chat(
        "User alice@example.com asks question 1",
        reply="Answer for alice@example.com",
    ).add_openai_chat(
        "User alice@example.com asks question 2",
        reply="Answer for alice@example.com again",
    ).add_openai_chat(
        "User alice@example.com asks question 3",
        reply="Final answer for alice@example.com",
    ).save(cas_path)

    cas = Cassette.load(cas_path)
    p = Pseudonymizer("salt-cache-test")

    # Pseudonymize and persist the updated cassette before reloading
    updated, count = p.pseudonymize_cassette(cas)
    assert count >= 6  # At least 2 emails per turn (request + reply)
    updated.save()

    # Verify the same pseudonym appears consistently across all persisted turns
    reloaded = Cassette.load(cas_path)
    assert "alice@example.com" not in reloaded.to_json()

    first_email = None
    for inter in reloaded.interactions:
        for field in [inter.request.url, inter.request.body, inter.response.body, inter.llm.text]:
            if isinstance(field, str):
                matches = PII_EMAIL.findall(field)
                for m in matches:
                    if first_email is None:
                        first_email = m
                    else:
                        assert m == first_email, (
                            f"Inconsistent email pseudonym: {m} != {first_email}"
                        )
    assert first_email is not None
    assert first_email.endswith("@example.invalid")

    # Verify cache is being used by checking cache size after pseudonymization
    # The cache should have entries for the repeated PII
    assert len(p._replacement_cache) > 0, "Cache should have entries after pseudonymization"


def test_pseudonymize_ipv4_ipv6_in_cassette(tmp_path: Path) -> None:
    """IPv4 and IPv6 addresses in cassettes are pseudonymized correctly."""
    cas_path = tmp_path / "ip_cassette.tape.json"

    CassetteBuilder(cas_path).add_openai_chat(
        "Connect to 192.168.1.100 or 2607:f8b0:4004:800::200e",
        reply="Server at 10.0.0.1 reachable at 2001:4860:4860::8888",
    ).save(cas_path)

    cas = Cassette.load(cas_path)
    p = Pseudonymizer("salt-ip-cassette")

    updated, count = p.pseudonymize_cassette(cas)
    assert count >= 4  # 2 IPv4 + 2 IPv6

    updated.save()
    reloaded = Cassette.load(cas_path)

    # Verify no original IPs remain
    raw_content = reloaded.to_json()
    assert "192.168.1.100" not in raw_content
    assert "2607:f8b0:4004:800::200e" not in raw_content
    assert "10.0.0.1" not in raw_content
    assert "2001:4860:4860::8888" not in raw_content

    # Verify pseudonyms are in correct ranges
    ipv4s = PII_IPV4.findall(raw_content)
    ipv6s = PII_IPV6.findall(raw_content)

    for ip in ipv4s:
        assert ip.startswith(("192.0.2.", "198.51.100.", "203.0.113.")), (
            f"IPv4 {ip} not in RFC 5737 space"
        )

    for ip in ipv6s:
        assert ip.startswith("2001:db8:"), f"IPv6 {ip} not in RFC 3849 space"


def test_ipv6_hex_aware_boundaries_and_48bit_format() -> None:
    """Match ::1 cleanly, skip invalid 9-hextet strings, and preserve all 48 digest bits."""
    p = Pseudonymizer("salt-ipv6-bounds")

    out_loopback, count_loopback = p.pseudonymize_text("Client connected from ::1 via proxy")
    assert count_loopback == 1
    assert "::1" not in out_loopback
    assert "2001:db8:" in out_loopback

    # Verify 48-bit format 2001:db8:xxxx:xxxx::xxxx
    m = PII_IPV6.search(out_loopback)
    assert m is not None
    parts = m.group(0).split("::")
    assert len(parts) == 2
    left_groups = parts[0].split(":")
    assert left_groups[:2] == ["2001", "db8"]
    assert len(left_groups) == 4  # 2001, db8, subnet_hi, subnet_lo

    # Malformed IPv6 literals must not be partially matched
    for malformed in ("1:2:3:4:5:6:7:8:9", "1::2::3", "2001:db8:::1", "gggg::1"):
        out_invalid, count_invalid = p.pseudonymize_text(malformed)
        assert count_invalid == 0, f"False positive on {malformed!r}: {out_invalid!r}"
        assert out_invalid == malformed


def test_credit_card_without_hyphens_not_skipped_by_prefilter() -> None:
    """16-digit credit card numbers without hyphens must still be pseudonymized."""
    p = Pseudonymizer("salt-cc-no-hyphen")
    raw_pan = "4532015112830366"
    out, count = p.pseudonymize_text(f"Card number: {raw_pan}")
    assert count == 1
    assert raw_pan not in out


def test_replacement_cache_refreshes_lru_order_on_hit() -> None:
    """Accessing a cached key promotes it so least-recently-used keys are evicted first."""
    p = Pseudonymizer("salt-lru-order")
    p._MAX_CACHE_SIZE = 2

    p._replacement("email", "a@example.com")
    p._replacement("email", "b@example.com")
    # Touch 'a' so 'b' becomes least-recently-used
    p._replacement("email", "a@example.com")
    # Inserting 'c' should evict 'b', keeping 'a' and 'c'
    p._replacement("email", "c@example.com")

    assert ("email", "a@example.com") in p._replacement_cache
    assert ("email", "c@example.com") in p._replacement_cache
    assert ("email", "b@example.com") not in p._replacement_cache


def test_cli_pseudonymize_defaults_include_ipv6(tmp_path: Path, monkeypatch) -> None:
    """CLI pseudonymize command includes ipv6 when --categories is omitted."""
    from rhinotape.cli import _cmd_pseudonymize

    monkeypatch.setenv("RHINOTAPE_PSEUDO_SALT", "salt-cli-ipv6")
    cas_path = tmp_path / "cli_ipv6.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Origin 2607:f8b0:4004:800::200e",
        reply="Ack ::1",
    ).save(cas_path)

    rc = _cmd_pseudonymize(cas_path, as_json=True)
    assert rc == 0
    reloaded = Cassette.load(cas_path)
    raw = reloaded.to_json()
    assert "2607:f8b0:4004:800::200e" not in raw
    assert "::1" not in raw
    assert "2001:db8:" in raw


def test_ipv6_unspecified_address_and_cidr() -> None:
    """Unspecified IPv6 address :: and ::/0 are matched and pseudonymized."""
    p = Pseudonymizer("salt-ipv6-unspec")

    out_unspec, count_unspec = p.pseudonymize_text("Bind address ::")
    assert count_unspec == 1
    assert out_unspec.startswith("Bind address 2001:db8:")

    out_cidr, count_cidr = p.pseudonymize_text("Default route ::/0")
    assert count_cidr == 1
    assert out_cidr.startswith("Default route 2001:db8:")
    assert out_cidr.endswith("/0")


def test_phone_numbers_with_spaces_and_dots_not_skipped() -> None:
    """Phone numbers separated by spaces or dots are not skipped by prefilters."""
    p = Pseudonymizer("salt-phone-seps")
    samples = [
        "Call 415 555 9876 today",
        "Call 415.555.9876 today",
        "Call (415) 555 9876 today",
    ]
    for sample in samples:
        out, count = p.pseudonymize_text(sample)
        assert count == 1, f"Expected match for {sample!r}, got {out!r}"
        assert "+1-202-555-01" in out


def test_ipv6_uncompressed_ipv4_embedded_literals() -> None:
    """Uncompressed IPv4-embedded IPv6 literals (6 hextets + IPv4) are pseudonymized."""
    p = Pseudonymizer("salt-ipv6-v4-embedded")
    samples = [
        "0:0:0:0:0:ffff:192.0.2.128",
        "0:0:0:0:0:0:192.0.2.1",
        "2001:db8:0:0:0:ffff:198.51.100.42",
        "2001:db8:1:2:3::192.0.2.99",
    ]
    for literal in samples:
        out, count = p.pseudonymize_text(f"Peer {literal} connected")
        assert count == 1, f"Failed to match {literal!r}: {out!r}"
        assert literal not in out
        assert "2001:db8:" in out
