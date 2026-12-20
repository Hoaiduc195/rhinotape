"""Rhinotape CLI storage."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import (
    _add_cassette_key,
    _cassette_stem,
    _parse_csv_flags,
    _pii_presets_invalid,
    _rewrite_encryption_key,
)
from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)
from rhinotape.crypto import (
    SUPPORTED_ENCRYPTION_ALGS,
    is_encrypted_cassette_path,
    is_encrypted_envelope,
    resolve_signing_key,
)
from rhinotape.models import TapeError
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    validate_match_on,
)


def _collect_safe_cassettes(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    resolved_root = target.resolve()
    return [
        p
        for p in iter_cassette_files(target)
        if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
    ]


def _cmd_encrypt(
    target: Path,
    *,
    key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    alg: str = "auto",
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Encrypt plain .tape.json(.gz) cassettes into .tape.json(.gz).enc files."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    key_val = os.environ.get(key_env, "")
    if not key_val:
        print(
            f"Error: encryption key env var {key_env} is not set or empty.",
            file=sys.stderr,
        )
        return 1

    files = _collect_safe_cassettes(target)
    encrypted = 0
    conflicts = 0
    for file_path in files:
        if is_encrypted_cassette_path(file_path.name):
            continue
        stem = _cassette_stem(file_path)
        is_gz = file_path.name.lower().endswith(".tape.json.gz")
        new_ext = ".tape.json.gz.enc" if is_gz else ".tape.json.enc"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        encrypted += 1
        if dry_run:
            print(f"WOULD ENCRYPT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path)
        cassette.path = dest_path
        cassette.save(encryption_key=key_val, encryption_alg=alg)
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"ENCRYPTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {encrypted}/{len(files)} cassette(s) encrypted{suffix}.")
    return 1 if conflicts else 0


def _cmd_decrypt(
    target: Path,
    *,
    key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    compress: bool = False,
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Decrypt .tape.json(.gz).enc cassettes back into plain .tape.json(.gz) files."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    key_val = os.environ.get(key_env, "")
    if not key_val:
        print(
            f"Error: encryption key env var {key_env} is not set or empty.",
            file=sys.stderr,
        )
        return 1

    files = _collect_safe_cassettes(target)
    decrypted = 0
    conflicts = 0
    for file_path in files:
        if not is_encrypted_cassette_path(file_path.name):
            continue
        stem = _cassette_stem(file_path)
        want_gz = compress or file_path.name.lower().endswith(".tape.json.gz.enc")
        new_ext = ".tape.json.gz" if want_gz else ".tape.json"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        decrypted += 1
        if dry_run:
            print(f"WOULD DECRYPT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path, encryption_key=key_val)
        cassette.path = dest_path
        cassette.save(compress=want_gz)
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"DECRYPTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {decrypted}/{len(files)} cassette(s) decrypted{suffix}.")
    return 1 if conflicts else 0


def _cmd_rekey(
    target: Path,
    *,
    old_key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    new_key_env: str = "RHINOTAPE_NEW_ENCRYPTION_KEY",
    alg: str = "auto",
    dry_run: bool = False,
) -> int:
    """Re-encrypt encrypted cassettes in place with a rotated encryption key."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    old_key = os.environ.get(old_key_env, "")
    new_key = os.environ.get(new_key_env, "")
    if not old_key:
        print(f"Error: old encryption key env var {old_key_env} is not set.", file=sys.stderr)
        return 1
    if not new_key:
        print(f"Error: new encryption key env var {new_key_env} is not set.", file=sys.stderr)
        return 1

    files = _collect_safe_cassettes(target)
    rekeyed = 0
    for file_path in files:
        if not is_encrypted_cassette_path(file_path.name):
            continue
        rekeyed += 1
        if dry_run:
            print(f"WOULD REKEY: {file_path}")
            continue
        cassette = Cassette.load(file_path, encryption_key=old_key)
        cassette.save(encryption_key=new_key, encryption_alg=alg)
        print(f"REKEYED: {file_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {rekeyed}/{len(files)} cassette(s) rekeyed{suffix}.")
    return 0


def _cmd_sign(
    target: Path,
    *,
    signing_key: str | None = None,
    encryption_key: str | None = None,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Sign .tape.json(.gz/.jsonl/.enc) cassette(s) in place with HMAC-SHA256."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    try:
        resolved_sig_key = resolve_signing_key(signing_key)
    except TapeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    files = _collect_safe_cassettes(target)
    signed_files: list[dict[str, str]] = []
    for file_path in files:
        raw_head = file_path.read_bytes()
        is_enc = is_encrypted_cassette_path(file_path.name) or is_encrypted_envelope(raw_head)
        cassette = Cassette.load(
            file_path,
            encryption_key=encryption_key if is_enc else None,
        )
        cassette.sign(resolved_sig_key)
        sig_str = str(cassette.metadata.get("signature", ""))
        signed_files.append({"path": str(file_path), "signature": sig_str})
        if dry_run:
            if not as_json:
                print(f"WOULD SIGN: {file_path}")
            continue
        if is_enc:
            cassette.save(encryption_key=encryption_key)
        else:
            cassette.save()
        if not as_json:
            print(f"SIGNED: {file_path}")

    if as_json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "signed_files": len(signed_files),
                    "dry_run": dry_run,
                    "files": signed_files,
                },
                indent=2,
            )
        )
    else:
        suffix = " (dry-run)" if dry_run else ""
        print(f"Done: {len(signed_files)}/{len(files)} cassette(s) signed{suffix}.")
    return 0


def _cmd_heal(
    target: Path,
    *,
    ignore_fields: list[str] | None = None,
    ignore_query_params: list[str] | None = None,
    match_on: list[str] | None = None,
    match_headers: list[str] | None = None,
    dry_run: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Recompute deterministic request fingerprints across cassette(s) offline."""
    from rhinotape.heal import rehash_cassette

    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    try:
        eff_match_on = (
            validate_match_on(_parse_csv_flags(match_on or [])) if match_on else DEFAULT_MATCH_ON
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    eff_fields = _parse_csv_flags(ignore_fields or [])
    eff_qparams = _parse_csv_flags(ignore_query_params or [])
    eff_headers = _parse_csv_flags(match_headers or [])

    files = _collect_safe_cassettes(target)
    updated_files: list[dict[str, Any]] = []
    total_rehashed = 0
    for file_path in files:
        cassette = Cassette.load(file_path, encryption_key=encryption_key)
        healed_cass, changed = rehash_cassette(
            cassette,
            ignore_fields=eff_fields,
            ignore_query_params=eff_qparams,
            match_on=eff_match_on,
            match_headers=eff_headers,
        )
        if changed > 0:
            total_rehashed += changed
            updated_files.append({"path": str(file_path), "updated_interactions": changed})
            if not dry_run:
                healed_cass.save(encryption_key=_rewrite_encryption_key(file_path, encryption_key))
                if not as_json:
                    print(f"HEALED {file_path} ({changed} interaction(s))")
            elif not as_json:
                print(f"WOULD HEAL {file_path} ({changed} interaction(s))")

    if as_json:
        print(
            json.dumps(
                {
                    "checked_files": len(files),
                    "updated_files": len(updated_files),
                    "updated_interactions": total_rehashed,
                    "dry_run": dry_run,
                    "files": updated_files,
                },
                indent=2,
            )
        )
    else:
        suffix = " (dry-run)" if dry_run else ""
        print(
            f"Done: updated {total_rehashed} interaction(s) across "
            f"{len(updated_files)}/{len(files)} cassette(s){suffix}."
        )
    return 0


def _cmd_mcp_proxy(
    tape_path: Path,
    command: list[str],
    *,
    mode: str = "once",
    redact_pii: str | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run an MCP stdio proxy recording or replaying JSON-RPC 2.0 traffic."""
    from rhinotape.mcp import MCPStdioProxy

    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True
    if _pii_presets_invalid(effective_pii):
        return 1

    with MCPStdioProxy(
        tape_path,
        command=cmd or None,
        mode=mode,
        redact_pii=effective_pii,
        encryption_key=encryption_key,
    ) as proxy:
        return proxy.run_stdio()


def _cmd_lock(
    directory: Path,
    *,
    output: Path | None = None,
    check: bool = False,
    as_json: bool = False,
) -> int:
    """Generate or verify `tapes.lock.json` CAS manifest for a cassette directory."""
    from rhinotape.cas_store import LOCKFILE_NAME, build_lockfile, load_lockfile, write_lockfile

    if not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    lock_target = directory / LOCKFILE_NAME if output is None else output
    if check:
        recorded = load_lockfile(lock_target)
        current = build_lockfile(directory)
        rec_entries: dict[str, Any] = recorded["entries"]
        cur_entries: dict[str, Any] = current["entries"]
        missing_on_disk = sorted(k for k in rec_entries if k not in cur_entries)
        untracked_on_disk = sorted(k for k in cur_entries if k not in rec_entries)
        modified = sorted(
            k for k in rec_entries if k in cur_entries and rec_entries[k] != cur_entries[k]
        )
        ok = not (missing_on_disk or untracked_on_disk or modified)
        if as_json:
            print(
                json.dumps(
                    {
                        "ok": ok,
                        "lockfile": str(lock_target),
                        "missing": missing_on_disk,
                        "untracked": untracked_on_disk,
                        "modified": modified,
                    },
                    indent=2,
                )
            )
        elif ok:
            print(f"OK: {lock_target} matches {len(cur_entries)} cassette(s).")
        else:
            if missing_on_disk:
                print(f"MISSING: {', '.join(missing_on_disk)}", file=sys.stderr)
            if untracked_on_disk:
                print(f"UNTRACKED: {', '.join(untracked_on_disk)}", file=sys.stderr)
            if modified:
                print(f"MODIFIED: {', '.join(modified)}", file=sys.stderr)
        return 0 if ok else 1

    written = write_lockfile(directory, lock_target)
    lock_data = load_lockfile(written)
    if as_json:
        print(json.dumps({"lockfile": str(written), **lock_data}, indent=2))
    else:
        print(f"Wrote {written} ({len(lock_data['entries'])} cassette(s)).")
    return 0


def _cmd_lock_diff(old: Path, new: Path, *, as_json: bool = False) -> int:
    """Compare archived manifests without opening cassettes or a blob store."""
    from rhinotape.cas_store import load_lockfile

    try:
        before = load_lockfile(old)["entries"]
        after = load_lockfile(new)["entries"]
    except (TapeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    changes = []
    for path in sorted(before.keys() | after.keys()):
        left, right = before.get(path), after.get(path)
        if left == right:
            continue
        if left is None:
            status = "added"
        elif right is None:
            status = "removed"
        else:
            status = "modified"
        changes.append({"path": path, "status": status, "old": left, "new": right})

    if as_json:
        print(json.dumps({"changes": changes}, indent=2))
    elif not changes:
        print("No changes.")
    else:
        for change in changes:
            print(f"{change['status'].upper()}: {change['path']!r}")
            for side in ("old", "new"):
                entry = change[side]
                if entry is not None:
                    print(f"  {side}: size={entry['size']} sha256={entry['sha256']}")
    return 1 if changes else 0


def _cmd_push(
    directory: Path,
    *,
    remote: str,
    lock_path: Path | None = None,
    as_json: bool = False,
) -> int:
    """Push CAS cassette blobs to remote store and update `tapes.lock.json`."""
    from rhinotape.cas_store import push_cassettes

    if not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    result = push_cassettes(directory, remote, lock_path=lock_path)
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Pushed {result['uploaded']} unique blob(s) ({result['bytes']} bytes, "
            f"{result['skipped']} deduplicated) -> {remote}"
        )
    return 0


def _cmd_pull(
    directory: Path,
    *,
    remote: str,
    lock_path: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Pull cassettes from remote CAS store with SHA-256 verification."""
    from rhinotape.cas_store import pull_cassettes

    result = pull_cassettes(directory, remote, lock_path=lock_path, force=force, dry_run=dry_run)
    if as_json:
        print(json.dumps(result, indent=2))
    elif dry_run:
        print(
            f"Dry run: {result['files']} file(s): {result['up_to_date']} up-to-date, "
            f"{result['missing']} missing, {result['different']} different; "
            f"{result['would_download']} would be downloaded <- {remote}"
        )
    else:
        print(
            f"Pulled {result['downloaded']} cassette(s) ({result['bytes']} bytes, "
            f"{result['up_to_date']} already up-to-date) <- {remote}"
        )
    return 0


def register(sub: Any) -> None:
    p_encrypt = sub.add_parser(
        "encrypt",
        help="Encrypt plain .tape.json(.gz) cassettes into authenticated .enc envelopes.",
    )
    p_encrypt.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_encrypt.add_argument(
        "--key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Environment variable holding the encryption key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_encrypt.add_argument(
        "--alg",
        choices=["auto", *SUPPORTED_ENCRYPTION_ALGS],
        default="auto",
        help="Encryption algorithm (default: auto).",
    )
    p_encrypt.add_argument("--delete-source", action="store_true")
    p_encrypt.add_argument("--dry-run", action="store_true")
    p_encrypt.add_argument("--force", action="store_true")

    p_decrypt = sub.add_parser(
        "decrypt",
        help="Decrypt .tape.json(.gz).enc cassettes back to plain JSON/gzip.",
    )
    p_decrypt.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_decrypt.add_argument(
        "--key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Environment variable holding the decryption key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_decrypt.add_argument("--compress", action="store_true")
    p_decrypt.add_argument("--delete-source", action="store_true")
    p_decrypt.add_argument("--dry-run", action="store_true")
    p_decrypt.add_argument("--force", action="store_true")

    p_rekey = sub.add_parser(
        "rekey",
        help="Rotate encryption keys across .tape.json(.gz).enc cassettes in place.",
    )
    p_rekey.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_rekey.add_argument(
        "--old-key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Env var for current key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_rekey.add_argument(
        "--new-key-env",
        default="RHINOTAPE_NEW_ENCRYPTION_KEY",
        help="Env var for rotated key (default: RHINOTAPE_NEW_ENCRYPTION_KEY).",
    )
    p_rekey.add_argument(
        "--alg",
        choices=["auto", *SUPPORTED_ENCRYPTION_ALGS],
        default="auto",
        help="Target encryption algorithm (default: auto).",
    )
    p_rekey.add_argument("--dry-run", action="store_true")

    p_sign = sub.add_parser(
        "sign",
        help="Sign .tape.json(.gz/.jsonl/.enc) cassette(s) in place with HMAC-SHA256.",
    )
    p_sign.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_sign.add_argument(
        "--signing-key",
        default=None,
        help="HMAC-SHA256 signing key (or use RHINOTAPE_SIGNING_KEY).",
    )
    p_sign.add_argument(
        "--encryption-key",
        default=None,
        help="Passphrase for encrypted .enc cassettes (or use RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_sign.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview cassettes that would be signed without modifying files.",
    )
    p_sign.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_heal = sub.add_parser(
        "heal",
        help="Offline re-fingerprint cassette(s) for updated matching rules.",
    )
    _add_cassette_key(p_heal)
    p_heal.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_heal.add_argument("--ignore-fields", action="append", default=[], dest="ignore_fields")
    p_heal.add_argument(
        "--ignore-query-params", action="append", default=[], dest="ignore_query_params"
    )
    p_heal.add_argument("--match-on", action="append", default=[], dest="match_on")
    p_heal.add_argument("--match-headers", action="append", default=[], dest="match_headers")
    p_heal.add_argument("--dry-run", action="store_true")
    p_heal.add_argument("--json", action="store_true", dest="as_json")

    p_mcp = sub.add_parser(
        "mcp-proxy",
        help="Record or replay MCP stdio JSON-RPC 2.0 server traffic.",
    )
    _add_cassette_key(p_mcp)
    p_mcp.add_argument(
        "-t",
        "--tape",
        type=Path,
        required=True,
        help="Destination or replay cassette path (.tape.json/.gz/.enc).",
    )
    p_mcp.add_argument(
        "--mode",
        choices=["once", "replay", "record", "new_episodes", "none"],
        default="once",
        help="Tape mode (default: once).",
    )
    p_mcp.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets when recording.",
    )
    p_mcp.add_argument("cmd", nargs="*", help="MCP server command to spawn after `--`.")

    p_lock = sub.add_parser(
        "lock",
        help="Generate or verify `tapes.lock.json` content-addressed cassette manifest.",
    )
    p_lock.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_lock.add_argument("-o", "--output", type=Path, default=None, help="Output lockfile path.")
    p_lock.add_argument("--check", action="store_true", help="Exit 1 if lockfile drifted.")
    p_lock.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_lock_diff = sub.add_parser(
        "lock-diff",
        help="Compare two lockfiles without fetching blobs.",
        description="Compare lockfiles offline. Exit 0 if equal, 1 if different, 2 on error.",
    )
    p_lock_diff.add_argument("old", type=Path, metavar="OLD")
    p_lock_diff.add_argument("new", type=Path, metavar="NEW")
    p_lock_diff.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_push = sub.add_parser(
        "push",
        help="Upload deduplicated SHA-256 cassette blobs to an HTTP/S3/file CAS remote.",
    )
    p_push.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_push.add_argument("--remote", required=True, help="Remote URI (http(s)://, s3://, file://).")
    p_push.add_argument("--lock", type=Path, default=None, dest="lock_path")
    p_push.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_pull = sub.add_parser(
        "pull",
        help="Download & SHA-256 verify cassettes listed in `tapes.lock.json`.",
    )
    p_pull.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_pull.add_argument("--remote", required=True, help="Remote URI (http(s)://, s3://, file://).")
    p_pull.add_argument("--lock", type=Path, default=None, dest="lock_path")
    p_pull.add_argument(
        "--force", action="store_true", help="Re-download even if local SHA matches."
    )
    p_pull.add_argument(
        "--dry-run",
        action="store_true",
        help="Report up-to-date/missing/different cassettes without writing or downloading.",
    )
    p_pull.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "encrypt":
        return _cmd_encrypt(
            args.target,
            key_env=args.key_env,
            alg=args.alg,
            delete_source=args.delete_source,
            dry_run=args.dry_run,
            force=args.force,
        )
    if args.command == "decrypt":
        return _cmd_decrypt(
            args.target,
            key_env=args.key_env,
            compress=args.compress,
            delete_source=args.delete_source,
            dry_run=args.dry_run,
            force=args.force,
        )
    if args.command == "rekey":
        return _cmd_rekey(
            args.target,
            old_key_env=args.old_key_env,
            new_key_env=args.new_key_env,
            alg=args.alg,
            dry_run=args.dry_run,
        )
    if args.command == "sign":
        return _cmd_sign(
            args.target,
            signing_key=args.signing_key,
            encryption_key=args.encryption_key,
            dry_run=args.dry_run,
            as_json=args.as_json,
        )
    if args.command == "heal":
        return _cmd_heal(
            args.target,
            ignore_fields=args.ignore_fields,
            ignore_query_params=args.ignore_query_params,
            match_on=args.match_on,
            match_headers=args.match_headers,
            dry_run=args.dry_run,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "mcp-proxy":
        return _cmd_mcp_proxy(
            args.tape,
            run_passthrough if run_passthrough is not None else args.cmd,
            mode=args.mode,
            redact_pii=args.redact_pii,
            encryption_key=args.encryption_key,
        )
    if args.command == "lock":
        return _cmd_lock(
            args.directory,
            output=args.output,
            check=args.check,
            as_json=args.as_json,
        )
    if args.command == "lock-diff":
        return _cmd_lock_diff(args.old, args.new, as_json=args.as_json)
    if args.command == "push":
        return _cmd_push(
            args.directory,
            remote=args.remote,
            lock_path=args.lock_path,
            as_json=args.as_json,
        )
    if args.command == "pull":
        return _cmd_pull(
            args.directory,
            remote=args.remote,
            lock_path=args.lock_path,
            force=args.force,
            dry_run=args.dry_run,
            as_json=args.as_json,
        )
    return None
