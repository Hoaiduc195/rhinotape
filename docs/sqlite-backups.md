# SQLite cassette backups

Use `SQLiteCassetteStore.backup()` to snapshot committed cassettes and indexed metadata, including WAL data, without closing the source store. An in-memory store can also be backed up to a file.

```python
from rhinotape import SQLiteCassetteStore

with SQLiteCassetteStore("cassettes.db") as store:
    store.backup("snapshot.db")

with SQLiteCassetteStore("snapshot.db") as snapshot:
    print(snapshot.list_keys())
```

The destination parent must already exist. Existing destinations are refused unless `overwrite=True`; replacement happens only after the staged SQLite backup has been checked. The default no-overwrite path requires a filesystem supporting hard links. Do not use the destination concurrently or change its directory during backup. Source database aliases, symbolic-link destinations and destination SQLite sidecars are refused. Failed copying or publication leaves an existing destination intact.

Operations on the same store instance are serialized; other SQLite connections can continue writing, subject to SQLite's normal locking and backup behavior. The resulting snapshot is consistent but is not guaranteed to represent the instant the call began. No power-loss durability guarantee is made.

Encrypted cassette payloads are copied without decryption or re-encryption. Supply the original encryption key when reopening the snapshot. Index metadata retains the source's existing encryption behavior; protect backup files as you would the source database.
