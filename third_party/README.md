# Optional Third-Party Sources

The release excludes complete third-party repositories. Baseline adapters look
for optional source checkouts under `third_party/` by default, or under the
directory set by `PASSMIL_THIRD_PARTY_DIR`.

```text
third_party/
  MambaMIL/
  2DMamba/
  PSA-MIL/
```

These directories are ignored by Git. Install or clone them only after reading
`LICENSES.md` and the upstream repository terms.
