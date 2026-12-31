# Contributing to host-resources

Thanks for helping. The repo follows the same conventions as the other
Hermes plugin repos in this workspace (e.g. `hermes-basalt-status`).

## Ground rules

- **Changes stay inside the plugin directory.** Never edit Hermes source
  (`~/.hermes/hermes-agent`) to make a plugin behave differently — if a
  capability is missing from the plugin API, name the gap first and let the
  maintainer decide between a plugin-side workaround and a core change.
- **Every path fails open.** The hook and the tool must never raise into a
  turn: unreadable `/proc`, a missing `nvidia-smi`, or an unexpected value
  degrades the readout, it does not break the turn.
- **Missing is not zero.** Keep `null` / `n/a` for values the host did not
  report (GPU temperature, unreadable `/proc` fields) instead of inventing `0`.
- **Observation only.** No writes to host state, no network calls, no
  telemetry.

## Workflow (GitFlow)

1. Branch off `develop`: `git checkout -b develop` (or a feature branch from
   it). Do the work on `develop`; `main` exists to cut releases.
2. Conventional Commits — `feat:`, `fix:`, `chore:`, `docs:`, `ci:`,
   `test:`. The release version is computed from these messages, so the
   prefix decides the semver bump (`feat:` → minor, `fix:` → patch,
   `chore:`/`docs:`/`ci:` → no release).
3. Open a PR into `develop`, CI green, review, merge (`--no-ff`).

## Checks

Run these locally before pushing — CI runs the same ones:

```bash
python3 -m pytest -q          # tests: line formatting + threshold logic
hermes plugins validate .     # manifest, capability probe, declared-vs-registered
```

Rules for tests: faked `/proc` data and faked `nvidia-smi` output only — a
test must pass on a machine with no GPU and no `/proc`-shaped assumptions
about the host. Cover each threshold's strict boundary (equal-to-the-limit
must not warn) and the fail-open paths.

## Releasing

1. Merge `develop` into `main`: `git merge --no-ff develop`.
2. Push `main` — `.github/workflows/release.yml` runs semantic-release:
   version from the conventional commits → `scripts/sync-version.py` updates
   `plugin.yaml` → version files committed and tagged `vX.Y.Z` → GitHub
   release published.
3. Verify with `gh run list --branch main` and `gh release view vX.Y.Z`.
   Never hand-bump the version or create tags manually.

The release job is guarded with
`if: github.repository == '<owner>/<repo>'`, so forks of this repo never
publish releases to someone else's repository. When forking, update that
guard in `.github/workflows/release.yml`.

`CHANGELOG.md` is hand-curated after each release (an `[Unreleased]` section
is maintained as work lands; entries move under the version heading when it
ships).

## Style

- Python: stdlib only at runtime; no new dependencies.
- Keep the injected line **one line** — it is paid for on every turn.
- Docstrings explain *why*, not *what*; comments flag the non-obvious (strict
  inequalities, cache TTLs, fail-open points).
