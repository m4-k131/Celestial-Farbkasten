# AGENT_JOURNAL.md — Celestial-Farbkasten (GitHub: m4-k131/astro_project)

Append-only shared log for agents (claude, devin, codex, opencode, ...) working
on this repo. Newest entries at the bottom. See `.cursor/rules/astro-pipeline-overview.mdc`
for the codebase overview. On starting work, read the recent entries relevant
to your task before changing anything; after meaningful work, append a
compact entry in the same format. Keep entries short — a journal, not a
transcript.

Entry format:

```
## YYYY-MM-DD · <agent-name> · <short-topic>
- task: what you were doing
- found: key findings / decisions / problems hit
- status: done | in-progress | blocked (reason)
- next: what a follow-up agent should know
```

---

## 2026-12-10 · claude · first review pass + project-location audit

- task: general code review (user: "feature rich but still performant and
  clean implementation?" sanity check, same pass as done on the
  vividspektrum/hyprgram repo) + figure out why this project felt "messy"
  to find/sort on disk.
- found (code, this working copy — `/mnt/shared_data/Code/githubmirror/Celestial-Farbkasten`,
  branch `main`, HEAD `af5a9f9`): overall clean and small (~1.7k lines in
  `src/`, ~370 lines of tests, real CI on `pull_request` → `main` running
  `ruff format --check`, `ruff check`, `pytest`). Concrete issues found:
  - `src/extract_png_from_fits.py:47` — `apply_transormation` (typo in its
    own name) is dead code: defined, never called anywhere, carries a
    `# ???` comment. Safe to delete.
  - `src/lib/misc.py` is a 0-byte file — vestigial, imported nowhere.
  - `src/paths.py:6` — `CONFIG_DIR = PROJECT_ROOT / "config"` points at a
    directory that doesn't exist; the real directory is `configs/` (plural).
    The constant is unused everywhere in `src/`/`tests/` (only `web/app.py`
    defines its own, correctly-named, local `CONFIG_DIR`), so this is latent
    rather than active breakage — but a landmine for whoever reaches for
    `paths.CONFIG_DIR` next. One-line fix: rename to `"configs"` (or delete
    if truly unused — confirm no external config references it first).
  - `src/combiner.py` `combine_config` stacks layer images with
    `np.array(float_images)` + `.sum(axis=0)`, which assumes every layer is
    the same pixel size. If two source PNGs in one combine config differ in
    dimensions, this raises a confusing low-level numpy/shape error instead
    of a clear "layer N is WxH, expected WxH" message. Not hit in practice
    yet (extract output sizes are driven by one shared reference image per
    target), but worth a guard + clear error if combine configs ever mix
    independently-sized sources.
  - **In-progress, uncommitted work found in this working copy** (not
    blamed on any agent — looks like the user's own current work): a new
    `web/` Flask preview UI (`web/app.py`, untracked) plus matching
    `preview_width` plumbing through `src/combiner.py` (uncommitted diff).
    Two things worth fixing before this ships:
    1. `web/app.py` `main()` calls `app.run(host=args.host, port=args.port,
       debug=True)` with `--host` defaulting to `"0.0.0.0"`. Flask's debug
       mode + binding all interfaces together is a known risk (interactive
       debugger reachability) and there's no auth on any route.
    2. Every route that takes a combine-config JSON body (`/api/preview`,
       `/api/export`) passes `image_config["path"]` straight into
       `cv2.imread()` / `open()` with **no path restriction** — and the
       recursive `path.endswith(".json")` branch in `combine_config` will
       `open()` and JSON-parse *any* path on disk the process can read, so
       a client on the LAN can use this as an arbitrary local file-read
       oracle. Likewise `/api/images?dir=` lets a caller list `*.png` under
       any directory, not just the configured one. None of this is
       dangerous on a single-user loopback tool, but it's bound to
       `0.0.0.0` by default, so it's reachable from the whole LAN as-is.
    No tests yet for `web/` or `preview_width` — expected, this is WIP.
- found (project-location mess — why this repo felt hard to find): see the
  dedicated section below. Short version: there is a **second, independent
  clone of this same GitHub repo** sitting at
  `/mnt/shared_data/Code/my/ASTRO/astro_project`, checked out to branch
  `blending` (not `main`), holding **399GB of real, git-ignored output data**
  (`outputs/download` 212G, `outputs/extracted_png` 182G, `outputs/color_image`
  4.8G) that exists *only* in that one location, plus an **unmerged feature
  branch** (`blending`, commit `5592b42`, "adds alpha compositing support
  for layer blending") that was pushed to `origin/blending` on 2026-06-04
  and never merged to `main` or ported into this working copy.
- status: code review done. Project-location cleanup is **blocked on user
  decisions** (data-destructive and feature-triage choices aren't an
  agent's to make) — see below. Did not touch `outputs/`, `.env`, the old
  clone, or any git branch/history as part of this pass.
- next: once the user decides fate of the old clone's `outputs/` data and
  the `blending` branch (see below), update this entry's status and, if the
  old clone is removed, note the final disposition here so a future agent
  doesn't go looking for it again.

### Project-location mess — details for whoever picks this up

Two independent working copies of `github.com/m4-k131/astro_project` exist:

| | path | branch @ HEAD | state |
|---|---|---|---|
| **active** | `/mnt/shared_data/Code/githubmirror/Celestial-Farbkasten` | `main` @ `af5a9f9` | has today's WIP (`web/` Flask UI, uncommitted) |
| **stale** | `/mnt/shared_data/Code/my/ASTRO/astro_project` | `blending` @ `5592b42` | old Windows-era checkout; see below |

Checked and ruled out as *not* a data-loss risk on their own:
- The "stale" clone shows `git status` as 28 files modified, but every one
  of them is **pure CRLF/LF line-ending churn** (verified via `git diff` on
  several — e.g. `src/lib/colors.py` shows every line "changed" with
  identical content, `pytest.ini` diff is whitespace-only). This is a
  leftover from when the project lived at `C:\Users\malte\Code\astro_project`
  on Windows (confirmed via stray pylint-cache/Cursor-snapshot/`.lnk` files
  still referencing that path under `/mnt/windows_sys/Users/malte/...` —
  harmless clutter, not actionable, ignore unless doing a broader Windows
  profile cleanup).
- `5592b42` (the "blending" branch tip) is **not lost work** — it's fully
  present on `origin/blending` on GitHub. Checked via
  `git branch -r --contains 5592b42` and `git ls-remote`.
- `.env` in the stale clone (contains `MAST_API_TOKEN`) is properly
  `.gitignore`d; user confirmed the token auto-expires, so this is a non-issue.

What is **not** safe and needs a decision before anything is deleted:
- `outputs/` in the stale clone (**399GB**, entirely untracked/gitignored)
  is the only copy of that downloaded/extracted data. Re-downloading would
  mean re-querying MAST and re-running the extract pipeline from scratch —
  slow, per the README ("FITS files are large and slow to download").
- The `blending` branch adds a real, well-written feature
  (`alpha_composite` / Porter-Duff "over" blending as an alternative to
  additive layer summing in `combine_config`, ~45-line diff, has a proper
  docstring) that was apparently forgotten rather than abandoned — it's
  never been superseded by anything on `main`.
- There's also a stray, empty (`0` bytes) `ageofsail/` directory sitting
  inside the stale clone — an unrelated project name, looks like leftover
  clutter from an older manual folder-sorting scheme, not actual project
  files. Harmless, but confirms the "mess of sorting projects" the user
  flagged — worth a broader look if the user wants a general `Code/`
  directory audit beyond just this repo.

Do not `rm -rf` the stale clone or its `outputs/` without the user
explicitly signing off on where (or whether) that 399GB moves, and without
a decision on the `blending` feature (port it, or let it go).

### Resolution (same session, after user decision)

User chose: move the data, port the feature.

- Moved `outputs/` (399GB: `download` 212G, `extracted_png` 182G,
  `color_image` 4.8G, `color_image_cropped`/`csv`/`benchmark` + a handful of
  stray unrelated JPGs that were sitting loose at `outputs/` top level —
  moved as-is, not curated) from the stale clone into this repo's
  `outputs/` via a same-filesystem `mv` (instant rename, both paths are on
  `/dev/nvme2n1p1`). Confirmed `outputs/*` is already in this repo's
  `.gitignore` before moving, so nothing got staged.
- Ported the `alpha_composite`/`_composite_layers` feature from
  `origin/blending` (`5592b42`) onto `src/combiner.py` on `main`, reapplied
  by hand on top of the uncommitted `preview_width` WIP already in this
  working copy (the branch had diverged too far from `main` for a clean
  cherry-pick to apply, same change, done manually: `alpha_composite()` +
  `_composite_layers()` added verbatim, `combine_config`'s layer-collection
  loop switched from plain additive `np.array(...).sum(axis=0)` to
  `_composite_layers()`, each layer now carries its optional `image_config["alpha"]`
  alongside the image). Documented the new `alpha` field in
  `.cursor/rules/astro-src-implementation.mdc`'s Combine JSON contract.
  Verified: full `pytest` suite (9 passed), `ruff check` + `ruff format --check`
  both clean on `src/combiner.py`.
- Removed the stray empty (`0`-byte) `ageofsail/` directory from the stale
  clone.
- Left alone (not approved for action): the `blending` branch itself on
  GitHub (still there, now effectively superseded — fine to delete later
  if the user wants), and the stale clone's directory/`.git` itself
  (now only ~3.4MB of code + its own git history, no large data left in
  it — low-risk to remove whenever the user wants, but wasn't asked for,
  so left in place).
- status: done for the parts the user decided on.
- next: if the user later wants the stale clone's directory itself gone
  (`/mnt/shared_data/Code/my/ASTRO/astro_project`), it's now safe to remove
  — the only things of value in it (the data, the blending feature) have
  already been rescued. Not done automatically since it wasn't explicitly
  asked for.

## 2026-12-31 · Codex · validate JSON inputs (#5)
- task: check CPU extract and combine configurations before image I/O.
- found: updated both schemas for current options and fixed eight nested JSON paths in the NGC 628 examples. Referenced grids and combine files are validated before use.
- status: done. Ruff checks passed, 20 pytest cases passed, and a synthetic FITS-to-composite run succeeded.
- next: keep the schemas in sync when adding new configuration options.
