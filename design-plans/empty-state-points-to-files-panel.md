# Empty-state guidance names the control the user can actually see

Written against: working tree at commit `c8fcc0c46f16233e10ccc356fb63e9de7508a2f1` with uncommitted modifications to `dashboard/app.py` (1737 insertions / 441 deletions vs HEAD). Line numbers below describe that uncommitted working tree. Anchor on the quoted strings, not the line numbers — if a string is absent, stop and re-derive (see Stop conditions).

## Evidence chain

- Surface: `dashboard/app.py` — Streamlit dashboard, `main()`. Two rendered states: (a) Overview tab with `st.session_state.data is None`, (b) Compare tab with fewer than 2 entries in `st.session_state.loaded_files`.
- Problem: both empty states instruct the user to load data from the sidebar, while the primary loader is the Files panel rendered in the main column directly above the tabs — expanded by default in exactly the state where these empty states appear. The Overview copy additionally quotes a button label, **Load sample data**, that does not exist on that panel; the panel's button reads **Load sample**.
- Design evidence:
  - `main()` calls `render_file_bar()` (line 1828) before `st.tabs(...)` (line 1831), so the Files panel is always above the tab content.
  - `render_file_bar()` sets `st.session_state.file_bar_open = (n == 0)` (line 1560) — with zero files loaded the panel body renders expanded.
  - The expanded body contains the uploader `st.file_uploader("Add files", ...)` (line 1598) and `st.button("Load sample", ..., key="fb_sample")` (line 1607).
  - Overview empty state: `Use the <strong style="color:#d0d6e0;">sidebar on the left</strong> to upload a CSV,` (line 767) and `Excel, or Parquet file — or click <strong style="color:#d0d6e0;">Load sample data</strong>` (line 768).
  - Compare empty state: `<div class="empty-desc">Upload 2 or more files using the sidebar to compare them side by side.</div>` (line 1711).
  - The sidebar's own button is `st.button("Load sample data", ...)` (line 591) — the source of the quoted label, on a different surface.
  - `main()` carries the inline comment `sidebar()   # keep sidebar as backup (may be hidden on some versions)` (line 1826), which identifies the sidebar as the secondary path.
- Owner: the two empty-state markdown blocks in `dashboard/app.py`. Both are literal HTML strings passed to `st.markdown(..., unsafe_allow_html=True)`; neither reads from a shared copy constant.
- Scope and affected surfaces: `dashboard/app.py:762-771` (Overview empty state, inside `tab_overview()`), `dashboard/app.py:1707-1713` (Compare empty state, inside `tab_compare()`).
- Uncertainty: none for the copy change itself. One adjacent condition is documented under Stop conditions: the Files panel's collapse control does not currently function, which means users who arrive with files already loaded see the panel collapsed and cannot expand it. That defect is out of scope here and is not a precondition for this change — with zero files the panel renders expanded, which is the state these two empty states occupy.

## Design decision

Rewrite both empty-state bodies so they name the Files panel above the tabs and quote its actual button label. The root problem is that first-run wayfinding copy names a surface the user is not looking at and a control label that is not on screen; correcting the copy resolves it at the only place it is authored. Do not move, restyle, or remove either loader — the duplication of loaders is a separate product question and is explicitly excluded below.

## Reuse

- `.empty-state`, `.empty-icon`, `.empty-title`, `.empty-desc` — existing empty-state classes defined at `dashboard/app.py:196-221`. Keep the same element structure and class names.
- `<strong style="color:#d0d6e0;">` — the existing in-copy emphasis treatment already used on lines 767-768 for the two highlighted phrases. Reuse it verbatim for the new highlighted phrases; `#d0d6e0` is the established emphasis color in this block.
- Exemplar: `dashboard/app.py:762-771` — the Overview empty state's current structure is the pattern to preserve.

No new primitive is required. This change introduces no token, class, or component.

## Changes

1. `dashboard/app.py:762-771` — Overview empty state, inside `tab_overview()`, the `st.markdown` block that opens with `<div class="empty-state">` and contains `<div class="empty-title">No dataset loaded</div>`
   - Change: replace the `<div class="empty-desc">…</div>` body so it directs the user to the Files panel above the tabs rather than the sidebar, and quotes the label that panel actually renders. Target content: point at the **Files** panel above, name CSV / Excel / Parquet as accepted formats, and offer **Load sample** as the alternative. Keep both highlighted phrases wrapped in `<strong style="color:#d0d6e0;">` as the current copy does. Do not reference the sidebar in this block.
   - Preserve: the `.empty-state` wrapper, the `.empty-icon` `—` glyph, the `.empty-title` text `No dataset loaded`, the `.feature-grid` block that follows (lines 772-797), and the `return` on line 799.
   - Verify: with no data loaded, the Overview tab's empty state names the Files panel and the string `Load sample` appears in the copy; the strings `sidebar on the left` and `Load sample data` do not appear anywhere in `tab_overview()`.

2. `dashboard/app.py:1707-1713` — Compare empty state, inside `tab_compare()`, the `st.markdown` block containing `<div class="empty-title">Need at least 2 files</div>`
   - Change: replace `Upload 2 or more files using the sidebar to compare them side by side.` so it names the Files panel above the tabs as the place to add files. Keep it a single sentence in `.empty-desc`, consistent in length and register with the Overview copy.
   - Preserve: the `.empty-state` wrapper, the `.empty-icon` `—` glyph, the `.empty-title` text `Need at least 2 files`, and the `return` on line 1714.
   - Verify: with fewer than 2 files loaded, the Compare tab's empty state names the Files panel; the string `using the sidebar` does not appear in `tab_compare()`.

## Scope

- Inherit: the Overview tab's no-data state and the Compare tab's fewer-than-2-files state. These are the only two consumers; both are literal strings with no shared owner, so both must be edited.
- Verify: the sidebar's own copy at `dashboard/app.py:573-578` (the "Tip: to add more files…" hint) and its button label `Load sample data` at line 591 — read them to confirm this change does not create a new contradiction, but do not edit them under this plan.
- Exclude: the duplicated loader itself. The sidebar (`sidebar()`, lines 556-729) and the Files panel (`render_file_bar()`, lines 1554-1700) each implement upload, sample loading, file listing, and combine. Consolidating them is a product decision, not a copy correction, and is not authorized here. Also excluded: the label divergence between `Load sample data` (line 591, sidebar) and `Load sample` (line 1607, Files panel) — this plan makes the copy match the panel the user is looking at and does not rename either button. Also excluded: the non-functioning Files-panel collapse control.

## Validation

- Product: launch the app with no data loaded. Read the Overview empty state and follow it literally. The control it names must be visible on screen without scrolling the sidebar into view, and clicking it must load data. Repeat for the Compare tab with exactly one file loaded.
- Interface: check the Overview no-data state and the Compare fewer-than-2-files state. Confirm the copy stays inside `.empty-desc`'s `max-width: 320px` (line 219) without an awkward orphan line, and that the two blocks read consistently with each other. Check at the default wide layout (`layout="wide"`, line 28) and at a narrowed browser window.
- System: confirm no new class, token, or component was introduced, and that the emphasis treatment is still `<strong style="color:#d0d6e0;">` rather than a second parallel emphasis style.
- Repository: `grep -n "sidebar on the left\|using the sidebar\|Load sample data</strong>" dashboard/app.py` → no matches. Then `grep -c "class=\"empty-state\"" dashboard/app.py` → `3` (unchanged; the third is the Compare block's sibling usage — confirm the count is what it was before your edit rather than assuming this number).

## Stop conditions

- Stop if any quoted anchor string is absent from `dashboard/app.py`. The file has 1737 uncommitted insertions relative to HEAD, so it may have moved again; re-locate the two empty-state blocks by their `.empty-title` text before editing, and stop if either block no longer exists.
- Stop if `render_file_bar()` is no longer called from `main()` before `st.tabs`, or if `file_bar_open` no longer defaults to `(n == 0)`. Either change breaks the premise that the Files panel is visible and expanded in these two states, and the correct copy target would then have to be re-derived.
- Stop if the Files panel's uploader or its `Load sample` button has been removed or relabeled — the copy must quote the label actually rendered.
- Stop if scope must widen to removing or restyling either loader.

## Design documentation

- After acceptance and validation: record that the main-column Files panel is the primary data-loading surface and the sidebar is the secondary path, so that empty states and onboarding copy address the Files panel. No `DESIGN.md` exists in this repository; create one at the repository root with a short `## Surfaces` section holding this decision, or append it to an existing design section if one has been added by then.
