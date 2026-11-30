# Files panel sits on the documented Layer 2 card surface

Written against: working tree at commit `c8fcc0c46f16233e10ccc356fb63e9de7508a2f1` with uncommitted modifications to `dashboard/app.py` (1737 insertions / 441 deletions vs HEAD). Line numbers below describe that uncommitted working tree; the value `#1e2126` does not appear in the committed version of this file at all. Anchor on the quoted strings, not the line numbers.

## Evidence chain

- Surface: `dashboard/app.py` — the Files panel rendered by `render_file_bar()` in the main column, above the tabs. Renders on every page load via `main()` (line 1828), in every state.
- Problem: the Files panel's header and body use background `#1e2126`, a surface value that is not part of the surface system documented in this file, while carrying the same border token and corner radius as every other card at the same depth in the main column. It reads as a different elevation than its siblings for no documented reason.
- Design evidence:
  - The surface system is stated in the stylesheet's own comment block at `dashboard/app.py:45-49`:
    - `/* Layer 0: #111217  page bg */`
    - `/* Layer 1: #181b1f  sidebar */`
    - `/* Layer 2: #22252b  cards   */`
    - `/* Layer 3: #2c2f35  raised  */`
  - `#1e2126` appears in none of those four layers.
  - Every other card-role container in the main column uses Layer 2 `#22252b` with the identical border `1px solid rgb(54, 57, 64)` and `border-radius: 8px`:
    - `.kpi-card` — `dashboard/app.py:128-131`
    - `.data-card` — `dashboard/app.py:186-191`
    - `.empty-state` — `dashboard/app.py:196-199`
    - `.feature-item` — `dashboard/app.py:230-234`
  - The Files panel declares that same border and radius but a different background, at two sites:
    - header: `background:#1e2126;border:1px solid rgb(54,57,64);` (line 1569)
    - body: `'<div style="background:#1e2126;border:1px solid rgb(54,57,64);'` (line 1590)
  - Layer 3 `#2c2f35` is in live use for a raised state — `.stButton > button:hover` at `dashboard/app.py:294` — so the documented layers are not aspirational; they are consumed.
  - No cited source in this repository declares an exception for the Files panel. There is no `DESIGN.md`; `README.md` contains badge markup only; `CONTRIBUTING.md:127` governs Python style only.
- Owner: the two inline `style` attributes inside `render_file_bar()` (`dashboard/app.py:1554-1700`). The panel is styled inline, not through a CSS class, so it has no shared owner in the stylesheet.
- Scope and affected surfaces: `dashboard/app.py:1569` and `dashboard/app.py:1590`.
- Uncertainty: none for these two sites — the sibling cards fix the intended value at Layer 2. Two other uses of `#1e2126` are deliberately **not** covered by this plan because their correct layer is genuinely ambiguous; see Exclude.

## Design decision

Set the Files panel's header and body background to the documented Layer 2 value `#22252b`. The panel is a bordered card in the main content column at the same depth as `.kpi-card`, `.data-card`, `.empty-state`, and `.feature-item`, and it already matches those siblings on border color and corner radius; aligning the background is what makes it read at the same elevation. This is the appropriately scoped change because the divergence is authored at exactly these two inline declarations and nowhere else.

## Reuse

- Layer 2 surface value `#22252b`, documented at `dashboard/app.py:47` and consumed by four existing card classes.
- Border token `1px solid rgb(54, 57, 64)` and `border-radius: 8px` — already correct on the panel; leave untouched.
- Exemplar: `.data-card` at `dashboard/app.py:186-193` — the closest analogue, a bordered container in the main column.

No new primitive is required. Do **not** introduce a `.file-bar` class, a CSS variable, or a fifth surface layer as part of this change: the panel needs an existing value, not a new abstraction. (Extracting these inline styles into a shared class would be a reasonable follow-up, but it is a refactor with its own consumers to consider and is not authorized here.)

## Changes

1. `dashboard/app.py:1569` — the header `st.markdown` inside `render_file_bar()`, in the f-string that opens `<div style="` and contains `background:#1e2126;border:1px solid rgb(54,57,64);`
   - Change: replace `#1e2126` with `#22252b`. Change the background value only.
   - Preserve: the border declaration, `border-radius:8px`, `padding:10px 16px`, the conditional `margin-bottom` and conditional bottom corner radii driven by `is_open` (lines 1571-1573), `cursor:pointer`, the flex layout, and the `onclick` attribute exactly as they are.
   - Verify: the Files panel header renders the same background as a KPI card on the Overview tab.

2. `dashboard/app.py:1590` — the body `st.markdown` inside `render_file_bar()`, the string `'<div style="background:#1e2126;border:1px solid rgb(54,57,64);'`
   - Change: replace `#1e2126` with `#22252b`. Change the background value only.
   - Preserve: `border-top:none`, `border-radius:0 0 8px 8px`, `padding:16px`, `margin-bottom:16px`, and the closing `</div>` written at line 1700.
   - Verify: with the panel expanded, header and body form one continuous surface at the same background as the surrounding cards, with no seam at the header/body join.

Both sites must change together. Changing one produces a two-tone panel.

## Scope

- Inherit: the Files panel header (always rendered) and its body (rendered when `file_bar_open` is true). Every page view is affected, since the header renders unconditionally.
- Verify: the Overview tab, where the panel sits directly above `.kpi-card` elements (`dashboard/app.py:807-835`) and `.empty-state` (`dashboard/app.py:762-771`) — this adjacency is where a mismatch was most visible and where the fix must be confirmed. Also verify the active-file highlight inside the panel body still reads: active cards use `background: rgba(94,106,210,0.08)` over the panel surface (line 1627), and inactive cards use `#22252b` (line 1627) — after this change, inactive file cards will match the panel body they sit on. Confirm the `1px solid rgb(54,57,64)` border on those inner cards still separates them adequately; if it does not, stop rather than inventing a new inner surface value.
- Exclude: the two other `#1e2126` uses, whose correct layer this evidence cannot determine:
  - the AI Insights floating panel at `dashboard/app.py:1492` and its sticky header at `dashboard/app.py:1502` — a `position:fixed` overlay, arguably Layer 3 `#2c2f35`, arguably a legitimate overlay exception. Reject reassigning it without a documented decision.
  - the correlation heatmap's mid-scale colorscale stops at `dashboard/app.py:1020`, which are chart data colors, not a container surface.
  - the dead stylesheet rules `#insights-panel` (line 396) and `.ip-header` (line 414), which reference classes no longer rendered by `render_insights_fab()`.
  - `PLOT_LAYOUT`'s `plot_bgcolor="#1a1d23"` (line 494) — also off-system, but chart plot areas have no documented layer assignment.

## Validation

- Product: launch the app, load `data/sample_data.csv` via **Load sample**, and confirm file management still works — the panel renders, file cards list, the active file is distinguishable.
- Interface: check the Overview tab with no data (panel expanded, empty state below it) and with data loaded (panel header above the KPI row). Confirm the panel no longer reads as a distinct elevation from adjacent cards, and that the header/body join is seamless when expanded. Check with 1 file and with 3+ files so the inner file-card grid (lines 1620-1662) is exercised. Check at the default wide layout and at a narrowed window.
- System: confirm the panel now consumes an existing documented layer and that no fifth surface value, no new CSS class, and no CSS variable were added.
- Repository: `grep -n "1e2126" dashboard/app.py` → exactly 5 matches, at the AI Insights panel, its sticky header, the heatmap colorscale, and the two dead `#insights-panel` / `.ip-header` rules. No match inside `render_file_bar()`. Then `grep -c "22252b" dashboard/app.py` → the prior count plus 2.

## Stop conditions

- Stop if any quoted anchor string is absent. The file carries 1737 uncommitted insertions relative to HEAD; re-locate both sites inside `render_file_bar()` before editing.
- Stop if the surface-layer comment block at `dashboard/app.py:45-49` has been removed or its values changed — it is the contract this plan rests on, and without it the intended value must be re-derived from the sibling cards alone.
- Stop if a documented exception for the Files panel has since been recorded anywhere in the repository.
- Stop if the Files panel has been converted to a CSS class or a Streamlit container in the meantime — the change then belongs in the stylesheet, with different consumers to check.
- Stop if scope must widen to the AI Insights panel, `plot_bgcolor`, or a general token extraction.

## Design documentation

- After acceptance and validation: record that the main-column Files panel is a Layer 2 card surface, and that the AI Insights overlay's layer assignment remains undecided. No `DESIGN.md` exists; create one at the repository root with a `## Surfaces` section restating the four layers from `dashboard/app.py:45-49` plus these two notes, so the contract lives somewhere other than a CSS comment.
