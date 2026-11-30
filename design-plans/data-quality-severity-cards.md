# Data Quality severity counts use the same card treatment as the score beside them

Written against: working tree at commit `c8fcc0c46f16233e10ccc356fb63e9de7508a2f1` with uncommitted modifications to `dashboard/app.py` (1737 insertions / 441 deletions vs HEAD). Line numbers below describe that uncommitted working tree. Anchor on the quoted strings, not the line numbers.

## Evidence chain

- Surface: `dashboard/app.py` — EDA tab → **Data Quality** sub-tab, the summary row rendered when the `alerts` list is non-empty. Reached via `tab_eda()` → sub-tab `e4` (`dashboard/app.py:881`, `dashboard/app.py:1135`).
- Problem: a single four-column row presents four measures of the same class — one quality score and three severity counts — in two different visual treatments. The first cell is a bordered, centered card with an uppercase micro-label and a tabular monospace value; the other three are bare `st.metric` calls with no border, no card surface, left alignment, and Inter numerals. The row reads as one card followed by three loose numbers rather than as one set.
- Design evidence:
  - `dashboard/app.py:1176` — `c1, c2, c3, c4 = st.columns(4)` opens one row; all four cells are siblings at the same depth.
  - `dashboard/app.py:1177` — `c1` renders custom card markup: `background:#22252b`, `border:1px solid rgb(54,57,64)`, `border-radius:8px`, `padding:16px`, `text-align:center`, an `11px` uppercase label with `letter-spacing:0.4px` in `#8a8f98`, a `32px` weight-`700` value in `JetBrains Mono,monospace` colored by `score_color`, and an `11px` `#5f6268` sub-line reading `/ 100`.
  - `dashboard/app.py:1178-1180` — `c2.metric("High severity", high, delta=None)`, `c3.metric("Medium severity", med, delta=None)`, `c4.metric("Low severity", low, delta=None)`: Streamlit defaults, unstyled by the app's stylesheet.
  - The stylesheet defines the app's card-statistic pattern and it is not used here: `.kpi-card` (`dashboard/app.py:128-136`), `.kpi-label` (`dashboard/app.py:149-156`), `.kpi-value` (`dashboard/app.py:157-166`, including `font-family: 'JetBrains Mono'`, `font-variant-numeric: tabular-nums`), `.kpi-sub` (`dashboard/app.py:167-171`).
  - The same pattern is already applied to a five-cell statistic row elsewhere in this product: the Overview KPI row at `dashboard/app.py:807-835` uses `.kpi-row` / `.kpi-card` / `.kpi-label` / `.kpi-value` / `.kpi-sub`.
  - The stylesheet contains no rule targeting `[data-testid="stMetric"]`, so `st.metric` receives no app styling anywhere. Confirm with `grep -n "stMetric" dashboard/app.py` → no matches.
- Owner: `tab_eda()`, sub-tab `e4`, `dashboard/app.py:1168-1180`. The row is authored inline; the card classes it should reuse are owned by the stylesheet block at `dashboard/app.py:32-487`.
- Scope and affected surfaces: `dashboard/app.py:1176-1180`.
- Uncertainty: none regarding the pattern to adopt — `.kpi-*` is the established treatment for a row of statistics in this product, already proven on the Overview tab. One implementation detail is left to the executor: whether to keep `st.columns(4)` with four `st.markdown` cells or to replace the row with a single `.kpi-row` grid. Both reuse the same classes; see Changes.

## Design decision

Render the three severity counts with the same card treatment as the score cell they sit beside, reusing the existing `.kpi-card` / `.kpi-label` / `.kpi-value` / `.kpi-sub` classes. The root problem is that one row mixes a bespoke card with framework defaults; unifying the row on the pattern the stylesheet already defines — and that the Overview statistic row already uses — resolves it without inventing anything. The score cell keeps its severity-driven `score_color` and its larger value size, which encode a real difference in meaning; the three counts adopt the standard card.

## Reuse

- `.kpi-card`, `.kpi-label`, `.kpi-value`, `.kpi-sub` — `dashboard/app.py:128-171`.
- `.kpi-row` — `dashboard/app.py:122-127`, if the executor chooses the single-grid option. Note it is `grid-template-columns: repeat(5, 1fr)`, hardcoded to five columns; a four-cell row would need an inline `grid-template-columns: repeat(4, 1fr)` override on the wrapper. Prefer the `st.columns(4)` option below if you would rather not override it.
- Exemplar: `dashboard/app.py:807-835` — the Overview KPI row, showing exactly how these classes compose for a statistic row, including the conditional sub-line at line 832.
- Layer 2 surface `#22252b` and border `1px solid rgb(54, 57, 64)`, documented at `dashboard/app.py:45-49` — already carried by `.kpi-card`, so reusing the class inherits them.

No new primitive is required. Do not add a `.severity-card` class, a new color, or a new size step.

## Changes

1. `dashboard/app.py:1176-1180` — the four-column summary row inside `tab_eda()` sub-tab `e4`, opening at `c1, c2, c3, c4 = st.columns(4)`
   - Change: replace the three `st.metric` calls with markdown cells that use `.kpi-card` / `.kpi-label` / `.kpi-value` / `.kpi-sub`, so all four cells share one treatment. Labels stay `High severity`, `Medium severity`, `Low severity`; values stay the existing `high`, `med`, `low` integers. Use `.kpi-sub` for a unit line consistent with the score cell's `/ 100` — `alerts` is the natural unit, so a sub-line such as `alerts` on each count keeps the four cells structurally parallel. Convert the `c1` score cell to the same classes rather than leaving its inline styles: keep its `text-align:center` if you keep centering the row, keep the severity-driven `score_color` on the value via an inline `style="color:{score_color}"` on the `.kpi-value` element, and keep its `/ 100` sub-line. Two implementation shapes are acceptable, both reusing the same classes — either keep `st.columns(4)` and emit one `st.markdown` per cell, or emit a single `st.markdown` containing a four-cell grid with an inline `grid-template-columns: repeat(4, 1fr)`; pick one and apply it to the whole row.
   - Preserve: the values themselves and how they are computed (`high`, `med`, `low`, `score`, `score_color` at `dashboard/app.py:1170-1174`), the `score_color` thresholds (`#6ccf8e` ≥ 80, `#fbad37` ≥ 60, else `#ff5286`), the `12px` spacer at `dashboard/app.py:1182`, and the alerts dataframe that follows at `dashboard/app.py:1183-1187`.
   - Verify: on a dataset that produces alerts, the four cells render as one set — same surface, same border, same label treatment, same numeral family — with the score still colored by severity and still the largest value in the row.

## Scope

- Inherit: the EDA → Data Quality summary row only.
- Verify: the Overview KPI row (`dashboard/app.py:807-835`) still renders unchanged — it shares the `.kpi-*` classes, so confirm no stylesheet edit leaked into this change. If you added an inline `grid-template-columns` override, confirm it is scoped to the new row and did not modify `.kpi-row` at `dashboard/app.py:122-127`.
- Exclude: every other `st.metric` call in the product. They are out of scope here because each sits in a different context and none is adjacent to a conflicting treatment in the same row: `sidebar()` quick stats (`dashboard/app.py:726-729`), `tab_preprocessing()` before/after panels (`dashboard/app.py:1225-1227`, `dashboard/app.py:1262-1263`), and `tab_compare()` shape row (`dashboard/app.py:1734-1737`, which additionally uses `delta` — a feature the `.kpi-*` classes do not express). A product-wide decision to style or replace `st.metric` is a separate, larger change and is not authorized here. Also excluded: the `st.columns(4)` stat grids at `dashboard/app.py:920-930` and `dashboard/app.py:967-977`, which use their own inline card markup — related drift, but a different row and a different plan.

## Validation

- Product: launch the app, load `data/sample_data.csv` via **Load sample** (it contains injected nulls, so `alerts` will be non-empty), open EDA → Data Quality, and read the summary row. The quality score and the three severity counts must be legible and correct — cross-check the three counts against the severity column of the alerts table directly below.
- Interface: check the row with a dataset that yields alerts in all three severities, and with one that yields only some (a count of `0` must still render as a card, not collapse). Check the three `score_color` bands by testing a clean-ish dataset (high score), a moderately dirty one, and a heavily dirty one. Also check the `else` branch at `dashboard/app.py:1188-1189` — with no alerts the row does not render at all and the success message shows instead; confirm that path is untouched. Check at the default wide layout and at a narrowed window, where four cards share the row.
- System: confirm the row now consumes `.kpi-card` / `.kpi-label` / `.kpi-value` / `.kpi-sub` rather than a parallel severity-card pattern, that no new class or color was introduced, and that the stylesheet block at `dashboard/app.py:32-487` is unmodified.
- Repository: `grep -n "High severity\|Medium severity\|Low severity" dashboard/app.py` → three matches, none of them on a `.metric(` call. Then `grep -n "c2.metric\|c3.metric\|c4.metric" dashboard/app.py` → no matches within `tab_eda()`. Then `grep -c "kpi-card" dashboard/app.py` → the prior count plus 4 (or plus 3 if the `c1` score cell is left on inline styles, which this plan does not recommend).

## Stop conditions

- Stop if any quoted anchor string is absent. The file carries 1737 uncommitted insertions relative to HEAD; re-locate the row by its `st.columns(4)` line inside sub-tab `e4` before editing.
- Stop if the `.kpi-*` classes have been removed or renamed — the pattern to reuse would then have to be re-derived.
- Stop if a rule targeting `[data-testid="stMetric"]` has since been added to the stylesheet. That would mean `st.metric` is now a styled, owned component in this product, and unifying the row might instead mean converting the score cell to `st.metric` — the opposite correction. Re-derive before proceeding.
- Stop if scope must widen to the other `st.metric` call sites or to the two inline stat grids in the Distribution sub-tab.

## Design documentation

- After acceptance and validation: record that a row of statistics uses the `.kpi-card` family, and that raw `st.metric` is not the product's statistic presentation. No `DESIGN.md` exists; create one at the repository root with a `## Statistics` section holding this decision, and note the remaining `st.metric` call sites as known drift so a future pass has a starting list.
