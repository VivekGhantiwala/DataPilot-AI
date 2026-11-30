---
name: DataPilot Studio
description: A local-first data workspace — warm paper, editorial serif, and a single ember accent.
colors:
  # Core
  ember-clay: "#e05a35"
  ember-deep: "#b33b1b"
  ember-wash: "#fbede7"
  ember-lift: "#ad42201a"
  graphite-ink: "#24272b"
  quiet-grey: "#5d6268"
  neutral-grey: "#6a6f76"
  quiet-tile: "#92969b"
  hairline: "#e7e9ec"
  cool-paper: "#f7f8fa"
  pure-sheet: "#ffffff"
  # Secondary
  deep-sage: "#3e7566"
  sage-wash: "#edf4f0"
  sage-note: "#537769"
  # Tertiary
  muted-lavender: "#8c85b2"
  lavender-deep: "#736a91"
  lavender-ink: "#635b80"
  lavender-wash: "#f2f1f7"
  warm-card-stock: "#f1efe9"
  # The dark cover plate: one surface per view, with its own ink set
  charcoal-vault: "#252a29"
  plate-dot: "#e4e3c4"
  plate-cream: "#e1d7a6"
  plate-mint: "#bdc3b7"
  plate-body: "#b9c0b8"
  plate-quiet: "#bbc1b4"
  plate-stamp: "#c5c7b6"
  plate-sage-dot: "#cad09d"
  plate-pill: "#f0f1e9"
  plate-pill-ink: "#33382e"
  # The warm companion card
  warm-ink: "#5f5b50"
  warm-body: "#635d51"
  warm-foot: "#5f584c"
  warm-link: "#625a49"
  warm-icon: "#8e8066"
  warm-divider: "#dfdbd2"
  # Status and overlays
  attention-ink: "#6d5d3d"
  attention-wash: "#f6f1e7"
  attention-line: "#e7dfcd"
  danger-ink: "#ac3c2d"
  danger-wash: "#fff0ec"
  danger-line: "#f1c7bd"
  overlay: "#171d2659"
  scrim: "#12171625"
typography:
  display:
    fontFamily: "Georgia, Times New Roman, serif"
    fontSize: "40px"
    fontWeight: 400
    lineHeight: 1.12
    letterSpacing: "-1.5px"
  headline:
    fontFamily: "Segoe UI, Arial, sans-serif"
    fontSize: "clamp(29px, 2.3vw, 37px)"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-1px"
  headline-large:
    fontFamily: "Segoe UI, Arial, sans-serif"
    fontSize: "clamp(34px, 2.6vw, 42px)"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-1px"
  title:
    fontFamily: "Segoe UI, Arial, sans-serif"
    fontSize: "23px"
    fontWeight: 550
    lineHeight: 1.5
    letterSpacing: "-0.6px"
  body:
    fontFamily: "Segoe UI, Arial, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.55
    letterSpacing: "normal"
  label:
    fontFamily: "Segoe UI, Arial, sans-serif"
    fontSize: "14px"
    fontWeight: 600
    lineHeight: 1.5
    letterSpacing: "0.5px"
  mono:
    fontFamily: "Consolas, Courier New, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0.5px"
  step-13: {fontSize: "13px"}
  step-14: {fontSize: "14px"}
  step-15: {fontSize: "15px"}
  step-16: {fontSize: "16px"}
  step-17: {fontSize: "17px"}
  step-18: {fontSize: "18px"}
  step-20: {fontSize: "20px"}
  step-21: {fontSize: "21px"}
  step-22: {fontSize: "22px"}
  step-23: {fontSize: "23px"}
  step-24: {fontSize: "24px"}
  step-26: {fontSize: "26px"}
  step-27: {fontSize: "27px"}
  step-29: {fontSize: "29px"}
  step-30: {fontSize: "30px"}
  step-34: {fontSize: "34px"}
  step-35: {fontSize: "35px"}
  step-37: {fontSize: "37px"}
  step-40: {fontSize: "40px"}
  step-42: {fontSize: "42px"}
  step-48: {fontSize: "48px"}
rounded:
  paper: "2px"
  xs: "3px"
  sm: "4px"
  field: "5px"
  md: "6px"
  nav: "7px"
  lg: "8px"
  tile: "9px"
  xl: "10px"
  card: "12px"
  plate: "13px"
  panel: "14px"
  dialog: "17px"
spacing:
  hair: "3px"
  xs: "6px"
  sm: "9px"
  md: "12px"
  lg: "16px"
  xl: "21px"
  section: "24px"
  page: "42px"
components:
  button-primary:
    backgroundColor: "{colors.ember-clay}"
    textColor: "{colors.pure-sheet}"
    rounded: "{rounded.md}"
    padding: "10px 15px"
    height: "40px"
  button-primary-hover:
    backgroundColor: "{colors.ember-deep}"
    textColor: "{colors.pure-sheet}"
    rounded: "{rounded.md}"
    padding: "10px 15px"
    height: "40px"
  button-secondary:
    backgroundColor: "{colors.pure-sheet}"
    textColor: "{colors.graphite-ink}"
    rounded: "{rounded.md}"
    padding: "10px 15px"
    height: "40px"
  button-dark:
    backgroundColor: "{colors.graphite-ink}"
    textColor: "{colors.pure-sheet}"
    rounded: "{rounded.md}"
    padding: "10px 15px"
    height: "40px"
  icon-button:
    backgroundColor: "transparent"
    textColor: "{colors.quiet-grey}"
    rounded: "{rounded.md}"
    size: "36px"
  stat-card:
    backgroundColor: "{colors.pure-sheet}"
    textColor: "{colors.graphite-ink}"
    rounded: "{rounded.xl}"
    padding: "17px 19px 14px"
  hero-card:
    backgroundColor: "{colors.charcoal-vault}"
    textColor: "#f5f3e9"
    rounded: "{rounded.panel}"
    padding: "29px 30px"
  insight-card:
    backgroundColor: "{colors.pure-sheet}"
    textColor: "{colors.graphite-ink}"
    rounded: "{rounded.card}"
    padding: "25px"
  nav-item:
    backgroundColor: "transparent"
    textColor: "#646970"
    rounded: "{rounded.lg}"
    padding: "11px 13px"
    height: "43px"
  nav-item-active:
    backgroundColor: "{colors.ember-wash}"
    textColor: "{colors.ember-deep}"
    rounded: "{rounded.lg}"
    padding: "11px 13px"
    height: "43px"
  badge:
    backgroundColor: "{colors.lavender-wash}"
    textColor: "{colors.lavender-deep}"
    rounded: "{rounded.xs}"
    padding: "3px 6px"
  select:
    backgroundColor: "{colors.pure-sheet}"
    textColor: "#555b62"
    rounded: "{rounded.md}"
    padding: "7px 25px 7px 9px"
    height: "34px"
  dialog:
    backgroundColor: "{colors.pure-sheet}"
    textColor: "{colors.graphite-ink}"
    rounded: "{rounded.dialog}"
    padding: "29px"
    width: "min(510px, calc(100vw - 32px))"
---

# Design System: DataPilot Studio

## Overview

**Creative North Star: "The Analyst's Almanac"**

The interface is built like a well-made reference annual: a bound volume of tables, figures, and marginal notes that an analyst keeps open on the desk while working. It is warm where spreadsheets are grey, considered where dashboards are loud, and confident enough to put a serif headline on a data page. The volume has a cover plate — one deep charcoal card, near the top of every view, holding the headline finding — and the rest is paper.

Density is deliberately low-to-medium. Sections breathe in 20–26px gaps, cards hold a single idea each, and the page rhythm is set by an asymmetric two-column split (a wide working column and a narrower companion) rather than a uniform grid of boxes. Nothing is boxed for the sake of looking organized.

Depth is drawn, not cast. Almost every surface is a flat plane separated by a 1px hairline, which keeps a screen full of numbers calm. Shadows are rationed to objects that genuinely float above the page — dialogs, the report paper, the toast — so that when one appears it reads as a real layer.

Motion is used as punctuation, not decoration: a chart line draws itself in, an orbit rotates into place, a page fades up. All of it collapses to nothing under `prefers-reduced-motion: reduce`, and the print stylesheet strips the workspace chrome entirely so a view can leave as a document.

**Key Characteristics:**
- Warm paper surfaces and hairline separation; shadow is reserved for floating layers.
- A single ember accent (less than a tenth of any screen) against graphite ink and quiet grey.
- A three-voice type system: Georgia for statements, Segoe UI for working text, Consolas for machine values.
- One charcoal "cover plate" card as the anchor of a view, never more than one.
- Asymmetric working/companion column pairs instead of even grid tiling.
- Rounded, softly geometric controls; circular only for status dots, avatars, and donuts.

## Colors

A warm paper-and-ink palette with one ember accent, two muted washes for state, and a single charcoal plate for weight.

### Primary
- **Ember Clay** (#e05a35): The only accent. Primary buttons, active navigation text, chart lines and data marks, focus rings, the brand dot, and the eyebrow rule line. Reserved — see the One Ember Rule below.
- **Ember Deep** (#b33b1b): The hover/pressed partner to Ember Clay, and the text color for accent-on-wash states (active nav labels, drop-zone links).
- **Ember Wash** (#fbede7): The tinted ground for every accent state that must stay quiet — active nav rows, icon-button hover, drag-over on the drop zone.

### Secondary
- **Deep Sage** (#3e7566): The trust and health color. "Your data. Your space." shield notes, positive deltas, quality notes, and the live-session status dot.
- **Sage Wash** (#edf4f0): The ground beneath a success or quality message, and the leading color of a completion progress track.

### Tertiary
- **Muted Lavender** (#8c85b2): Neutral metadata with no valence — file-type icons, the third insight icon slot, and the second series in a two-part split bar.
- **Lavender Deep** (#736a91): Monospace text inside a lavender chip. Carries the `SAMPLE DATA` and column-type badges.
- **Lavender Wash** (#f2f1f7): The ground beneath that chip pair.

### Neutral
- **Graphite Ink** (#24272b): All primary text, the dark button variant, and toast backgrounds.
- **Quiet Grey** (#5d6268): Secondary text, captions, table headers, muted labels, and the resting color of icon buttons. Darkened from #72777e so every muted string clears 4.5:1 contrast on white.
- **Hairline** (#e7e9ec): Every 1px border and divider. The workhorse of the depth model.
- **Cool Paper** (#f7f8fa): The page canvas behind all content.
- **Pure Sheet** (#ffffff): Cards, the topbar, the sidebar, and dialogs — the raised reading surface.
- **Warm Card Stock** (#f1efe9): The inset companion card beside the hero plate, and the report preview bed.
- **Charcoal Vault** (#252a29): The cover-plate card only. Near-black, faintly green-shifted, carrying a 12% dot texture.

### Named Rules
**The One Ember Rule.** The accent occupies under 10% of any given screen. It marks the primary action, the active navigation item, the data marks, and the focus ring — and nothing else. Its rarity is what makes it read as emphasis.

**The Wash, Not The Fill Rule.** Accent and success states are carried by tinted washes (Ember Wash, Sage Wash), never by saturated fills. A large solid accent area is a bug, not a statement.

## Typography

**Display Font:** Georgia (with Times New Roman, serif)
**Body Font:** Segoe UI (with Arial, sans-serif)
**Label/Mono Font:** Consolas (with Courier New, monospace)

**Character:** Three voices with strict jobs. Georgia brings editorial warmth to the moments that should feel written rather than rendered — the hero headline, the companion card title, a report's title, a dialog's statement. Segoe UI carries everything the analyst reads while working, including data, which keeps dense tables legible. Consolas marks values the machine produced — counts, ratios, indices, hex-like metadata, version numbers — so generated facts are visually separated from authored prose.

### The Ramp
Every size in the workspace is a step on one ramp, held in `--fs-*` custom properties and multiplied by `--text-scale`. Nothing in `styles.css` declares a size that is not on this list, which is why moving the ramp moves the whole interface at once.

- **Reading steps** — 13, 14, 15, 16, 17, 18: micro-labels, table cells, controls, working text, base body. These are the steps the reader's own preference scales.
- **Display steps** — 20, 21, 22, 23, 24, 26, 27, 29, 30, 31, 32, 34, 35, 37, 40, 42, 48: card titles, section headings, statements, page titles, the hero plate. Responsive, and therefore more granular than the reading band.

The ramp was lifted in a single pass after review reported that the working text had to be zoomed to read it: base body 15px → 17px, table cells and controls 12px → 14px, micro-labels 11px → 13px, and the sidebar widened 236px → 256px to carry the larger labels. It is written down in full so that an off-ramp literal reads as a mistake rather than a judgement call.

### Hierarchy
- **Display** (400, Georgia): the hero plate headline at 40px (48px ≥1550px, 37px ≤760px), the companion card title at 27px, dialog statements at 35px, view intros and the report title at 32px. One per view, at most two. Tracking is written in em (-0.038em) so it holds as the size moves.
- **Headline** (500, `clamp(29px, 2.3vw, 37px)`, 1.2, -0.017em): the single page `<h1>` under the eyebrow, with a larger variant at `clamp(34px, 2.6vw, 42px)` for a reader who has asked for bigger text. Sans, because it sits above data rather than beside it.
- **Title** (550, 23px, -0.026em): section headings and card headers. 18px for `.section-heading h2`, 14–15px for in-card headers.
- **Body** (400, 17px, 1.55): base text. Supporting paragraphs step down to 15–16px; captions and card subtitles to 14px — never lower. Long-form intro copy is capped near 650px wide.
- **Label** (600, 14px, 0.5px tracking): eyebrows, navigation captions, and the report's section headings. Uppercase is written in the markup, never applied by CSS.
- **Mono** (400, 13px): badges, nav indices, insight numbers, axis labels, importance scores, error details, provenance stamps, and export file types.
- **Small text floor:** nothing renders below 13px. Short micro-labels — badges, table headers, axis numerals, nav indices — sit at 13px; anything resembling a sentence (card subtitles, sidebar notes, footer lines, option descriptions) sits at 14px or higher.

### The Reader's Own Scale
`.text-size` in the toolbar carries two states, **A** and **A+**, which set `--text-scale` to 1 or 1.14 on `<html>` and persist the choice in local storage. Because every reading step is `calc(Npx * var(--text-scale))`, one attribute lifts the entire interface rather than one paragraph of it. Any new size on the ramp inherits this behaviour for free.

### Named Rules
**The Serif Speaks, The Sans Works Rule.** Georgia is never used for a data value, a table cell, a form label, or navigation. If the text is a number to be compared or a control to be operated, it is sans or mono.

**The Machine Value Rule.** Any value computed rather than authored — a count, a quality score, a feature-importance percentage, a row index — is set in Consolas. Prose is never mono.

**The Scale Rule.** A size comes from the ramp or it does not ship. If a new step is genuinely needed, add it to the ramp first: inlining a one-off pixel value is how a scale quietly becomes a pile of numbers.

## Layout

A fixed left rail and a wide working field. The sidebar is 256px wide and pinned to the viewport (230px at ≤1200px, sliding off-canvas behind a menu button at ≤760px), and `.app-shell` offsets to match. It scrolls internally rather than clipping. The rail widened from 236px when the type ramp was lifted, because a 15px navigation label and a 14px workspace switcher need the room. The topbar is a 74px strip (61px at mobile) inside that offset field, holding breadcrumb left and status, search, text size, and help right.

Content sits in `<main>` with `max-width: 1620px`, page padding of 37px 42px (44px 55px ≥1550px, 28px 20px at mobile), and a comfortable vertical rhythm: 30px under the page heading, 22–27px between major bands, 20–24px between companion columns.

The signature spatial move is the **asymmetric pair**: a wide working column against a narrower companion — `1.6fr / 1fr` for the hero band, `1.65fr / 1fr` for charts and the lower band, `1.4fr / 1fr` for reports, and a fixed `300px / 1fr` for the model config. Uniform four-up grids exist only where the content is genuinely a set of peers (`.stats-grid`, 16px gaps).

Breakpoints are 1550px (padding and figure scale up), 1200px (rail narrows, companion columns compress, donut reflows), 1000px (all pairs collapse to single column, stats go 2-up, two-column column-list), 760px (rail off-canvas, controls grow to 44px minimum height, inputs to 16px to prevent iOS zoom), and 540px (single-column stats, tightened padding, stacked companion cards).

Print is a first-class target in two modes. From any page, `.sidebar`, `.topbar`, the primary action, the toolbar controls, filters, the pipeline rail, the text-size control, the footer, dialogs, and the toast are hidden, cards avoid breaking across pages, and the hero and companion plates keep their colors via `print-color-adjust: exact`. From **Reports** the mode is narrower still: everything except `.report-paper` is hidden and the sheet loses its bed, radius, and shadow, so the page prints as the document it is previewing rather than as a screenshot of the workspace around it. Page boxes carry an 18mm margin, and report sections, figures, tables, and list items avoid breaking internally.

The Reports page is also the one place the asymmetric pair holds a *sheet* rather than a working card: the document takes the wide column and a sticky action card takes the companion, so the page reads the way the deliverable will.

## Elevation & Depth

This system is **flat by default and layered by tone**. Depth is conveyed almost entirely by three things: the tonal step from Cool Paper (#f7f8fa) to Pure Sheet (#ffffff), a 1px Hairline (#e7e9ec) border on every raised container, and generous internal padding that gives each plane its own breathing room. There is no ambient shadow anywhere in the resting state — a screen of twelve cards casts nothing.

Shadows are rationed to objects that genuinely leave the page. A dialog is the clearest case; the report paper and the toast are next; the accent button earns a nearly invisible lift on hover. When one of these appears, it reads as a real layer precisely because nothing else has a shadow.

### Shadow Vocabulary
- **Accent lift** (`box-shadow: 0 3px 5px #ad422012`): Resting state of the primary button. Barely perceptible; it exists so the hover state has somewhere to go.
- **Accent lift, hover** (`box-shadow: 0 4px 10px #b3412025`): Primary button hover. The only shadow that responds to pointer state.
- **Control** (`box-shadow: 0 1px 4px #0000000c`): The selected segment in a segmented control. A whisper of lift, enough to read as pressed-in place.
- **Paper** (`box-shadow: 0 5px 20px #4f45300d`): The report preview sheet — the one object that is explicitly a sheet of paper on a desk.
- **Overlay** (`box-shadow: 0 30px 100px #12171625`): Dialogs. Deliberately far heavier than anything else, paired with a blurred `#171d26` backdrop at 35%.
- **Toast** (`box-shadow: 0 5px 20px #0002`): The transient status confirmation.
- **Drawer** (`box-shadow: 15px 0 50px #0001`): The off-canvas sidebar at ≤760px, cast to the right only.

### Named Rules
**The Flat-By-Default Rule.** Surfaces are flat at rest. If a new container needs to feel raised, step its tone or add the hairline border — do not reach for a shadow. Only overlays, paper, and the primary button's hover are permitted to cast.

**The Hairline Rule.** A 1px Hairline border is the separation primitive: every card, toolbar, input, table row, and divider uses it. A second border color or a heavier weight is not authorized.

## Shapes

Rounded and softly geometric, with the radius scaling to the size of the object. Small controls sit at 3–6px (badges 3px, chips and tags 4px, buttons/inputs/selects 6px), mid-size surfaces at 7–10px (nav rows and search rows 7px, toolbars and notes 8px, icon buttons 6px, upload plates 13px), and the larger reading surfaces at 10–17px (stat cards 10px, content cards 12px, the hero and companion plates 14px, dialogs 17px).

Borders are always 1px Hairline, never thicker and never colored except at focus. Circles are reserved for four things and nothing else: status dots, the avatar, the donut chart, and the model placeholder's orbit plate. Dashed borders appear only on acceptance affordances — the CSV drop zone (`1px dashed #c6c4bf`) and the empty model-art ring (`1px dashed #dbdce0`) — where the dash itself signals "this is where something lands."

## Components

### Buttons
- **Shape:** Gently rounded corners (6px), 1px border on every variant, 40px minimum height (44px at ≤760px), and a 9px icon-to-label gap.
- **Primary:** Ember Deep fill with white text (4.6:1 — the Ember Clay fill measured 3.7:1 and failed AA), `10px 15px` padding, and the faint accent lift shadow. Carries the icon in a 15px stroke. Used once per view — normally "Import dataset."
- **Hover / Focus:** Hover shifts to Ember Deep and deepens the lift, over a `0.18s` transition on background, color, border-color, and box-shadow. Focus is a 3px Ember Clay ring at 4px offset, on every interactive element in the system. Active presses translate down 1px.
- **Secondary:** Pure Sheet with a Hairline border and ink text; hover moves the border to `#bac0c7` and the background to `#fafafa`. This is the default `.button`.
- **Dark:** Graphite Ink fill with white text, hovering to `#40444b`. Used for a commitment action inside a light card.
- **Icon buttons:** 36px square (40px at mobile) with transparent ground; hover fills with Ember Wash and switches the glyph to Ember Deep. Every one carries an `aria-label`.

### Chips & Badges
- **Style:** Three flavored chips, all 3px radius and monospace. The sample badge is lavender wash with lavender ink (`#f2f1f7` on `#635b80`, 5.6:1 — the previous `#736a91` pairing measured 4.45:1 and was darkened); the type badge uses the same pair; the nav count badge is a neutral grey (`#eeeff1` on `#5d6268`) with a 20px minimum width and centered numerals.
- **Text:** Always uppercase, 13px, with 0.4–0.6px tracking. Never used for status — those are dots.

### Cards & Containers
- **Corner Style:** 12px for content cards, 10px for stat cards, 14px for the hero and companion plates.
- **Background:** Pure Sheet for working cards; Cool Paper for the canvas behind them; Warm Card Stock for the inset companion; Charcoal Vault for the single cover plate.
- **Shadow Strategy:** None. See Elevation & Depth.
- **Border:** 1px Hairline on every card.
- **Internal Padding:** 21px for content cards, `17px 19px 14px` for stat cards, 25px for insight cards, 29px 30px for the hero plate.
- **Behavior:** Cards never nest more than one deep. Sub-sections inside a card are separated by a phase: hairline top border, then 11–20px.

### Inputs & Fields
- **Style:** Pure Sheet ground, 1px Hairline border, 5–7px radius, 34px minimum height (40px at ≤760px, 18px font to defeat iOS zoom). Search fields ship borderless inside a bordered wrapper so the icon, input, and clear affordance read as one control.
- **Focus:** The wrapper border shifts to Ember Clay; the global 3px ring handles keyboard focus.
- **Error:** Inline errors are `#ac3c2d` at 12px and are empty-collapsed (`.inline-error:empty`) so no space is reserved when there is nothing to say. Block errors use a `#fff0ec` ground with a `#f1c7bd` border.

### Navigation
- **Sidebar rail:** 256px, Pure Sheet, 1px right hairline, 32px top padding, scrolling internally. The brand is a 28px wordmark whose trailing dot takes Ember Clay — fixed at 28px rather than on the reading ramp, because it is a logo lockup whose measured width has to fit the rail. Above the list sits a workspace switcher with a sage-on-sage-wash monogram tile, separated from the nav by a 35px/28px vertical gap.
- **Nav rows:** 15px label, `11px 13px` padding, 43px minimum height, 7px radius, `#646970` resting and `#f5f5f6` on hover. The active row takes Ember Wash with Ember Deep text at weight 600, and reveals a monospace index (01–06) that is otherwise at zero opacity — a small reward for the current section, not a permanent fixture.
- **Captions:** 14px uppercase, 0.5px tracking, `#6a6f76`, indented 13px to align with row labels rather than row edges.
- **Mobile:** at ≤760px the rail translates off-canvas and the topbar reveals a menu button; navigation rows grow to 44px and labels to 13px.

### Selects & Segmented Controls
- **Select:** Pure Sheet, hairline border, 5px radius, 34–40px height, 25px right padding to clear the native chevron. Options are capped at 190px wide in toolbars so a long column name cannot break the row.
- **Segmented control:** A 3px padded `#edeff1` trough with 5px-radius buttons inside. The pressed segment takes a white ground with the control shadow and ink text; unpressed segments stay transparent in Quiet Grey. At ≤540px the segments distribute evenly across the full width.

### Dialogs
- **Shape:** 17px radius, 29px padding, `min(510px, calc(100vw - 32px))` wide, capped to the viewport by `100dvh - 48px` with internal scroll. The heaviest shadow in the system over a 35% `#171d26` backdrop with a 5px blur. No border: at this elevation the shadow *is* the edge, and a hairline under it would be two separations doing one job.
- **Motion:** Opens with a 0.22s ease-out fade and a 9px rise from 0.98 scale. Fully suppressed under reduced motion.
- **Anatomy:** An uppercase eyebrow with a close button in the heading row, then a Georgia statement `<h2>` with an Ember Clay period, then a 12px supporting line at 1.8 line-height.
- **Signature dialog:** The import dialog pairs a dashed drop zone — which lifts to Ember Wash and an Ember Clay border on hover, drag, and focus-within — with an "OR EXPLORE A LITTLE" rule-and-label divider and a sample-data row. A shield footnote closes it.

### Signature Components
- **Hero cover plate (`.hero-card`):** The one Charcoal Vault surface per view. A 12% opacity dot grid at 7px pitch sits behind the content, and a large orbit graphic bleeds off the top-right corner, rotating in over 1.4s. A monospace kicker with a sage dot sits above a Georgia headline (40px, up to 48px) with a Warm Cream emphasis (`#e1d7a6`), a 14px description at 1.8 line-height, and a light action pill (`#f0f1e9` on `#33382e`). A monospace stamp is anchored bottom-right.
- **Stat cards (`.stat-card`):** A label row with a 14px icon at 13px, a 30px weight-550 value with tabular numerals, and a foot line pairing a percentage chip with a comparison phrase. A 59×28px sparkline sits top-right at 75% opacity, and the whole card is 10px radius on Pure Sheet with a hairline.
- **Insight cards (`.insight-card`):** A 34px rounded icon tile whose wash color rotates by position — Ember Wash, then Sage Wash, then a lavender wash — over a Georgia-free 20px sans title and a 14px body at 1.8 line-height, with a monospace index in the top-right. Minimum height 218px so a two-up grid stays even.

### Text Size
- **Shape:** A 3px-padded `#edeff1` trough holding two 33×31px buttons — the same construction as the segmented control, sitting next to the icon buttons it echoes.
- **State:** The pressed option takes a white ground with the control shadow; the resting one is transparent in Quiet Grey. `A+` is set at 17px against `A` at 13px, so the choice reads before the label does.
- **Effect:** Sets `--text-scale` on `<html>`, which every reading step multiplies, and remembers the choice in local storage. The group carries `role="group"`, each button an `aria-label` and an `aria-pressed`. Hidden at ≤540px, where the platform's own text sizing is the better control.
- **Why it exists:** Review reported that the working text had to be zoomed to be read. Raising the ramp fixed the default; this control means a reader who still wants more never has to reach for the browser.

### Pipeline Rail
- **Where:** The Overview, directly under the stat cards.
- **Shape:** One hairline-bounded band split into four equal steps by internal hairlines, 68px minimum row height, 2×2 at ≤1000px, single column at ≤540px.
- **Content:** Profile, Prepare, Model, Report — each a monospace index, a 14px label, a 13px detail, and a right-aligned monospace state. The state is read from the session: "Not run" and "Not tested" stay on screen until the step has actually happened, and the Model step then names the winner and its metric. A tick that means nothing is not decoration, it is a lie.
- **Behaviour:** Each step is a full-cell button that navigates; hover is a `#fafafa` ground with no lift.

### Code Exports
- **Shape:** A hairline-topped block that closes whichever card can hand over a pipeline, holding a 14px lead sentence and a wrapping row of buttons.
- **Buttons:** A file glyph, a label, and a monospace extension chip separated by a hairline (`.ext`) — "Python script .py", "Notebook .ipynb". Inside the sticky report card they stretch full width with `space-between`, matching the export buttons above them.
- **Rule:** The label names the artifact; the lead sentence says the code *re-runs* the steps rather than quoting the figures, which is the only honest reason to prefer it over the document.

### Report Document
- **Where:** The Reports page, in the wide column of the asymmetric pair, with a sticky action card as its companion above 1000px.
- **Shape:** `38px 40px` padding on a 2px radius, a white sheet on the Warm Card Stock bed carrying the Paper shadow — the one object in the system that is explicitly a page on a desk.
- **Anatomy:** Brand lockup with a right-aligned monospace `GENERATED LOCALLY` stamp; the file name as a monospace subject; the Georgia statement; a six-row provenance list; then sections opened by a 14px heading over a hairline — Key figures, What the data shows, Column coverage, and conditionally Model check and Cleaning pass; closing on Method and caveats and a monospace footer.
- **Discipline:** A section appears only when its numbers exist. Text describing a run that did not happen is a bug, not an empty state. Every figure is a value already on screen, because the page is a reading of the session rather than a second computation of it.

## Do's and Don'ts

### Do:
- **Do** separate surfaces with the 1px Hairline (#e7e9ec) border and a tonal step, and leave the resting state shadowless.
- **Do** keep the accent to under 10% of a screen — primary action, active nav, data marks, focus ring.
- **Do** use Ember Wash (#fbede7) or Sage Wash (#edf4f0) for any state large enough to be a fill.
- **Do** set Georgia only on statement headlines and card titles, and cap it at two per view.
- **Do** set every computed value — counts, scores, percentages, indices — in Consolas with `font-variant-numeric: tabular-nums` where it appears in a column.
- **Do** pair a wide working column with a narrower companion (`1.6fr / 1fr`) rather than tiling evenly.
- **Do** carry the 3px Ember Clay focus ring at 4px offset on every interactive element, and keep the skip link and reduced-motion block intact.
- **Do** keep controls at 40px minimum (44px at ≤760px) and inputs at 18px on mobile.
- **Do** take every size from the ramp and every hand-set tracking value in `em`, so the reader's text-size choice moves the whole interface and not part of it.
- **Do** show real state in the pipeline rail — "Not tested" is worth more than a decorative tick.

### Don't:
- **Don't** add a shadow to a resting card, toolbar, or table. The only sanctioned shadows are the seven in the vocabulary.
- **Don't** introduce a second accent hue. Sage and Lavender are semantic (health and neutral metadata), not decorative alternatives.
- **Don't** use Georgia for data values, form labels, table cells, or navigation — those are working text.
- **Don't** use a solid saturated fill for a state that a wash can carry.
- **Don't** turn a circle into a container. Circles are for status dots, the avatar, the donut, and the model orbit plate.
- **Don't** add a second border color or a heavier border weight; the hairline is the only separation primitive.
- **Don't** let a card nest more than one level deep.
- **Don't** print app chrome around the report: on Reports the sheet is the only thing that reaches the page.
- **Don't** put a section in the report for a step the reader has not run.
