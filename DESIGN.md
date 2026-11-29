---
name: eval-miner
description: The Daily Weather Report — a nightly dataset bulletin for an eval set mined from production LLM logs.
colors:
  chart-paper: "#f1f3ef"
  chart-paper-2: "#e4e8e2"
  isobar-ink: "#16233b"
  ink-muted: "#4f5b6d"
  hairline: "#c5ccc6"
  auto-blue: "#1f5fbf"
  human-purple: "#7a3e9d"
  pass-green: "#2e7d4f"
  fail-red: "#c8362f"
typography:
  masthead:
    fontFamily: "Source Sans 3, Source Sans Pro, system-ui, sans-serif"
    fontSize: "1.55rem"
    fontWeight: 800
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  section:
    fontFamily: "Source Sans 3, Source Sans Pro, system-ui, sans-serif"
    fontSize: "1.2rem"
    fontWeight: 700
    lineHeight: 1.3
  figure:
    fontFamily: "Source Sans 3, Source Sans Pro, system-ui, sans-serif"
    fontSize: "1.35rem"
    fontWeight: 600
    lineHeight: 1.2
  body:
    fontFamily: "Source Sans 3, Source Sans Pro, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Source Sans 3, Source Sans Pro, system-ui, sans-serif"
    fontSize: "0.78rem"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "0.05em"
rounded:
  none: "0px"
spacing:
  xs: "0.3rem"
  sm: "0.6rem"
  md: "1.1rem"
  lg: "1.6rem"
components:
  button-primary:
    backgroundColor: "{colors.isobar-ink}"
    textColor: "{colors.chart-paper}"
    rounded: "{rounded.none}"
  button-secondary:
    backgroundColor: "{colors.chart-paper}"
    textColor: "{colors.isobar-ink}"
    rounded: "{rounded.none}"
  synoptic-figure:
    textColor: "{colors.isobar-ink}"
    typography: "{typography.figure}"
  synoptic-label:
    textColor: "{colors.ink-muted}"
    typography: "{typography.label}"
---

# Design System: eval-miner

## Overview

**The Daily Weather Report.** Each nightly run is a bulletin for the dataset: tonight's observations, the conditions they produced, and a front drawn wherever quality changed. The world borrows from mid-century meteorological bulletins and synoptic charts: cool chart paper, navy isobar ink, hairline rules, figures set in tabular columns. It lends only type, palette, density and one signature move; the shell, tabs, inputs and tables stay standard Streamlit so an ML engineer knows where everything is before noticing the world.

Built in Streamlit + Altair (`eval_miner/dashboard.py`, theme in `.streamlit/config.toml`). The API review page (`eval_miner/review.html`) uses the same palette.

## Colors

Restrained strategy: neutrals tinted from the chart paper and ink, with each saturated colour reserved for exactly one job.

### Neutral
- **Chart paper** `#f1f3ef`: the page ground. Cool, never cream.
- **Chart paper 2** `#e4e8e2`: secondary surfaces (inputs, code, Streamlit's secondary background).
- **Isobar ink** `#16233b`: text, rules under the masthead and synoptic row, bars and lines that are not state, primary buttons.
- **Ink muted** `#4f5b6d`: labels, axis text, notes (≥ 4.5:1 on chart paper).
- **Hairline** `#c5ccc6`: grid lines and table rules.

### Named Rules
- **One colour, one job.** Blue `#1f5fbf` = machine-labeled (auto-accepted), and the cold-front glyph. Purple `#7a3e9d` = human-reviewed. Green `#2e7d4f` = pass. Red `#c8362f` = fail, regression, a group that dropped. Never use them for decoration or a fifth meaning.
- **Colour never carries meaning alone.** PASS/FAIL are words, groups that dropped are named in the legend and tooltip, fronts are named in the legend.
- **Sequential = one hue.** Coverage uses a paper-to-ink ramp: `#dde3e8 #b7c4d1 #8ca1b6 #5f7f9c #38597b #16233b`.

## Typography

One workhorse family, Source Sans 3 (Streamlit's own), with `font-variant-numeric: tabular-nums` everywhere so figures line up like a bulletin's columns. Rank comes from weight and case, not big size jumps.

### Hierarchy
- **Masthead** 1.55rem / 800, the product name; beside it the bulletin title in 1.05rem / 600 uppercase with 0.06em tracking.
- **Section** 1.2rem / 700. Always smaller than the masthead name.
- **Figure** 1.35rem / 600: synoptic table values.
- **Body** 1rem / 400, 1.5 leading, lede capped at 72ch.
- **Label** 0.78rem / 700 uppercase, 0.05em tracking: synoptic table headers only.

## Layout

Max width 1240px. Masthead, then the synoptic row, then standard tabs. Overview splits 3:2 (growth chart beside the eval-run chart), then 1:1 (cases per category beside coverage). On narrow screens Streamlit stacks the columns and the synoptic table scrolls horizontally inside `.syn-wrap`; the page itself never scrolls sideways.

## Elevation & Depth

Flat. No shadows anywhere; separation is a 1px hairline or a 2px ink rule (under the masthead), as on a printed bulletin.

## Shapes

Square corners throughout (`baseRadius = "none"` in the Streamlit theme; `border-radius: 0` on the API page).

## Components

### Buttons
Standard Streamlit buttons. Primary (Approve) is ink on paper-inverted; secondary (Reject, Save) is ink outline on paper. Disabled until the reviewer has entered a name.

### Synoptic table
The bulletin row under the masthead: uppercase muted labels over tabular figures, hairline under the labels, ink rule under the figures, no cell borders. State figures take their job colour (machine-labeled blue, human-reviewed purple, a negative eval change red with a true minus sign).

### Fronts (signature)
On the eval-run chart, pass rate per run in ink. Where consecutive runs on the same dataset moved by more than the regression threshold (5 points), the segment carries front glyphs: blue triangles (cold front) where quality fell, red semicircles (warm front) where it rose. Fronts appear only at real change points, and the legend lists only fronts present.

### Review card
Bordered container per queued case, least confident first: prompt and logged response on the left; on the right the verdict as a word, rubric, must / must-not assertions as code chips, the vote table, and the closest kept cases.

## Do's and Don'ts

- Do keep the paper cool; drift toward cream breaks the world.
- Do put every number on screen from the store, manifests, runs or history: no invented figures.
- Don't add KPI cards, sparklines or big-number tiles; the synoptic row is the summary.
- Don't use the state colours for decoration or chart series that are not that state.
- Don't draw a front anywhere quality did not change.
