/* DataPilot Studio — client renderer.
 *
 * Renders the workspace against the local Studio API. No build step and no
 * dependencies: the server sends `script-src 'self'`, so this is a plain
 * classic script loaded deferred, and every handler is bound in code rather
 * than inline.
 *
 * Server contracts it renders (see studio/analysis.py):
 *   GET  /api/demo            -> profile of the synthetic retail sample
 *   POST /api/analyze   {csv?, name?, group?, metric?, segment?} -> profile
 *   POST /api/models    {csv?, name?, target, task}              -> comparison
 *   POST /api/preprocess {csv?, name?, duplicates?, missing?, outliers?, scale?} -> before/after report
 *   POST /api/export     {csv?, name?, scope, format, ...same options, target?, task?} -> source text
 */
'use strict';

/* ------------------------------------------------------------------ icons */

const ICONS = {
  overview: '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>',
  database: '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  sparkles: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z"/>',
  models: '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M8 7.5l3 8M16 7.5l-3 8"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
  ask: '<path d="M4 4h16v11H9l-5 4z"/><path d="M8 8h8M8 11.4h5"/>',
  report: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/>',
  shield: '<path d="M12 3l7 3v5.5c0 4.2-2.9 7.6-7 9-4.1-1.4-7-4.8-7-9V6z"/><path d="M9.2 12.2l2 2 3.6-3.9"/>',
  'arrow-up': '<path d="M12 19V5M6 11l6-6 6 6"/>',
  'arrow-right': '<path d="M5 12h14M13 6l6 6-6 6"/>',
  'arrow-down': '<path d="M12 5v14M6 13l6 6 6-6"/>',
  github: '<path d="M9 19c-4 1.5-4-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1-.3-3.4 1.3a11.6 11.6 0 0 0-6 0C7.3 3.2 6.3 3.5 6.3 3.5a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4.9 9.9c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V19"/>',
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M20.5 20.5L16.6 16.6"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 1 1 3.3 2.4c-.7.3-1.2 1-1.2 1.8v.3"/><path d="M12 17.2v.01"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
  refresh: '<path d="M20.5 11a8.5 8.5 0 1 0-1.8 5.3"/><path d="M20.5 5v6h-6"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
  chart: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
  chevrons: '<path d="M8 9.5l4-4 4 4M8 14.5l4 4 4-4"/>',
  table: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 10v10M15 10v10"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4"/><path d="M12 17.2v.01"/>',
  check: '<path d="M5 13l4 4 10-10"/>',
  download: '<path d="M12 4v12M7 11l5 5 5-5M4 20h16"/>',
  printer: '<path d="M7 9V3h10v6"/><rect x="4" y="9" width="16" height="8" rx="2"/><path d="M7 17h10v4H7z"/>',
  play: '<path d="M8 5l11 7-11 7z"/>',
  filter: '<path d="M3 5h18l-7 8.2V19l-4-2.2v-3.6z"/>',
  columns: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16M15 4v16"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 7.8v.01"/>',
  'trend-up': '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
  'trend-down': '<path d="M3 7l6 6 4-4 8 8"/><path d="M15 17h6v-6"/>',
  scale: '<path d="M12 3v18M7 7l-4 8h8zM17 7l-4 8h8z"/><path d="M4 7h16"/>',
  layers: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
  sliders: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/><path d="M1 14h6M9 8h6M17 16h6"/>',
  broom: '<path d="M19 3l-7 7"/><path d="M11 6.5L4.5 9 3 15l6 6 6-1.5L17.5 13z"/><path d="M9 15l-3 3"/>'
};

function icon(name) {
  const body = ICONS[name] || ICONS.info;
  return '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">' + body + '</svg>';
}

function hydrateIcons(root) {
  $$('[data-icon]', root || document).forEach((el) => {
    el.innerHTML = icon(el.dataset.icon);
  });
}

/* ---------------------------------------------------------------- helpers */

const $ = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
/** Every interpolated value passes through here: column names come from user CSVs. */
const esc = (value) => String(value == null ? '' : value).replace(/[&<>"']/g, (c) => ESCAPES[c]);

const int = (n) => new Intl.NumberFormat().format(Math.round(Number(n) || 0));

function measure(n) {
  const value = Number(n);
  if (!isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 1e9) return (value / 1e9).toFixed(2) + 'B';
  if (abs >= 1e6) return (value / 1e6).toFixed(2) + 'M';
  if (abs >= 1e4) return (value / 1e3).toFixed(1) + 'k';
  if (abs >= 1) return new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(value);
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value);
}

const signed = (n) => (Number(n) >= 0 ? '+' : '') + Number(n).toFixed(1);
const titleCase = (value) => String(value || '').replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());

/** Chart marks may use the documented ramps (accent / sage / lavender) to separate series. */
const SERIES = ['#e05a35', '#3e7566', '#8c85b2', '#b33b1b', '#6cb19e', '#7d75a8', '#efa895', '#a1a7b0'];

let lastRenderedPage = null;

const PAGE_META = {
  overview: {
    crumb: 'Overview',
    title: 'A little clarity.<br class="mobile-break"> A lot of possibility<span class="accent">.</span>',
    description: 'From raw numbers to your next big idea. Let&rsquo;s connect the dots.'
  },
  explorer: {
    crumb: 'Data explorer',
    title: 'Every column,<br class="mobile-break"> in the open<span class="accent">.</span>',
    description: 'Types, coverage, and relationships — before anyone writes a model.'
  },
  insights: {
    crumb: 'Discoveries',
    title: 'What your data<br class="mobile-break"> is telling you<span class="accent">.</span>',
    description: 'Generated by transparent statistical rules, not a language model.'
  },
  preprocess: {
    crumb: 'Preprocess',
    title: 'A clean copy,<br class="mobile-break"> on your terms<span class="accent">.</span>',
    description: 'Choose a cleaning pass, see every change it makes, and take the result with you.'
  },
  models: {
    crumb: 'Model lab',
    title: 'Test your assumptions<br class="mobile-break"> honestly<span class="accent">.</span>',
    description: 'Every candidate is judged against a naive baseline on held-out rows.'
  },
  predict: {
    crumb: 'Prediction',
    title: 'Ask the model<br class="mobile-break"> a what-if<span class="accent">.</span>',
    description: 'One row, only the columns that matter, and the answer the trained pipeline gives.'
  },
  ask: {
    crumb: 'Ask',
    title: 'Ask the data,<br class="mobile-break"> in plain words<span class="accent">.</span>',
    description: 'A language model writes the pandas. This machine runs it, and you can read every line.'
  },
  reports: {
    crumb: 'Reports',
    title: 'Take the reading<br class="mobile-break"> with you<span class="accent">.</span>',
    description: 'Print the current view, or export the table behind it.'
  }
};

const state = {
  csv: null,
  name: null,
  profile: null,
  model: null,
  modelBusy: false,
  page: 'overview',
  query: '',
  typeFilter: 'all',
  previewPage: 1,
  preprocess: null,
  preprocessBusy: false,
  preprocessOptions: null,
  preprocessDuplicates: true,
  preprocessMissing: 'flag',
  preprocessOutliers: 'keep',
  preprocessScale: false,
  exportBusy: false,
  textSize: 'default',
  ask: [],
  askBusy: false,
  askDraft: '',
  llm: null,
  llmChecked: false,
  loadToken: 0
};

/* -------------------------------------------------------------------- api */

async function api(path, body) {
  const options = { headers: {} };
  if (body) {
    options.method = 'POST';
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (err) {
    payload = null;
  }
  if (!response.ok) {
    const message = payload && payload.error ? payload.error : 'The request could not be completed.';
    throw new Error(message);
  }
  return payload;
}

/* ----------------------------------------------------------------- charts */

/** Inline SVG sparkline sized to the stat card's fixed 59x28 slot. */
function sparkline(values) {
  const points = (values || []).slice(-24).map((v) => Number(v.value));
  if (points.length < 2) return '';
  const max = Math.max.apply(null, points);
  const min = Math.min.apply(null, points);
  const span = max - min || 1;
  const step = 59 / (points.length - 1);
  const path = points
    .map((v, i) => (i ? 'L' : 'M') + (i * step).toFixed(1) + ',' + (26 - ((v - min) / span) * 22).toFixed(1))
    .join(' ');
  return '<svg class="sparkline" viewBox="0 0 59 28" preserveAspectRatio="none" aria-hidden="true"><path d="' +
    path + '" fill="none" stroke="#e05a35" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
}

/** Trend/histogram line chart. Width is measured so strokes and dots never distort. */
function lineChart(series) {
  const values = (series || []).map((d) => Number(d.value));
  if (values.length < 2) {
    return '<div class="chart-empty">Not enough periods to draw a trend.</div>';
  }
  const width = Math.max(320, Math.round($('#chart-slot') ? $('#chart-slot').clientWidth : 640) || 640);
  const height = 205;
  const padL = 58;
  const padB = 30;
  const padT = 14;
  const max = Math.max.apply(null, values);
  const min = Math.min.apply(null, values, 0);
  const span = max - min || 1;
  const x = (i) => padL + (i * (width - padL - 10)) / (values.length - 1);
  const y = (v) => padT + (1 - (v - min) / span) * (height - padT - padB);

  const line = values.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1)).join(' ');
  const area = line + ' L' + x(values.length - 1).toFixed(1) + ',' + (height - padB) + ' L' + padL + ',' + (height - padB) + ' Z';

  const ticks = [max, min + span / 2, min].map((v) =>
    '<text class="chart-axis" x="' + (padL - 8) + '" y="' + (y(v) + 3).toFixed(1) + '" text-anchor="end">' + esc(measure(v)) + '</text>'
  ).join('');

  const labels = [0, Math.floor((values.length - 1) / 2), values.length - 1];
  const axis = labels.map((i, k) =>
    '<text class="chart-axis" x="' + x(i).toFixed(1) + '" y="' + (height - 8) + '" text-anchor="' +
    (k === 0 ? 'start' : k === labels.length - 1 ? 'end' : 'middle') + '">' + esc((series[i] && series[i].label) || '') + '</text>'
  ).join('');

  const dots = values.map((v, i) =>
    '<circle class="chart-dot" cx="' + x(i).toFixed(1) + '" cy="' + y(v).toFixed(1) + '" r="2.6"><title>' +
    esc((series[i] && series[i].label) || '') + ': ' + esc(measure(v)) + '</title></circle>'
  ).join('');

  return '<svg class="line-chart" viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="Trend across ' +
    values.length + ' periods">' +
    '<defs><linearGradient id="area-fill" x1="0" y1="0" x2="0" y2="1">' +
    '<stop offset="0%" stop-color="#e05a35" stop-opacity="0.20"/><stop offset="100%" stop-color="#e05a35" stop-opacity="0"/>' +
    '</linearGradient></defs>' +
    ticks + '<path class="chart-area" d="' + area + '" fill="url(#area-fill)"/>' +
    '<path class="chart-line" d="' + line + '"/>' + dots + axis + '</svg>';
}

/** Donut over the segment breakdown. Radius 64 on a 160 viewBox. */
function donut(breakdown) {
  const rows = (breakdown || []).slice(0, 8);
  if (!rows.length) return '<div class="chart-empty">No categorical column to break down.</div>';
  const total = rows.reduce((sum, r) => sum + Math.max(0, Number(r.value)), 0) || 1;
  const circumference = 2 * Math.PI * 64;
  let offset = 0;
  const arcs = rows.map((row, i) => {
    const share = Math.max(0, Number(row.value)) / total;
    const length = share * circumference;
    const circle = '<circle cx="80" cy="80" r="64" fill="none" stroke="' + SERIES[i % SERIES.length] +
      '" stroke-width="17" stroke-dasharray="' + length.toFixed(2) + ' ' + (circumference - length).toFixed(2) +
      '" stroke-dashoffset="' + (-offset).toFixed(2) + '"><title>' + esc(row.label) + ': ' + (share * 100).toFixed(1) + '%</title></circle>';
    offset += length;
    return circle;
  }).join('');

  const legend = rows.map((row, i) =>
    '<div class="donut-legend-row"><span class="legend-dot" style="background:' + SERIES[i % SERIES.length] + '"></span>' +
    '<span class="legend-name">' + esc(titleCase(row.label)) + '</span>' +
    '<strong>' + ((Math.max(0, Number(row.value)) / total) * 100).toFixed(1) + '%</strong></div>'
  ).join('');

  const lead = rows[0];
  return '<div class="donut-layout"><svg class="donut" viewBox="0 0 160 160" role="img" aria-label="Share by segment">' +
    '<circle cx="80" cy="80" r="64" fill="none" stroke="#eef0f2" stroke-width="17"/>' + arcs +
    '<g class="donut-text"><text class="donut-center-number" x="80" y="78" text-anchor="middle">' +
    ((Math.max(0, Number(lead.value)) / total) * 100).toFixed(0) + '%</text>' +
    '<text class="donut-center-label" x="80" y="94" text-anchor="middle">' + esc(titleCase(lead.label)).slice(0, 14) + '</text></g>' +
    '</svg><div class="donut-legend">' + legend + '</div></div>';
}

/* ------------------------------------------------------------------ pages */

function statCard(label, value, foot, series, iconName) {
  return '<div class="stat-card">' +
    '<div class="stat-label"><span>' + esc(label) + '</span>' + icon(iconName || 'info') + '</div>' +
    '<div class="stat-value">' + esc(value) + '</div>' +
    '<div class="stat-foot">' + foot + '</div>' + sparkline(series) + '</div>';
}

function chip(text, kind) {
  return '<span class="' + (kind === 'positive' ? 'positive' : 'neutral') + '">' + esc(text) + '</span>';
}

function overviewPage(p) {
  const lead = (p.insights || [])[0];
  const rest = (p.insights || []).slice(1);

  const hero = lead
    ? '<div class="hero-card"><div class="hero-kicker"><span class="small-dot"></span>' +
      esc(p.name || 'Dataset') + ' · ' + int(p.rows) + ' ROWS</div>' +
      '<h2>' + esc(lead.title) + '</h2><p>' + esc(lead.body) + '</p>' +
      '<div class="hero-bottom"><button class="text-link" data-goto="insights">Follow the evidence ' + icon('arrow-right') + '</button>' +
      '<span>' + esc(String(lead.tag || 'DISCOVERY').toUpperCase()) + '</span></div>' +
      '<span class="hero-stamp">' + esc(String(p.metric || 'DATASET').toUpperCase()) + '</span></div>'
    : '<div class="hero-card"><div class="hero-kicker"><span class="small-dot"></span>' +
      esc(titleCase(p.name || 'Dataset')) + '</div><h2>Nothing stood out<span class="accent">.</span></h2>' +
      '<p>No quality problems, trends, or strong relationships were detected by the profiling rules.</p></div>';

  const qualityBits = [];
  if (p.missing) qualityBits.push(int(p.missing) + ' missing cells');
  if (p.duplicates) qualityBits.push(int(p.duplicates) + ' duplicate rows');
  const companion = '<div class="daily-card"><div class="daily-top"><span>DATA QUALITY</span>' + icon('shield') + '</div>' +
    '<h3>' + (qualityBits.length ? esc(qualityBits.join(' · ')) : 'Clean as a whistle') + '</h3>' +
    '<p>' + esc(p.completeness.toFixed(1)) + '% of cells are populated across ' + int(p.columnCount) +
    ' columns. ' + (p.missing ? 'Review the cause before imputing.' : 'No missing values were detected.') + '</p>' +
    '<div class="daily-bottom"><button class="text-link" data-goto="explorer">Inspect columns ' + icon('arrow-right') + '</button>' +
    '<span>' + esc(p.duplicates ? int(p.duplicates) + ' duplicate rows' : 'No duplicate rows') + '</span></div></div>';

  const trendFoot = p.trend == null
    ? '<span class="neutral">No period set</span> latest vs. previous'
    : chip(signed(p.trend) + '%', p.trend >= 0 ? 'positive' : 'neutral') + ' latest vs. previous period';

  const stats = '<div class="stats-grid">' +
    statCard('Rows', int(p.rows), p.sourceRows !== p.rows ? chip('filtered from ' + int(p.sourceRows), 'neutral') + ' of source' : chip('all rows', 'positive') + ' in source', p.series, 'table') +
    statCard('Columns', int(p.columnCount), int(p.numeric.length) + ' numeric · ' + int(p.categories.length) + ' categorical', null, 'columns') +
    statCard('Completeness', p.completeness.toFixed(1) + '%', (p.missing ? chip(int(p.missing) + ' missing', 'neutral') : chip('complete', 'positive')) + ' cells', null, 'check') +
    statCard(String(p.metric ? titleCase(p.metric) : 'Rows').slice(0, 18), p.total != null ? measure(p.total) : int(p.rows), trendFoot, p.series, 'chart') +
    '</div>';

  const chartTitle = p.dateColumn ? titleCase(p.metric) + ' by month' : titleCase(p.metric) + ' distribution';
  const chart = '<div class="chart-grid">' +
    '<div class="card"><div class="card-top"><div><h3>' + esc(chartTitle) + '</h3>' +
    '<p class="card-subtitle">' + esc(p.dateColumn ? 'Summed by calendar month across ' + p.range : 'Counted in equal-width bins') + '</p></div>' +
    '<div class="chart-legend"><span class="legend-dot"></span>' + esc(titleCase(p.metric || 'value')) + '</div></div>' +
    '<div id="chart-slot">' + lineChart(p.series) + '</div>' +
    '<p class="chart-caption">' + icon('info') + esc(p.dateColumn
      ? 'Monthly totals. Partial months and seasonality can affect the shape.'
      : 'Distribution of ' + (p.metric || 'the first numeric column') + '. Long tails usually mean outliers.') + '</p></div>' +
    '<div class="card"><div class="card-top"><div><h3>Share by ' + esc(titleCase(p.group || 'category')) + '</h3>' +
    '<p class="card-subtitle">' + esc(p.breakdown.length) + ' segments, largest first</p></div></div>' +
    donut(p.breakdown) + '</div></div>';

  const insightList = rest.length
    ? '<div class="insight-grid">' + rest.map(insightCard).join('') + '</div>'
    : '<div class="card"><p class="card-subtitle">No further discoveries were generated for this dataset.</p></div>';

  return hero_grid(hero, companion) + stats + pipelineRail(p) + chart +
    '<div class="section-heading"><div><h2>Discoveries</h2>' +
    '<p>Calculated from the data in front of you &mdash; no model involved.</p></div>' +
    '<button class="text-link" data-goto="insights">All discoveries ' + icon('arrow-right') + '</button></div>' + insightList;
}

/** The hero band is an asymmetric pair: wide reading column, narrow companion. */
function hero_grid(hero, companion) {
  return '<div class="hero-grid">' + hero + companion + '</div>';
}

/**
 * The four stages of an analysis, with the truth about where this dataset has
 * got to. Every state reads from real session state, so "not tested" means not
 * tested rather than tidy placeholder copy.
 */
function pipelineRail(p) {
  const prepared = state.preprocess;
  const modelled = state.model;
  const step = (index, title, detail, stateLabel, done, page) =>
    '<li><button class="pipeline-step" data-goto="' + page + '">' +
    '<span class="pipeline-index">' + index + '</span>' +
    '<span class="pipeline-copy"><strong>' + esc(title) + '</strong><small>' + esc(detail) + '</small></span>' +
    '<span class="pipeline-state' + (done ? '' : ' todo') + '">' + esc(stateLabel) + '</span></button></li>';
  const winner = modelled ? modelled.results[0] : null;
  return '<ol class="pipeline-rail">' +
    step('01', 'Profile', int(p.rows) + ' rows · ' + int(p.columnCount) + ' columns', 'Ready', true, 'overview') +
    step('02', 'Prepare', prepared ? int(prepared.after.rows) + ' rows after the pass' : 'Duplicates, gaps, outliers',
      prepared ? 'Done' : 'Not run', !!prepared, 'preprocess') +
    step('03', 'Model', winner ? winner.name + ' · ' + modelled.metric + ' ' + winner.score.toFixed(3)
      : 'A shortlist against a baseline', modelled ? 'Done' : 'Not tested', !!modelled, 'models') +
    step('04', 'Report', 'Print it, or take the code with it', 'Ready', true, 'reports') +
    '</ol>';
}

function insightCard(item, index) {
  return '<div class="insight-card"><div class="insight-card-top">' +
    '<span class="insight-icon">' + icon(ITEM_ICONS[item.kind] || 'sparkles') + '</span>' +
    '<span class="insight-number">' + String((index || 0) + 1).padStart(2, '0') + '</span></div>' +
    '<h3>' + esc(item.title) + '</h3><p>' + esc(item.body) + '</p>' +
    '<span class="tag">' + esc(item.tag) + '</span></div>';
}

const ITEM_ICONS = {
  opportunity: 'chart',
  trend: 'trend-up',
  quality: 'alert',
  relationship: 'models'
};

function explorerPage(p) {
  const query = state.query.trim().toLowerCase();
  const typeFilter = state.typeFilter;
  const columns = (p.columns || []).filter((c) => {
    const matchQuery = !query || String(c.name).toLowerCase().indexOf(query) !== -1;
    const matchType = typeFilter === 'all' || c.type === typeFilter;
    return matchQuery && matchType;
  });

  const cards = columns.length
    ? columns.map((c) => {
        const share = p.rows ? (c.missing / p.rows) * 100 : 0;
        return '<div class="card column-card"><h3><span>' + esc(c.name) + '</span>' +
          '<span class="type-badge">' + esc(c.type.toUpperCase()) + '</span></h3>' +
          '<p>' + int(c.unique) + ' distinct ' + (c.unique === 1 ? 'value' : 'values') +
          (c.mean != null ? ' · mean ' + esc(measure(c.mean)) : '') + '</p>' +
          '<p>' + (c.missing ? esc(int(c.missing)) + ' missing (' + share.toFixed(1) + '%)' : 'No missing values') + '</p>' +
          '<div class="missing-bar" title="' + share.toFixed(1) + '% missing"><span style="width:' +
          Math.min(100, Math.max(share, c.missing ? 2 : 0)).toFixed(1) + '%"></span></div></div>';
      }).join('')
    : '<div class="empty-state">No columns match this filter.</div>';

  const corr = p.correlation || { columns: [], values: [] };
  let heatmap = '<div class="chart-empty">At least two numeric columns are needed for a correlation matrix.</div>';
  if (corr.columns.length >= 2) {
    const head = '<div class="heat-cell" style="background:transparent"></div>' +
      corr.columns.map((name) => '<div class="heat-label" title="' + esc(name) + '">' + esc(name) + '</div>').join('');
    const body = corr.values.map((row, i) =>
      '<div class="heat-row-label" title="' + esc(corr.columns[i]) + '">' + esc(corr.columns[i]) + '</div>' +
      row.map((value, j) => {
        const v = Number(value) || 0;
        const alpha = Math.min(0.9, Math.abs(v) * 0.9).toFixed(2);
        const tone = v >= 0 ? '224,90,53' : '140,133,178';
        return '<div class="heat-cell" style="background:rgba(' + tone + ',' + alpha + ')" title="' +
          esc(corr.columns[i]) + ' × ' + esc(corr.columns[j]) + ' = ' + v.toFixed(2) + '">' +
          v.toFixed(2) + '</div>';
      }).join('')
    ).join('');
    heatmap = '<div class="heatmap" style="grid-template-columns:90px repeat(' + corr.columns.length + ',minmax(44px,1fr))">' +
      head + body + '</div>' +
      '<p class="chart-caption">' + icon('info') + 'Correlation describes association, not causation. Values near &plusmn;1 warrant a leakage check before modeling.</p>';
  }

  const preview = p.preview || [];
  const perPage = 25;
  const totalPages = Math.max(1, Math.ceil(preview.length / perPage));
  state.previewPage = Math.max(1, Math.min(state.previewPage, totalPages));
  const start = (state.previewPage - 1) * perPage;
  const shown = preview.slice(start, start + perPage);
  const headers = (p.columns || []).map((c) => '<th>' + esc(c.name) + '</th>').join('');
  const rows = shown.map((row) =>
    '<tr>' + (p.columns || []).map((c) => {
      const value = row[c.name];
      return '<td>' + (value == null ? '<span style="color:#a1a7b0">null</span>' : esc(value)) + '</td>';
    }).join('') + '</tr>'
  ).join('');

  return '<div class="view-intro"><h2>Data explorer</h2>' +
    '<p>First ' + int(preview.length) + ' of ' + int(p.rows) + ' rows, with per-column coverage.</p></div>' +
    '<div class="data-tools"><label class="field-search">' + icon('search') +
    '<input type="search" id="column-search" placeholder="Find a column&hellip;" aria-label="Find a column" value="' + esc(state.query) + '"></label>' +
    '<div class="segmented" role="group" aria-label="Filter columns by type">' +
    ['all', 'number', 'text', 'date'].map((type) =>
      '<button data-type="' + type + '" aria-pressed="' + (state.typeFilter === type) + '">' +
      esc(type === 'all' ? 'All' : type === 'number' ? 'Numeric' : type === 'text' ? 'Text' : 'Date') + '</button>').join('') +
    '</div></div>' +
    '<div class="section-heading"><div><h2>Columns</h2><p>' + int(columns.length) + ' of ' + int(p.columnCount) + ' shown</p></div></div>' +
    '<div class="column-list">' + cards + '</div>' +
    '<div class="section-heading"><div><h2>Relationships</h2>' +
    '<p>Pearson correlation across the first ' + int(corr.columns.length) + ' numeric columns.</p></div></div>' +
    '<div class="card">' + heatmap + '</div>' +
    '<div class="section-heading"><div><h2>Rows</h2><p>Scroll sideways for wide datasets.</p></div></div>' +
    '<div class="card"><div class="table-container" tabindex="0" role="region" aria-label="Data preview">' +
    '<table class="mini-table"><thead><tr>' + headers + '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
    '<div class="pagination"><span>Showing ' + (preview.length ? start + 1 : 0) + '–' + (start + shown.length) + ' of ' + int(preview.length) + '</span>' +
    '<div><button class="button" id="prev-page"' + (state.previewPage <= 1 ? ' disabled' : '') + '>Previous</button>' +
    '<span>Page ' + state.previewPage + ' / ' + totalPages + '</span>' +
    '<button class="button" id="next-page"' + (state.previewPage >= totalPages ? ' disabled' : '') + '>Next</button></div></div></div>';
}

function discoveriesPage(p) {
  const list = p.insights || [];
  return '<div class="view-intro"><h2>Discoveries</h2>' +
    '<p>' + int(list.length) + ' observations from deterministic rules over your ' + int(p.rows) + ' rows.</p></div>' +
    (list.length ? '<div class="insight-grid">' + list.map(insightCard).join('') + '</div>'
      : '<div class="empty-state">No discoveries were generated for this dataset.</div>') +
    '<p class="method-note">Discoveries come from transparent statistical rules &mdash; missing-cell counts, duplicate detection, ' +
    'period-over-period change, segment share, and the strongest Pearson correlation. No language model is involved and no ' +
    'claim is made about causation.</p>';
}

function modelsPage(p) {
  const candidates = (p.columns || []).filter((c) => c.type !== 'date');
  const options = candidates.map((c) => '<option value="' + esc(c.name) + '">' + esc(c.name) + '</option>').join('');

  const config = '<div class="card model-config"><h3>Comparison setup</h3>' +
    '<p>Pick what you want to predict. Everything else that carries signal becomes a feature.</p>' +
    '<label for="target-select">Target column</label>' +
    '<select id="target-select">' + options + '</select>' +
    '<label for="task-select">Task</label>' +
    '<select id="task-select"><option value="auto">Detect automatically</option>' +
    '<option value="classification">Classification</option><option value="regression">Regression</option></select>' +
    '<button class="button primary" id="run-model">' + icon('play') + 'Run comparison</button>' +
    '<p class="card-subtitle">Runs on a fixed 75/25 split, on at most 10,000 labeled rows, on this machine.</p></div>';

  let body;
  if (!state.model) {
    body = '<div class="card"><div class="model-placeholder"><div class="model-placeholder-art">' + icon('models') + '</div>' +
      '<h3>Nothing tested yet<span class="accent">.</span></h3>' +
      '<p>Choose a target and run the comparison. You will get a shortlist of algorithms scored against a naive baseline, and the features each result leaned on.</p>' +
      '</div></div>';
  } else {
    const m = state.model;
    const winner = m.results[0];
    const rows = m.results.map((r, i) =>
      '<div class="model-row"><span>' + String(i + 1).padStart(2, '0') + '</span>' +
      '<span><strong>' + esc(r.name) + '</strong><small>' + esc(m.secondaryMetric) + ' ' + r.secondary.toFixed(3) +
      ' · ' + r.seconds.toFixed(2) + 's</small></span>' +
      '<span class="score">' + r.score.toFixed(3) + '</span></div>'
    ).join('');

    const baseline = m.results.find((r) => r.name === 'Baseline');
    const gain = baseline && winner ? winner.score - baseline.score : null;
    const scoreCallout = m.modelId
      ? '<div class="section-heading"><div><h2>Score a case</h2>' +
        '<p>The winner is fitted and waiting — open the prediction tab to ask it about one row.</p></div>' +
        '<a class="button" href="#predict">' + icon('arrow-right') + ' Open prediction</a></div>'
      : '';

    const importance = (m.importance || []).slice(0, 8);
    const maxImportance = importance.length ? Math.max.apply(null, importance.map((f) => Math.abs(f.value))) || 1 : 1;
    const bars = importance.length
      ? importance.map((f) =>
          '<div class="importance-row"><span title="' + esc(f.name) + '">' + esc(f.name) + '</span>' +
          '<span class="importance-track"><span class="importance-fill" style="width:' +
          (Math.max(0, Math.abs(f.value)) / maxImportance * 100).toFixed(1) + '%"></span></span>' +
          '<span>' + Number(f.value).toFixed(3) + '</span></div>').join('')
      : '<p class="card-subtitle">No usable features remained after exclusions.</p>';

    body = '<div class="card"><div class="model-result-head"><div>' +
      '<p class="card-subtitle">' + esc(m.task === 'classification' ? 'Classification' : 'Regression') + ' · predicting ' + esc(m.target) + '</p>' +
      '<h3>' + esc(winner.name) + '</h3>' +
      '<p class="card-subtitle">' + esc(m.metric) + ' ' + winner.score.toFixed(3) + ' on ' + int(m.testRows) + ' held-out rows</p></div>' +
      (gain != null ? '<span class="winner-badge">' + (gain > 0.005
        ? '+' + (gain * 100).toFixed(1) + '% over baseline'
        : 'no meaningful gain over baseline') + '</span>' : '') + '</div>' +
      '<div class="model-ranking">' + rows + '</div>' +
      validationLine(m) +
      diagnosticsBlock(m) +
      '<div class="section-heading"><div><h2>What the result leaned on</h2>' +
      '<p>Permutation importance on held-out rows &mdash; a shuffled feature that costs accuracy mattered.</p></div></div>' +
      bars +
      scoreCallout +
      '<p class="method-note">' + esc(m.note) + (m.excluded && m.excluded.length
        ? ' Excluded as unusable: ' + esc(m.excluded.slice(0, 8).join(', ')) + (m.excluded.length > 8 ? ' and ' + int(m.excluded.length - 8) + ' more' : '') + '.'
        : '') + '</p>' +
      codeExportButtons('pipeline', 'The whole run — read, clean, split, fit, and explain — as one script or notebook you can keep.' +
        ' It reproduces this comparison on the same split and seed, ' + int(m.seed || 42) + '.') + '</div>';
  }

  return '<div class="view-intro"><h2>Model lab</h2>' +
    '<p>A shortlist of standard algorithms against a naive baseline. If a model cannot beat the baseline, the interface will say so.</p></div>' +
    '<div class="model-grid">' + config + body + '</div>';
}

/* --------------------------------------------------------- the predict tab */

function predictPage() {
  const m = state.model;
  if (!m) {
    return '<div class="empty-state"><h2>Nothing to score yet</h2>' +
      '<p>The prediction tab answers from the last model you trained. Run a comparison in the lab first.</p>' +
      '<a class="button" href="#models">' + icon('models') + ' Open the model lab</a></div>';
  }
  if (!m.modelId) {
    return '<div class="empty-state"><h2>This result has no stored model</h2>' +
      '<p>Comparisons made before the prediction tab existed cannot be scored. Run the comparison again.</p>' +
      '<a class="button" href="#models">' + icon('models') + ' Re-run the comparison</a></div>';
  }
  const best = (m.results || [])[0] || {};
  return '<div class="section-heading"><div><h2>Score a row</h2>' +
    '<p>Target <strong>' + esc(m.target) + '</strong> · ' + esc(best.name || 'model') +
    ' · ' + esc(m.metric || 'score') + ' ' + (best.score != null ? Number(best.score).toFixed(3) : '—') +
    '</p></div><a class="button ghost" href="#models">' + icon('arrow-right') + ' Back to the lab</a></div>' +
    scorePanel(m);
}

/* --------------------------------------------------------- model evidence */

/** A second opinion on the single split, when the winner could be cross-validated. */
function validationLine(m) {
  const v = m.validation;
  if (!v) return '';
  return '<p class="validation-line">' + icon('check') + '<span>' + int(v.folds) + '-fold cross-validation across every labelled row: <strong>' +
    esc(v.metric) + ' ' + v.mean.toFixed(3) + ' &plusmn; ' + v.sd.toFixed(3) + '</strong> — a second opinion on the single split.</span></p>';
}

/** Classification: the confusion matrix. Regression: predicted against residual. */
function diagnosticsBlock(m) {
  const d = m.diagnostics;
  if (!d) return '';
  if (d.kind === 'classification') {
    const head = '<tr><th scope="col">actual &rarr; predicted</th>' +
      d.labels.map((label) => '<th scope="col">' + esc(label) + '</th>').join('') + '</tr>';
    const body = d.matrix.map((row, i) =>
      '<tr><th scope="row">' + esc(d.labels[i]) + '</th>' +
      row.map((count, j) => '<td class="' + (i === j && count ? 'diag-hit' : (count ? 'diag-miss' : 'diag-zero')) + '">' +
        int(count) + '</td>').join('') + '</tr>').join('');
    return '<div class="section-heading"><div><h2>Where the winner misses</h2>' +
      '<p>Confusion matrix on the same ' + int(m.testRows) + ' held-out rows' +
      (d.auc != null ? ' · ROC AUC ' + d.auc.toFixed(3) : '') + '.</p></div></div>' +
      '<div class="matrix-wrap"><table class="matrix"><thead>' + head + '</thead><tbody>' + body + '</tbody></table></div>';
  }
  return '<div class="section-heading"><div><h2>Residuals</h2>' +
    '<p>Predicted against actual minus predicted on held-out rows. A good fit hugs the zero line. RMSE ' +
    d.rmse.toFixed(3) + ', MAE ' + d.mae.toFixed(3) + '.</p></div></div>' + residualChart(d.points);
}

/** A dot per held-out row: x is the prediction, y the error. */
function residualChart(points) {
  if (!points || !points.length) return '';
  const width = 340, height = 170, pad = 14, middle = height / 2;
  const xs = points.map((p) => p[0]);
  const minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
  const span = maxX - minX || 1;
  const maxError = Math.max.apply(null, points.map((p) => Math.abs(p[1]))) || 1;
  const x = (v) => pad + ((v - minX) / span) * (width - pad * 2);
  const y = (v) => middle - (v / maxError) * (middle - pad);
  const dots = points.map((p) => '<circle cx="' + x(p[0]).toFixed(1) + '" cy="' + y(p[1]).toFixed(1) + '" r="2.4"/>').join('');
  return '<svg class="residuals" viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="Residual plot for ' +
    points.length + ' held-out predictions">' +
    '<line class="residual-axis" x1="' + pad + '" y1="' + middle + '" x2="' + (width - pad) + '" y2="' + middle + '"/>' +
    dots + '</svg>';
}

/** Send one case through the stored winner; defaults are column medians. */
function scorePanel(m) {
  if (!m.modelId || !m.features || !m.features.length) return '';
  const shown = m.features.slice(0, 10);
  const fields = shown.map((f) => {
    if (f.kind === 'category') {
      return '<label class="score-field"><span>' + esc(f.name) + '</span><select data-score-field="' + esc(f.name) + '">' +
        f.values.map((v) => '<option>' + esc(v) + '</option>').join('') + '</select></label>';
    }
    return '<label class="score-field"><span>' + esc(f.name) + '</span><input type="number" step="any" data-score-field="' +
      esc(f.name) + '" value="' + f.median + '"></label>';
  }).join('');
  const more = m.features.length > shown.length
    ? '<p class="score-hint">' + int(m.features.length - shown.length) + ' more features use their column medians.</p>' : '';
  return '<p class="score-hint">Defaults are column medians — change only what you know.</p>' +
    '<form class="score-form" id="score-form"><div class="score-fields">' + fields + '</div>' + more +
    '<div class="score-actions"><button class="button primary" type="submit" id="score-submit">' + icon('play') + 'Predict</button>' +
    '<button class="button" type="button" id="download-model">' + icon('download') + 'Download model (.joblib)</button></div>' +
    '<output class="score-output" id="score-output" aria-live="polite"></output></form>';
}

async function scoreRow(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const row = {};
  form.querySelectorAll('[data-score-field]').forEach((input) => {
    row[input.dataset.scoreField] = input.value === '' ? null : input.value;
  });
  const button = $('#score-submit');
  const output = $('#score-output');
  if (button) button.disabled = true;
  if (output) { output.className = 'score-output'; output.textContent = 'Scoring…'; }
  try {
    const result = await api('/api/predict', { modelId: state.model.modelId, row });
    const value = typeof result.prediction === 'number' ? result.prediction.toFixed(3) : String(result.prediction);
    const probs = result.probabilities ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]) : [];
    output.innerHTML = '<span class="score-answer">Prediction <strong>' + esc(value) + '</strong></span>' +
      (probs.length ? probs.map(([label, p]) => '<span class="score-prob"><span>' + esc(label) + '</span>' +
        '<span class="score-prob-track"><span style="width:' + (p * 100).toFixed(1) + '%"></span></span>' +
        '<b>' + (p * 100).toFixed(1) + '%</b></span>').join('') : '');
  } catch (err) {
    if (output) output.textContent = err.message;
    showError(err.message);
  } finally {
    if (button) button.disabled = false;
  }
}

async function downloadModel() {
  try {
    const response = await fetch('/api/model', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId: state.model.modelId })
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      throw new Error(payload && payload.error ? payload.error : 'The model could not be exported.');
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = 'datapilot-model.joblib';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    toast('Model downloaded');
  } catch (err) {
    showError(err.message);
  }
}

/* ----------------------------------------------------------- the document */

const reportField = (label, value) => '<div><dt>' + esc(label) + '</dt><dd>' + value + '</dd></div>';

/** One label/value line inside a report block. `value` is already-safe HTML. */
const reportRow = (label, value) => '<div><span>' + esc(label) + '</span><strong>' + value + '</strong></div>';

function reportFigures(p) {
  const figures = [
    [esc(p.completeness.toFixed(1)) + '%', 'Completeness'],
    [int(p.missing), 'Missing cells'],
    [int(p.duplicates), 'Duplicate rows']
  ];
  figures.push(p.metric && p.total != null
    ? [esc(measure(p.total)), titleCase(p.metric) + ' total']
    : [int(p.columnCount), 'Columns']);
  return '<div class="report-figures">' + figures.map((figure) =>
    '<div><strong>' + figure[0] + '</strong><small>' + esc(String(figure[1]).toUpperCase()) + '</small></div>').join('') + '</div>';
}

function reportDiscoveries(p) {
  const list = (p.insights || []).slice(0, 5);
  if (!list.length) {
    return '<p class="report-plain">No discoveries were generated by the profiling rules for this dataset.</p>';
  }
  return '<ul class="report-list">' + list.map((item) =>
    '<li><span class="report-rule">' + esc(String(item.tag || 'Discovery').toUpperCase()) + '</span>' +
    '<b>' + esc(item.title) + '</b><p>' + esc(item.body) + '</p></li>').join('') + '</ul>';
}

function reportCoverage(p) {
  const rows = (p.columns || []).filter((c) => c.missing > 0).sort((a, b) => b.missing - a.missing).slice(0, 6);
  if (!rows.length) {
    return '<p class="report-plain">Every column is fully populated, so there are no gaps to attribute.</p>';
  }
  return '<table class="report-table"><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Share</th><th>Distinct</th></tr></thead><tbody>' +
    rows.map((c) => '<tr><td>' + esc(c.name) + '</td><td>' + esc(c.type) + '</td><td>' + int(c.missing) + '</td><td>' +
      (p.rows ? ((c.missing / p.rows) * 100).toFixed(1) : '0.0') + '%</td><td>' + int(c.unique) + '</td></tr>').join('') +
    '</tbody></table>';
}

/** Present only when a comparison was actually run in this session. */
function reportModel() {
  const m = state.model;
  if (!m) return '';
  const winner = m.results[0];
  const baseline = m.results.find((r) => r.name === 'Baseline');
  const gain = baseline ? winner.score - baseline.score : null;
  const top = (m.importance || []).slice(0, 4).map((f) => f.name + ' (' + Number(f.value).toFixed(3) + ')').join(', ');
  const lines = [
    reportRow('Target', esc(m.target) + ' · ' + esc(m.task === 'classification' ? 'classification' : 'regression')),
    reportRow('Winner', esc(winner.name)),
    reportRow(m.metric, winner.score.toFixed(3)),
    baseline ? reportRow('Naive baseline', baseline.score.toFixed(3)) : '',
    gain != null ? reportRow('Difference', (gain >= 0 ? '+' : '') + gain.toFixed(3)) : '',
    reportRow('Held-out rows', int(m.testRows) + ' of ' + int(m.trainRows + m.testRows) + ' · 75/25 split, seed ' + int(m.seed || 42)),
    reportRow('Strongest features', esc(top) || 'none'),
    reportRow('Excluded as unusable', m.excluded && m.excluded.length
      ? esc(m.excluded.slice(0, 6).join(', ')) + (m.excluded.length > 6 ? ' +' + int(m.excluded.length - 6) + ' more' : '')
      : 'none')
  ].filter(Boolean).join('');
  return '<section class="report-section"><h4>Model check</h4><div class="report-model">' + lines + '</div>' +
    '<p class="report-plain report-caveat">' + esc(m.note) + '</p></section>';
}

/** Present only when a cleaning pass was actually run in this session. */
function reportCleaning() {
  const r = state.preprocess;
  if (!r) return '';
  const steps = (r.steps || []).map((s) =>
    '<li><b>' + esc(s.label) + '</b><p>' + esc(s.detail) + '</p></li>').join('');
  return '<section class="report-section"><h4>Cleaning pass</h4>' +
    '<ul class="report-list">' + steps + '</ul>' +
    '<div class="report-model report-totals">' +
    reportRow('Rows', int(r.before.rows) + ' → ' + int(r.after.rows)) +
    reportRow('Missing cells', int(r.before.missing) + ' → ' + int(r.after.missing)) +
    reportRow('Duplicate rows', int(r.before.duplicates) + ' → ' + int(r.after.duplicates)) +
    reportRow('Outlier rows', int(r.before.outlierRows) + ' → ' + int(r.after.outlierRows)) +
    '</div><p class="report-plain report-caveat">' + esc(r.note) + '</p></section>';
}

function reportMethod(p) {
  return '<section class="report-section report-method"><h4>Method and caveats</h4>' +
    '<p>Discoveries come from transparent statistical rules applied to the rows above — missing-cell counts, exact duplicate ' +
    'detection, period-over-period change, segment share, and the strongest Pearson correlation. No language model is involved.</p>' +
    (p.missing ? '<p>' + int(p.missing) + ' cells arrived empty. Imputation and clipping change distributions, so a model trained ' +
      'on a cleaned copy should be re-checked against the raw one before you trust it.</p>' : '') +
    '<p>Correlation describes association, not causation. Before a strongly correlated pair becomes a feature, check it for leakage ' +
    'against the target.</p>' +
    (state.model ? '<p>The model check is an exploratory comparison on one fixed 75/25 split, judged against a naive baseline — ' +
      'a sanity check on whether the target is predictable at all, not a validation of production performance.</p>' : '') +
    '<p>Every figure here was computed on this machine, in memory, from the file named at the top. Nothing was uploaded, no account ' +
    'was used, and no number rests on data that is not in your CSV.</p></section>';
}

function reportDocument(p) {
  return '<div class="report-preview"><article class="report-paper">' +
    '<header class="report-head"><div class="brand"><img src="/favicon.svg" alt="" width="26" height="26">' +
    '<span>datapilot<span class="brand-dot">.</span></span></div>' +
    '<div class="report-stamp"><span>GENERATED LOCALLY</span><strong>' +
    esc(new Date().toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })) +
    '</strong></div></header>' +
    '<h3>Data profile<span class="accent">.</span></h3>' +
    '<p class="report-subject">' + esc(p.name || 'Dataset') + ' — ' + int(p.rows) + ' rows × ' + int(p.columnCount) + ' columns</p>' +
    '<dl class="report-provenance">' +
    reportField('Source', esc(p.demo ? 'The synthetic retail sample, generated in-process' : 'A CSV imported on this machine')) +
    reportField('Rows read', int(p.sourceRows) + (p.sourceRows !== p.rows ? ' · this reading covers the ' + int(p.rows) + ' that match the current filter' : '')) +
    reportField('Columns', int(p.columnCount) + ' · ' + int(p.numeric.length) + ' numeric, ' + int(p.categories.length) + ' categorical') +
    reportField('Period', esc(p.dateColumn ? p.range : 'All observations')) +
    reportField('Group / metric', p.group && p.metric ? esc(titleCase(p.group)) + ' / ' + esc(titleCase(p.metric)) : 'not set') +
    reportField('Computed by', 'DataPilot Studio · Python, pandas and scikit-learn · on this machine') +
    '</dl>' +
    '<section class="report-section"><h4>Key figures</h4>' + reportFigures(p) + '</section>' +
    '<section class="report-section"><h4>What the data shows</h4>' + reportDiscoveries(p) + '</section>' +
    '<section class="report-section"><h4>Column coverage</h4>' + reportCoverage(p) + '</section>' +
    reportModel() + reportCleaning() + reportMethod(p) +
    '<footer class="report-foot">NO UPLOAD · NO ACCOUNT · NO API KEY — EVERY FIGURE IS A VALUE ALREADY ON SCREEN</footer>' +
    '</article></div>';
}

function reportActions() {
  const pipeline = !!state.model;
  return '<div class="card export-card report-actions"><h3>Take it with you<span class="accent">.</span></h3>' +
    '<p>Print the document, or leave with the data and the code behind it. None of these options uploads anything.</p>' +
    '<button class="button primary" id="print-report">' + icon('printer') + 'Print or save as PDF</button>' +
    '<button class="button" id="export-csv">' + icon('download') + 'Download preview (CSV)</button>' +
    (state.preprocess ? '<button class="button" id="export-cleaned">' + icon('download') + 'Download the cleaned copy</button>' : '') +
    codeExportButtons(pipeline ? 'pipeline' : 'clean', pipeline
      ? 'The whole pipeline as code — reading the file, cleaning it, splitting, fitting, and explaining — with the numbers to check it against.'
      : 'The cleaning pass as code. Run a model comparison to extend the export through to the model stage.') +
    '<small>The print stylesheet drops the workspace entirely, so what leaves is this document on its own rather than a screenshot of an ' +
    'app. Exported code re-runs the steps instead of quoting the figures, which is why it is worth more than a picture of them.</small>' +
    '</div>';
}

function reportsPage(p) {
  return '<div class="view-intro"><h2>Reports</h2>' +
    '<p>A finished reading of this dataset: print it as a document, or take the pipeline away as code.</p></div>' +
    '<div class="report-grid">' + reportDocument(p) + reportActions() + '</div>' +
    '<p class="method-note">Every figure in the document is a value already shown on the other pages — nothing is recalculated to ' +
    'produce it, so the screen and the page cannot disagree. The exports are the deliberate exception: they hand over code that re-runs ' +
    'the analysis rather than a picture of it.</p>';
}

/* ------------------------------------------------------------- preprocess */

/** Select options share one shape so the page stays declarative. */
const PREPROCESS_OPTIONS = {
  missing: [
    ['flag', 'Keep & flag', 'Gaps stay visible; nothing is guessed.'],
    ['drop', 'Drop rows', 'Remove any row with an empty cell.'],
    ['fill-mean', 'Fill · mean', 'Numeric gaps become the column mean.'],
    ['fill-median', 'Fill · median', 'Numeric gaps become the column median.'],
    ['fill-mode', 'Fill · mode', 'Gaps become the most frequent value.']
  ],
  outliers: [
    ['keep', 'Keep', 'Extreme values stay untouched.'],
    ['clip', 'Clip', 'Cap values at the 1.5×IQR fence.'],
    ['drop', 'Drop rows', 'Remove rows outside the fence.']
  ]
};

function preprocessSelect(id, value, options) {
  return '<label class="preprocess-field"><span>' + (id === 'missing' ? 'Missing values' : 'Outliers') + '</span>' +
    '<span class="select-wrap"><select id="preprocess-' + id + '">' +
    options.map((opt) => '<option value="' + opt[0] + '"' + (value === opt[0] ? ' selected' : '') + '>' + esc(opt[1]) + '</option>').join('') +
    '</select></span><small>' + esc((options.find((o) => o[0] === value) || options[0])[2]) + '</small></label>';
}

function preprocessDiff(before, after) {
  const row = (label, iconName, b, a) => {
    const delta = Number(a) - Number(b);
    const tone = delta === 0 ? '' : delta < 0 ? ' down' : ' up';
    const glyph = delta === 0 ? '—' : delta < 0 ? '−' + int(-delta) : '+' + int(delta);
    return '<div class="preprocess-diff-row"><span class="preprocess-diff-label">' + icon(iconName) + esc(label) + '</span>' +
      '<strong>' + int(b) + '</strong><span class="preprocess-arrow" aria-hidden="true">→</span><strong>' + int(a) + '</strong>' +
      '<span class="preprocess-delta' + tone + '">' + glyph + '</span></div>';
  };
  const figures = [
    ['Rows', 'table', before.rows, after.rows],
    ['Missing cells', 'alert', before.missing, after.missing],
    ['Duplicate rows', 'layers', before.duplicates, after.duplicates],
    ['Outlier rows', 'trend-up', before.outlierRows, after.outlierRows],
    ['Cells', 'columns', before.cells, after.cells]
  ];
  const untouched = figures.every((f) => Number(f[3]) === Number(f[2]));
  if (untouched) {
    return '<div class="card preprocess-diff"><div class="card-top"><div><h3>Before → after</h3>' +
      '<p class="card-subtitle">The raw file is never modified; this is what the copy looks like.</p></div></div>' +
      '<div class="preprocess-noop">' + icon('info') + '<span><strong>No changes.</strong> These options leave the copy identical to ' +
      'the file you loaded — it has no missing cells, duplicate rows or flagged outliers for the strategies selected. ' +
      'Try a different missing-value or outlier strategy, or load a file with gaps.</span></div>' +
      '<p class="preprocess-noop-facts">' + figures.map((f) => esc(f[0]) + ' ' + int(f[2])).join(' · ') + '</p></div>';
  }
  return '<div class="card preprocess-diff"><div class="card-top"><div><h3>Before → after</h3>' +
    '<p class="card-subtitle">The raw file is never modified; this is what the copy looks like.</p></div></div>' +
    figures.map((f) => row(f[0], f[1], f[2], f[3])).join('') + '</div>';
}

function preprocessPage(p) {
  const raw = state.rawProfile || p;
  const options = PREPROCESS_OPTIONS;
  const columns = raw.columns || [];
  const numericCount = columns.filter((c) => c.type === 'number').length;

  const controls = '<div class="card model-config preprocess-config"><h3>Cleaning pass</h3>' +
    '<p>Choose how the copy should be prepared. Every step is described; nothing happens to your original file.</p>' +
    '<span class="preprocess-toggle"><input type="checkbox" id="preprocess-duplicates"' +
    (state.preprocessDuplicates ? ' checked' : '') + '>' +
    '<span>' + icon('layers') + '<span><strong>Remove duplicate rows</strong>' +
    '<small>' + int(raw.duplicates || 0) + ' exact repeats detected</small></span></span></span>' +
    preprocessSelect('missing', state.preprocessMissing, options.missing) +
    preprocessSelect('outliers', state.preprocessOutliers, options.outliers) +
    (numericCount ? '<span class="preprocess-toggle"><input type="checkbox" id="preprocess-scale"' +
      (state.preprocessScale ? ' checked' : '') + '><span>' + icon('sliders') +
      '<span><strong>Standardize numeric columns</strong><small>' + int(numericCount) + ' columns · mean 0, variance 1</small></span></span></span>' : '') +
    '<button class="button primary" id="run-preprocess">' + icon('broom') + 'Run cleaning pass</button>' +
    '<p class="card-subtitle">Runs on this machine, in memory, in about a second.</p></div>';

  let body;
  if (!state.preprocess) {
    body = '<div class="card"><div class="model-placeholder"><div class="model-placeholder-art">' + icon('layers') + '</div>' +
      '<h3>Nothing prepared yet<span class="accent">.</span></h3>' +
      '<p>Pick a strategy for duplicates, missing values, and outliers, then run the pass. ' +
      'You will get a before → after accounting for every row and cell.</p></div></div>' +
      '<p class="method-note">Profiling on the other pages always describes your raw file. This section shows what a cleaned ' +
      'copy would look like — the two stay side by side so cleaning can be reviewed, not just applied.</p>';
  } else {
    const r = state.preprocess;
    const stale = state.preprocessOptions !== optionsKey();
    const deltaRows = r.after.rows - r.before.rows;
    const deltas = [
      ['Rows', deltaRows, r.before.rows],
      ['Missing cells', r.after.missing - r.before.missing, r.before.missing],
      ['Duplicate rows', r.after.duplicates - r.before.duplicates, r.before.duplicates]
    ];
    const headline = deltas.filter((d) => d[1] !== 0).map((d) =>
      esc(d[0].toLowerCase()) + (d[1] < 0 ? ' −' + int(-d[1]) : ' +' + int(d[1]))).join(' · ') || 'no changes needed';

    const steps = r.steps.length
      ? '<div class="section-heading"><div><h2>Every step taken</h2><p>Read the pass before you trust it.</p></div></div>' +
        '<div class="card"><div class="preprocess-steps">' + r.steps.map((s) =>
          '<div class="preprocess-step"><span class="preprocess-step-icon">' + icon('check') + '</span>' +
          '<span><strong>' + esc(s.label) + '</strong><small>' + esc(s.detail) + '</small></span></div>').join('') + '</div></div>'
      : '';

    const changed = (r.columns || []).filter((c) => c.changed);
    const columnsCard = changed.length
      ? '<div class="section-heading"><div><h2>Columns the pass touched</h2><p>' + int(changed.length) + ' of ' + int(r.columns.length) + ' columns changed.</p></div></div>' +
        '<div class="card"><div class="table-container" tabindex="0" role="region" aria-label="Changed columns"><table class="mini-table"><thead><tr>' +
        '<th>Column</th><th>Missing</th><th>Range before</th><th>Range after</th></tr></thead><tbody>' +
        changed.map((c) => {
          const range = (a, b) => (a == null ? 'text' : esc(measure(a)) + ' – ' + esc(measure(b)));
          return '<tr><td>' + esc(c.name) + '</td><td>' + int(c.missingBefore) + ' → ' + int(c.missingAfter) + '</td><td>' +
            range(c.minBefore, c.maxBefore) + '</td><td>' + range(c.minAfter, c.maxAfter) + '</td></tr>';
        }).join('') + '</tbody></table></div></div>'
      : '<div class="card"><p class="card-subtitle">No column values changed — the pass only removed rows.</p></div>';

    const previewRows = (r.preview || []).slice(0, 12);
    const previewTable = previewRows.length
      ? '<div class="section-heading"><div><h2>The cleaned copy</h2><p>First ' + int(previewRows.length) + ' of ' + int(r.after.rows) + ' rows.</p></div></div>' +
        '<div class="card"><div class="table-container" tabindex="0" role="region" aria-label="Cleaned preview"><table class="mini-table"><thead><tr>' +
        (r.columnNames || []).map((n) => '<th>' + esc(n) + '</th>').join('') + '</tr></thead><tbody>' +
        previewRows.map((row) => '<tr>' + (r.columnNames || []).map((n) => {
          const value = row[n];
          return '<td>' + (value == null ? '<span class="null-cell">null</span>' : esc(value)) + '</td>';
        }).join('') + '</tr>').join('') + '</tbody></table></div>' +
        '<div class="pagination"><span>' + esc(headline) + '</span>' +
        '<div><button class="button primary" id="download-preprocess">' + icon('download') + 'Download cleaned CSV</button></div></div></div>'
      : '';

    body = '<div class="preprocess-result">' + preprocessDiff(r.before, r.after) +
      (stale ? '<div class="stale-note">' + icon('info') + '<span>The options changed since this pass ran, so the ' +
        'accounting above describes the previous setup. Run it again to see the current one &mdash; an export always ' +
        'uses the options as they stand now.</span></div>' : '') +
      '<div class="card"><div class="card-top"><div><h3>' + (deltaRows || r.after.missing !== r.before.missing ? 'The copy is ready' : 'Already clean') + '</h3>' +
      '<p class="card-subtitle">' + (r.demo ? 'Sample dataset' : esc(r.name || 'Your dataset')) + ' · ' + esc(headline) + '</p></div></div></div></div>' +
      steps + columnsCard + previewTable +
      '<div class="card"><div class="card-top"><div><h3>Take the pipeline, not just the file</h3>' +
      '<p class="card-subtitle">A runnable script and a notebook that repeat this exact pass, with the ' +
      'accounting above written into the header so you can check them against each other.</p></div></div>' +
      codeExportButtons('clean', 'Plain pandas, no dependency on DataPilot. Edit it, run it, keep it.') + '</div>' +
      '<p class="method-note">' + esc(r.note) + '</p>';
  }

  return '<div class="view-intro"><h2>Preprocess</h2>' +
    '<p>Duplicates, missing values, and outliers — handled once, described line by line.</p></div>' +
    '<div class="model-grid">' + controls + body + '</div>';
}

async function runPreprocess() {
  if (state.preprocessBusy) return;
  state.preprocessBusy = true;
  const button = $('#run-preprocess');
  if (button) {
    button.disabled = true;
    button.textContent = 'Preparing…';
  }
  try {
    const duplicates = $('#preprocess-duplicates') ? $('#preprocess-duplicates').checked : state.preprocessDuplicates;
    const scale = $('#preprocess-scale') ? $('#preprocess-scale').checked : state.preprocessScale;
    state.preprocessDuplicates = duplicates;
    state.preprocessScale = scale;
    const result = await api('/api/preprocess', {
      csv: state.csv,
      name: state.profile ? state.profile.name : null,
      duplicates: duplicates,
      missing: state.preprocessMissing,
      outliers: state.preprocessOutliers,
      scale: scale
    });
    state.preprocess = result;
    state.preprocessOptions = optionsKey();
    render();
    toast('Cleaning pass complete: ' + int(result.after.rows) + ' rows ready.');
  } catch (err) {
    showError(err.message);
  } finally {
    state.preprocessBusy = false;
    const fresh = $('#run-preprocess');
    if (fresh) {
      fresh.disabled = false;
      fresh.innerHTML = icon('broom') + 'Run cleaning pass';
      hydrateIcons(fresh);
    }
  }
}

function downloadPreprocess() {
  const r = state.preprocess;
  if (!r || !r.preview || !r.preview.length) return;
  const names = r.columnNames || [];
  const body = [names.join(',')].concat(
    r.preview.map((row) => names.map((name) => csvCell(row[name])).join(','))
  ).join('\r\n');
  downloadText(String(r.name || 'datapilot').replace(/\.csv$/i, '') + '-cleaned.csv',
    '\ufeff' + body, 'text/csv');
  toast('Downloaded the cleaned copy (' + int(r.after.rows) + ' rows).');
}

/* -------------------------------------------------------------------- ask */

async function ensureLlm() {
  if (state.llmChecked) return;
  state.llmChecked = true;
  try {
    state.llm = await api('/api/llm');
  } catch (err) {
    state.llm = { configured: false, reason: err.message };
  }
  if (state.page === 'ask') render();
}

const askNum = (n) => new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(Number(n));

function askSuggestions(p) {
  const numeric = (p.columns || []).filter((c) => c.type === 'number').map((c) => c.name);
  const categories = (p.columns || [])
    .filter((c) => c.type === 'category' || c.type === 'text')
    .map((c) => c.name);
  const money = numeric.find((name) => /revenue|sales|price|profit|amount|income|score/i.test(name)) || numeric[0];
  const group = categories[0];
  const out = [];
  if (group && money) out.push('Which ' + group + ' has the highest average ' + money + '?');
  if (group) out.push('How many rows are there per ' + group + '?');
  if (money) out.push('What is the distribution of ' + money + '?');
  if (numeric.length >= 2) out.push('Which columns move with ' + numeric[0] + '?');
  return out.slice(0, 4);
}

function askSetup(llm) {
  const reason = llm.reason ? '<p class="ask-reason">' + esc(llm.reason) + '</p>' : '';
  return '<section class="card ask-panel">' +
    '<div class="ask-setup-head"><span class="ask-orbit" data-icon="ask"></span><div>' +
    '<span class="eyebrow">ONE CONNECTION TO MAKE</span>' +
    '<h2>No model connected yet<span class="accent">.</span></h2>' +
    '<p>The Ask tab needs one language model. Keys live in the environment Studio is started from — never in this page.</p>' +
    '</div></div>' + reason +
    '<div class="ask-options">' +
    '<div class="ask-option"><span class="ask-badge">Gemini</span><pre><code>GEMINI_API_KEY=your-key\nDATAPILOT_LLM_PROVIDER=gemini</code></pre>' +
    '<small>Default model <code>gemini-3.6-flash</code>, override with <code>DATAPILOT_LLM_MODEL</code>.</small></div>' +
    '<div class="ask-option"><span class="ask-badge">OpenAI-compatible</span><pre><code>OPENAI_API_KEY=your-key\nDATAPILOT_LLM_PROVIDER=openai\nDATAPILOT_LLM_BASE_URL=https://api.openai.com/v1</code></pre>' +
    '<small>Works with OpenAI, a local router, or any chat-completions endpoint. A local router may not need a key.</small></div>' +
    '</div>' +
    '<p class="ask-note">Set the variables, restart Studio, then reload this page. Nothing is sent anywhere until you ask.</p>' +
    '</section>';
}

function askTable(answer) {
  const head = (answer.columns || []).map((name) => '<th>' + esc(name) + '</th>').join('');
  const rows = (answer.rows || []).map((row) => '<tr>' + row.map((value) =>
    '<td>' + (value === null || value === undefined
      ? '<span class="ask-null">—</span>'
      : esc(typeof value === 'number' ? askNum(value) : value)) + '</td>').join('') + '</tr>').join('');
  const note = answer.truncated
    ? '<p class="ask-truncated">Showing the first ' + int(answer.rowCount) + ' rows.</p>'
    : '';
  return '<div class="ask-table-wrap"><table class="ask-table"><thead><tr>' + head +
    '</tr></thead><tbody>' + rows + '</tbody></table></div>' + note;
}

function askEntry(entry, index) {
  const question = '<div class="ask-q"><span class="ask-q-mark">Q</span><p>' + esc(entry.q) + '</p></div>';
  if (entry.pending) {
    return '<article class="ask-card is-pending" aria-busy="true">' + question +
      '<div class="ask-writing"><span class="spinner"></span>Writing the analysis and running it…</div></article>';
  }
  if (entry.error) {
    return '<article class="ask-card is-failed">' + question +
      '<p class="ask-error-head">The request did not finish<span class="accent">.</span></p>' +
      '<p class="ask-error">' + esc(entry.error) + '</p></article>';
  }
  const res = entry.res || {};
  const answer = res.answer || {};
  let body = '';
  if (answer.kind === 'table') body += askTable(answer);
  else if (answer.kind === 'number') body += '<p class="ask-number">' + esc(askNum(answer.value)) + '</p>';
  else if (answer.kind === 'error') body +=
    '<p class="ask-error-head">The code did not run<span class="accent">.</span></p>' +
    '<p class="ask-error">' + esc(answer.message) + '</p>';
  else body += '<p class="ask-text">' + esc(answer.value) + '</p>';
  if (res.chart) body += '<img class="ask-chart" src="' + esc(res.chart) + '" alt="Chart generated for this question">';
  if (res.assumption) {
    body = '<p class="ask-reads"><span>read as</span>' + esc(res.assumption) + '</p>' + body;
  }
  const fixed = res.repaired ? '<span class="ask-fixed">second attempt</span>' : '';
  const edited = res.edited ? '<span class="ask-fixed">edited</span>' : '';
  const meta = '<div class="ask-meta"><span>' + esc(String(res.provider || '') + ' · ' + String(res.model || '')) + fixed + edited +
    '</span><span>' + esc(res.question || entry.q) + '</span></div>';
  const next = (res.suggestions || []).length
    ? '<div class="ask-next">' + res.suggestions.map((s) =>
      '<button type="button" class="ask-chip ask-next-chip" data-ask="' + esc(s) + '">' + esc(s) + '</button>').join('') + '</div>'
    : '';
  const code = '<details class="ask-code"><summary>pandas code</summary>' +
    '<div class="ask-code-body"><div class="ask-code-bar"><span>python</span>' +
    '<span class="ask-code-tools"><button type="button" class="ask-copy" data-copy>Copy</button>' +
    '<button type="button" class="ask-copy" data-edit>Edit &amp; run</button></span></div>' +
    '<pre class="ask-pre"><code>' + esc(res.code) + '</code></pre>' +
    '<div class="ask-editor" hidden><textarea class="ask-edit" spellcheck="false" aria-label="Edit the pandas snippet">' + esc(res.code) + '</textarea>' +
    '<div class="ask-edit-actions"><button type="button" class="button primary" data-run>Run</button>' +
    '<button type="button" class="button" data-cancel>Cancel</button></div></div></div></details>';
  return '<article class="ask-card" data-card="' + index + '">' + question + body + next + meta + code + '</article>';
}

function askSummary(answer) {
  const a = answer || {};
  if (a.kind === 'number') return 'number ' + String(a.value);
  if (a.kind === 'table') {
    return 'table (' + (a.totalRows || (a.rows || []).length) + ' rows): ' + (a.columns || []).join(', ');
  }
  if (a.kind === 'text') return 'text: ' + String(a.value || '').slice(0, 120);
  if (a.kind === 'error') return 'error: ' + String(a.message || '').slice(0, 120);
  return 'answer';
}

async function runEdited(btn) {
  const card = btn.closest('.ask-card');
  const area = card ? card.querySelector('.ask-edit') : null;
  const index = card ? Number(card.dataset.card) : -1;
  const entry = state.ask[index];
  if (!entry || !area) return;
  btn.disabled = true;
  btn.textContent = 'Running…';
  try {
    const res = await api('/api/ask/run', {
      csv: state.csv,
      name: state.profile ? state.profile.name : null,
      code: area.value
    });
    res.question = entry.q;
    res.edited = true;
    state.ask[index] = { q: entry.q, res: res };
    render();
    toast('Ran your edit.');
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Run';
    toast(err.message);
  }
}

function askPage(p) {
  ensureLlm();
  const llm = state.llm;
  if (!llm) {
    return '<section class="card ask-panel"><div class="ask-checking">' +
      '<span class="spinner"></span>Checking the model connection…</div></section>';
  }
  if (!llm.configured) return askSetup(llm);
  const chips = askSuggestions(p).map((q) =>
    '<button type="button" class="ask-chip" data-ask="' + esc(q) + '">' + esc(q) + '</button>').join('');
  const feed = state.ask.length
    ? '<div class="ask-feed" aria-live="polite" aria-relevant="additions text">' + state.ask.map((entry, i) => askEntry(entry, i)).join('') + '</div>'
    : '<p class="ask-empty">Every answer arrives with the pandas that produced it. Start with a prompt, or type your own.</p>';
  return '<section class="card ask-panel">' +
    '<form class="ask-form" id="ask-form" autocomplete="off">' +
    '<div class="ask-form-head"><label class="ask-label" for="ask-input">Ask about ' +
    esc(String(p.name || 'this dataset').replace(/\.csv$/i, '')) + '</label>' +
    '<span class="ask-provider"><span class="small-dot"></span>' + esc(llm.provider) + ' · ' + esc(llm.model) + '</span></div>' +
    '<div class="ask-row"><input id="ask-input" name="question" type="text" maxlength="500" ' +
    'placeholder="e.g. Which category earns the most revenue on average?" value="' + esc(state.askDraft) + '"' +
    (state.askBusy ? ' disabled' : '') + '>' +
    '<button class="button primary ask-submit" id="ask-submit" type="submit"' + (state.askBusy ? ' disabled' : '') + '>' +
    (state.askBusy ? 'Thinking…' : 'Ask') + '</button></div>' +
    '<div class="ask-chips">' + chips + '</div>' +
    '</form></section>' + feed;
}

async function submitAsk(event) {
  if (event) event.preventDefault();
  if (state.askBusy) return;
  const input = $('#ask-input');
  const question = (input ? input.value : state.askDraft || '').trim();
  if (!question) {
    if (input) input.focus();
    return;
  }
  state.askDraft = '';
  state.askBusy = true;
  state.ask.push({ q: question, pending: true });
  render();
  try {
    const history = (state.askHistory || []).slice(-3);
    const res = await api('/api/ask', {
      csv: state.csv,
      name: state.profile ? state.profile.name : null,
      question: question,
      history: history
    });
    state.ask[state.ask.length - 1] = { q: question, res: res };
    const kept = state.askHistory || (state.askHistory = []);
    kept.push({ question: question, code: res.code, summary: askSummary(res.answer) });
    if (kept.length > 3) kept.splice(0, kept.length - 3);
  } catch (err) {
    state.ask[state.ask.length - 1] = { q: question, error: err.message };
  } finally {
    state.askBusy = false;
    render();
    const again = $('#ask-input');
    if (again) again.focus();
  }
}

/* ------------------------------------------------------------------ shell */

const PAGE_RENDERERS = {
  overview: overviewPage,
  explorer: explorerPage,
  insights: discoveriesPage,
  preprocess: preprocessPage,
  models: modelsPage,
  predict: predictPage,
  ask: askPage,
  reports: reportsPage
};

function render() {
  const p = state.profile;
  const content = $('#page-content');
  if (!p) return;

  document.body.className = 'page-' + state.page;

  const meta = PAGE_META[state.page] || PAGE_META.overview;
  $('#page-title').innerHTML = meta.title;
  $('#page-description').innerHTML = meta.description;
  $('#breadcrumb-page').textContent = meta.crumb;
  $('#sidebar-filename').textContent = p.name || 'Dataset';
  $('#dataset-name').textContent = p.name || 'Dataset';
  $('#dataset-range').textContent = p.dateColumn ? p.range : 'All observations';
  $('#sample-badge').hidden = !p.demo;
  $('#insight-count').textContent = String((p.insights || []).length);

  $$('.nav-list a[data-page]').forEach((link) => {
    const active = link.dataset.page === state.page;
    link.classList.toggle('active', active);
    if (active) {
      link.setAttribute('aria-current', 'page');
    } else {
      link.removeAttribute('aria-current');
    }
  });

  content.innerHTML = '<div class="page-enter">' + (PAGE_RENDERERS[state.page] || overviewPage)(p) + '</div>';
  content.setAttribute('aria-busy', 'false');
  hydrateIcons(content);
  bindPageEvents();

  if (lastRenderedPage !== state.page) {
    document.title = 'DataPilot — ' + meta.crumb;
    lastRenderedPage = state.page;
    // Hash routing does not move focus on its own, so keyboard and
    // screen-reader users would stay parked on the nav link they used.
    const heading = content.querySelector('h1, h2');
    if (heading) {
      heading.setAttribute('tabindex', '-1');
      heading.focus({ preventScroll: true });
    }
  }
}

function bindPageEvents() {
  $$('[data-goto]').forEach((button) => {
    button.addEventListener('click', () => navigate(button.dataset.goto));
  });

  const search = $('#column-search');
  if (search) {
    search.addEventListener('input', () => {
      state.query = search.value;
      const caret = search.selectionStart;
      render();
      const next = $('#column-search');
      if (next) {
        next.focus();
        next.setSelectionRange(caret, caret);
      }
    });
  }

  $$('[data-type]').forEach((button) => {
    button.addEventListener('click', () => {
      state.typeFilter = button.dataset.type;
      state.previewPage = 1;
      render();
    });
  });

  const prev = $('#prev-page');
  if (prev) prev.addEventListener('click', () => { state.previewPage -= 1; render(); });
  const next = $('#next-page');
  if (next) next.addEventListener('click', () => { state.previewPage += 1; render(); });

  const run = $('#run-model');
  if (run) run.addEventListener('click', runModel);
  const scoreForm = $('#score-form');
  if (scoreForm) scoreForm.addEventListener('submit', scoreRow);
  const modelDownload = $('#download-model');
  if (modelDownload) modelDownload.addEventListener('click', downloadModel);

  const askForm = $('#ask-form');
  if (askForm) askForm.addEventListener('submit', submitAsk);
  const askInput = $('#ask-input');
  if (askInput) askInput.addEventListener('input', () => { state.askDraft = askInput.value; });
  $$('[data-ask]').forEach((chip) => {
    chip.addEventListener('click', () => {
      if (state.askBusy) return;
      const field = $('#ask-input');
      if (field) field.value = chip.dataset.ask;
      submitAsk();
    });
  });
  $$('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const body = btn.closest('.ask-code-body');
      const code = body ? body.querySelector('code') : null;
      if (!code) return;
      try {
        await navigator.clipboard.writeText(code.textContent);
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1600);
      } catch (err) {
        toast('The browser blocked the clipboard.');
      }
    });
  });
  $$('[data-edit]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.ask-card');
      if (!card) return;
      const editor = card.querySelector('.ask-editor');
      const pre = card.querySelector('.ask-pre');
      if (!editor || !pre) return;
      editor.hidden = false;
      pre.hidden = true;
      const area = editor.querySelector('textarea');
      if (area) {
        area.focus();
        area.setSelectionRange(area.value.length, area.value.length);
      }
    });
  });
  $$('[data-cancel]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.ask-card');
      if (!card) return;
      const editor = card.querySelector('.ask-editor');
      const pre = card.querySelector('.ask-pre');
      if (editor) editor.hidden = true;
      if (pre) pre.hidden = false;
      const edit = card.querySelector('[data-edit]');
      if (edit) edit.focus();
    });
  });
  $$('[data-run]').forEach((btn) => {
    btn.addEventListener('click', () => runEdited(btn));
  });

  const missingSelect = $('#preprocess-missing');
  if (missingSelect) missingSelect.addEventListener('change', () => { state.preprocessMissing = missingSelect.value; render(); });
  const outlierSelect = $('#preprocess-outliers');
  if (outlierSelect) outlierSelect.addEventListener('change', () => { state.preprocessOutliers = outlierSelect.value; render(); });
  // Toggles redraw so the "options changed" note stays honest; focus is restored after.
  const duplicateToggle = $('#preprocess-duplicates');
  if (duplicateToggle) duplicateToggle.addEventListener('change', () => {
    state.preprocessDuplicates = duplicateToggle.checked;
    render();
    const next = $('#preprocess-duplicates');
    if (next) next.focus();
  });
  const scaleToggle = $('#preprocess-scale');
  if (scaleToggle) scaleToggle.addEventListener('change', () => {
    state.preprocessScale = scaleToggle.checked;
    render();
    const next = $('#preprocess-scale');
    if (next) next.focus();
  });
  const clean = $('#run-preprocess');
  if (clean) clean.addEventListener('click', runPreprocess);
  const cleaned = $('#download-preprocess');
  if (cleaned) cleaned.addEventListener('click', downloadPreprocess);
  const cleanedExport = $('#export-cleaned');
  if (cleanedExport) cleanedExport.addEventListener('click', downloadPreprocess);
  $$('[data-export-code]').forEach((button) => {
    button.addEventListener('click', () => exportCode(button.dataset.exportScope, button.dataset.exportCode, button));
  });

  const print = $('#print-report');
  if (print) print.addEventListener('click', () => window.print());
  const csv = $('#export-csv');
  if (csv) csv.addEventListener('click', exportCsv);
}

function navigate(page) {
  if (window.location.hash === '#' + page) {
    state.page = page;
    render();
    return;
  }
  window.location.hash = '#' + page;
}

/* ------------------------------------------------------------- data loads */

function setBusy(busy) {
  $('#page-content').setAttribute('aria-busy', busy ? 'true' : 'false');
}

function showError(message) {
  const banner = $('#error-banner');
  banner.hidden = false;
  banner.innerHTML = esc(message) + '<button type="button" id="dismiss-error">Dismiss</button>';
  const dismiss = $('#dismiss-error');
  if (dismiss) dismiss.addEventListener('click', () => { banner.hidden = true; });
}

async function loadDemo() {
  const token = ++state.loadToken;
  setBusy(true);
  try {
    const profile = await api('/api/demo');
    if (token !== state.loadToken) return;
    state.csv = null;
    state.profile = profile;
    state.model = null;
    state.canvas = null;
    state.preprocess = null;
    state.preprocessOptions = null;
    state.ask = [];
    state.askHistory = [];
    state.askDraft = '';
    state.previewPage = 1;
    render();
  } catch (err) {
    showError(err.message);
  } finally {
    if (token === state.loadToken) setBusy(false);
  }
}

async function analyze(csv, name) {
  const token = ++state.loadToken;
  setBusy(true);
  try {
    const profile = await api('/api/analyze', { csv: csv, name: name });
    if (token !== state.loadToken) return;
    state.csv = csv;
    state.profile = profile;
    state.model = null;
    state.preprocess = null;
    state.preprocessOptions = null;
    state.ask = [];
    state.askHistory = [];
    state.askDraft = '';
    state.query = '';
    state.typeFilter = 'all';
    state.previewPage = 1;
    render();
    toast('Loaded ' + (profile.name || 'dataset') + '.');
  } catch (err) {
    showError(err.message);
  } finally {
    if (token === state.loadToken) setBusy(false);
  }
}

async function runModel() {
  if (state.modelBusy) return;
  const target = $('#target-select');
  const task = $('#task-select');
  if (!target || !target.value) {
    showError('This dataset has no column available as a target.');
    return;
  }
  state.modelBusy = true;
  const button = $('#run-model');
  if (button) {
    button.disabled = true;
    button.textContent = 'Comparing…';
  }
  try {
    const result = await api('/api/models', {
      csv: state.csv,
      name: state.profile ? state.profile.name : null,
      target: target.value,
      task: task ? task.value : 'auto'
    });
    state.model = result;
    render();
    const winner = result.results[0];
    toast(winner.name + ': ' + result.metric + ' ' + winner.score.toFixed(3));
  } catch (err) {
    showError(err.message);
  } finally {
    state.modelBusy = false;
    const fresh = $('#run-model');
    if (fresh) {
      fresh.disabled = false;
      fresh.innerHTML = icon('play') + 'Run comparison';
      hydrateIcons(fresh);
    }
  }
}

/* --------------------------------------------------------------- exporting */

/** One download path for every artifact: CSV, Python script, notebook. */
function downloadText(filename, text, mime) {
  const blob = new Blob([text], { type: (mime || 'text/plain') + ';charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

const csvCell = (value) => {
  if (value == null) return '';
  const text = String(value);
  return /[",\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
};

function exportCsv() {
  const p = state.profile;
  if (!p || !p.preview || !p.preview.length) return;
  const names = (p.columns || []).map((c) => c.name);
  const body = [names.join(',')].concat(
    p.preview.map((row) => names.map((name) => csvCell(row[name])).join(','))
  ).join('\r\n');
  downloadText(String(p.name || 'datapilot-preview').replace(/\.csv$/i, '') + '-preview.csv',
    '\ufeff' + body, 'text/csv');
  toast('Exported ' + int(p.preview.length) + ' preview rows.');
}

/* ------------------------------------------------------------ code export */

/** The options as they stand right now — the key a rendered pass is compared against. */
function optionsKey() {
  return [state.preprocessDuplicates, state.preprocessMissing, state.preprocessOutliers, state.preprocessScale].join('|');
}

const exportPayload = (scope, format) => {
  const payload = {
    scope: scope,
    format: format,
    csv: state.csv,
    name: state.profile ? state.profile.name : null,
    duplicates: state.preprocessDuplicates,
    missing: state.preprocessMissing,
    outliers: state.preprocessOutliers,
    scale: state.preprocessScale
  };
  if (scope === 'pipeline' && state.model) {
    payload.target = state.model.target;
    payload.task = state.model.task;
  }
  return payload;
};

/**
 * Ask the server to write the pipeline out as real source and hand it over.
 * The server re-runs the pass to measure it, so the header's accounting is
 * always the truth for the options on screen rather than a remembered number.
 */
async function exportCode(scope, format, button) {
  if (state.exportBusy) return;
  if (scope === 'pipeline' && !state.model) {
    showError('Run a model comparison first — the full pipeline export needs the target it should predict.');
    return;
  }
  state.exportBusy = true;
  if (button) button.disabled = true;
  try {
    const result = await api('/api/export', exportPayload(scope, format));
    downloadText(result.filename, result.content, result.mediaType);
    toast('Downloaded ' + result.filename + ' — ' + int(result.before.rows) + ' rows in, ' + int(result.after.rows) + ' out.');
  } catch (err) {
    showError(err.message);
  } finally {
    state.exportBusy = false;
    if (button && document.body.contains(button)) button.disabled = false;
  }
}

/** The two-button block that appears wherever a pipeline can leave the studio. */
function codeExportButtons(scope, lead) {
  const buttons = [['py', 'Python script', '.py'], ['ipynb', 'Notebook', '.ipynb']].map((opt) =>
    '<button class="button" data-export-code="' + opt[0] + '" data-export-scope="' + scope + '">' +
    icon('file') + esc(opt[1]) + '<span class="ext">' + opt[2] + '</span></button>').join('');
  return '<div class="code-exports"><p class="code-exports-lead">' + lead + '</p>' +
    '<div class="code-exports-buttons">' + buttons + '</div></div>';
}

function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.hidden = false;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { el.hidden = true; }, 3200);
}

/* ---------------------------------------------------------------- dialogs */

function openDialog(id) {
  const dialog = document.getElementById(id);
  if (dialog && typeof dialog.showModal === 'function') dialog.showModal();
}

function closeDialogs() {
  $$('dialog[open]').forEach((d) => d.close());
}

function readFile(file) {
  if (!file) return;
  $('#import-error').textContent = '';
  if (file.size > 8 * 1024 * 1024) {
    $('#import-error').textContent = 'That file is over 8 MB. Choose a smaller CSV.';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    closeDialogs();
    analyze(String(reader.result), file.name);
  };
  reader.onerror = () => { $('#import-error').textContent = 'That file could not be read.'; };
  reader.readAsText(file, 'utf-8');
}

/* ------------------------------------------------------------------ search */

const COMMANDS = [
  { label: 'Larger text', hint: 'Setting', run: () => applyTextSize('large') },
  { label: 'Default text size', hint: 'Setting', run: () => applyTextSize('default') },
  { label: 'Overview', hint: 'Page', page: 'overview' },
  { label: 'Data explorer', hint: 'Page', page: 'explorer' },
  { label: 'Discoveries', hint: 'Page', page: 'insights' },
  { label: 'Preprocess', hint: 'Page', page: 'preprocess' },
  { label: 'Model lab', hint: 'Page', page: 'models' },
  { label: 'Ask the data', hint: 'Page', page: 'ask' },
  { label: 'Reports', hint: 'Page', page: 'reports' },
  { label: 'Import a dataset', hint: 'Action', run: () => openDialog('import-dialog') },
  { label: 'Use the sample retail dataset', hint: 'Action', run: loadDemo },
  { label: 'Print or save as PDF', hint: 'Action', run: () => { navigate('reports'); window.setTimeout(() => window.print(), 350); } },
  { label: 'Download preview as CSV', hint: 'Action', run: () => { navigate('reports'); window.setTimeout(exportCsv, 350); } },
  { label: 'Export the cleaning pass as a Python script', hint: 'Export', run: () => exportCode('clean', 'py') },
  { label: 'Export the cleaning pass as a notebook', hint: 'Export', run: () => exportCode('clean', 'ipynb') },
  { label: 'Export the full pipeline as Python', hint: 'Export', run: () => exportCode('pipeline', 'py') },
  { label: 'Export the full pipeline as a notebook', hint: 'Export', run: () => exportCode('pipeline', 'ipynb') },
  { label: 'Meet the studio', hint: 'Action', run: () => openDialog('about-dialog') }
];

/** The reader's own text-size choice, kept for the next visit. */
function applyTextSize(size) {
  state.textSize = size === 'large' ? 'large' : 'default';
  if (state.textSize === 'large') {
    document.documentElement.setAttribute('data-text', 'large');
  } else {
    document.documentElement.removeAttribute('data-text');
  }
  $$('.text-size-option').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.textSize === state.textSize));
  });
  try {
    window.localStorage.setItem('datapilot.text', state.textSize);
  } catch (err) {
    // Private-mode or blocked storage: the choice simply does not outlive the tab.
  }
}

function renderCommands(term) {
  const query = (term || '').trim().toLowerCase();
  const matches = COMMANDS.filter((c) => !query || c.label.toLowerCase().indexOf(query) !== -1);
  const results = $('#command-results');
  if (!matches.length) {
    results.innerHTML = '<p class="card-subtitle" style="padding:6px 10px">Nothing matches that.</p>';
    return;
  }
  results.innerHTML = matches.map((c, i) =>
    '<button class="command-result" data-command="' + COMMANDS.indexOf(c) + '">' + icon('arrow-right') +
    '<span>' + esc(c.label) + '</span><span>' + esc(c.hint) + '</span></button>'
  ).join('');
  $$('.command-result', results).forEach((button) => {
    button.addEventListener('click', () => activateCommand(Number(button.dataset.command)));
  });
}

function activateCommand(index) {
  const command = COMMANDS[index];
  if (!command) return;
  closeDialogs();
  if (command.page) navigate(command.page);
  if (command.run) command.run();
}

/* -------------------------------------------------------------------- init */

function init() {
  hydrateIcons(document);

  let storedSize = null;
  try {
    storedSize = window.localStorage.getItem('datapilot.text');
  } catch (err) {
    storedSize = null;
  }
  applyTextSize(storedSize || 'default');
  $$('.text-size-option').forEach((button) => {
    button.addEventListener('click', () => applyTextSize(button.dataset.textSize));
  });

  $$('.nav-list a[data-page]').forEach((link) => {
    link.addEventListener('click', (event) => {
      event.preventDefault();
      navigate(link.dataset.page);
      $('#sidebar').classList.remove('open');
      $('#menu-button').setAttribute('aria-expanded', 'false');
    });
  });

  window.addEventListener('hashchange', () => {
    const page = window.location.hash.replace('#', '');
    if (PAGE_META[page]) {
      state.page = page;
      if (state.profile) render();
    }
  });

  const initial = window.location.hash.replace('#', '');
  if (PAGE_META[initial]) state.page = initial;

  $('#menu-button').addEventListener('click', (event) => {
    const open = $('#sidebar').classList.toggle('open');
    event.currentTarget.setAttribute('aria-expanded', open ? 'true' : 'false');
  });

  // Escape closes the drawer and hands focus back to its toggle. Dialogs keep
  // their own Escape behaviour, so leave those alone.
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !$('#sidebar').classList.contains('open')) return;
    if (document.querySelector('dialog[open]')) return;
    $('#sidebar').classList.remove('open');
    $('#menu-button').setAttribute('aria-expanded', 'false');
    $('#menu-button').focus();
  });

  $('#upload-button').addEventListener('click', () => openDialog('import-dialog'));
  $('#dataset-nav').addEventListener('click', () => navigate('explorer'));
  $('#reset-button').addEventListener('click', loadDemo);
  $('#help-button').addEventListener('click', () => openDialog('about-dialog'));
  $('#about-button').addEventListener('click', () => openDialog('about-dialog'));
  $('#workspace-info').addEventListener('click', () => openDialog('about-dialog'));
  $('#load-sample').addEventListener('click', () => { closeDialogs(); loadDemo(); });

  $$('[data-close]').forEach((button) => {
    button.addEventListener('click', () => {
      const dialog = button.closest('dialog');
      if (dialog) dialog.close();
    });
  });

  const commandButton = $('#command-button');
  commandButton.addEventListener('click', () => {
    openDialog('command-dialog');
    renderCommands('');
    $('#command-input').value = '';
    $('#command-input').focus();
  });

  $('#command-input').addEventListener('input', (event) => renderCommands(event.target.value));
  $('#command-input').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const first = $('.command-result');
    if (first) first.click();
  });

  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      commandButton.click();
    }
  });

  const input = $('#file-input');
  input.addEventListener('change', () => readFile(input.files[0]));

  const dropZone = $('#drop-zone');
  ['dragenter', 'dragover'].forEach((type) => {
    dropZone.addEventListener(type, (event) => {
      event.preventDefault();
      dropZone.classList.add('dragging');
    });
  });
  ['dragleave', 'drop'].forEach((type) => {
    dropZone.addEventListener(type, (event) => {
      event.preventDefault();
      dropZone.classList.remove('dragging');
    });
  });
  dropZone.addEventListener('drop', (event) => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) readFile(files[0]);
  });

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => {
      if (state.profile && !$('dialog[open]')) render();
    }, 250);
  });

  loadDemo();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
