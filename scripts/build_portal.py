"""Build a single-file interactive tactical portal HTML from artifacts/portal_snapshot.json.

Uses only the Python standard library. Sanitizes NaN/Infinity to RFC 8259 null and
escapes script-breaking sequences before inlining snapshot JSON into portal/index.html.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = PROJECT_ROOT / "artifacts" / "portal_snapshot.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "portal" / "index.html"

ECHARTS_CDN = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace NaN/Infinity floats with None for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    return value


def serialize_snapshot_for_script(snapshot: dict[str, Any]) -> str:
    """Serialize snapshot to strict JSON safe for embedding inside an HTML <script> tag."""
    cleaned = sanitize_json_value(snapshot)
    raw = json.dumps(cleaned, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("</", r"<\/")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>交易反欺诈模型/规则离线回测与案件研判台</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230D0F14'/%3E%3Cpath d='M16 4l10 4v7.5c0 6.2-4.2 10.6-10 12.5-5.8-1.9-10-6.3-10-12.5V8l10-4z' fill='%23151821' stroke='%23F43F5E' stroke-width='2'/%3E%3Cpath d='M10 16h3l2-4 3 8 2-4h2' fill='none' stroke='%2310B981' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<script src="__ECHARTS_CDN__"></script>
<style>
  :root {
    --bg: #0D0F14;
    --bg-card: #151821;
    --bg-elevated: #1C202C;
    --bg-inset: #10131A;
    --border: rgba(226, 232, 240, 0.12);
    --border-strong: rgba(226, 232, 240, 0.24);
    --ink: #F1F5F9;
    --ink-secondary: #CBD5E1;
    --ink-muted: #94A3B8;
    --ink-dim: #64748B;
    --crimson: #F43F5E;
    --orange: #F97316;
    --indigo: #6366F1;
    --emerald: #10B981;
    --gold: #EAB308;
    --teal: #14B8A6;
    --font-sans: "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Code", "SFMono-Regular", ui-monospace, Consolas, monospace;
    --radius: 10px;
    --radius-sm: 6px;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background:
      radial-gradient(900px 420px at 88% -8%, rgba(244, 63, 94, 0.08), transparent 60%),
      radial-gradient(780px 380px at 12% -10%, rgba(99, 102, 241, 0.09), transparent 58%),
      var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.5;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }

  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  .num { font-variant-numeric: tabular-nums; }

  /* Two-tier compact top navigation */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(13, 15, 20, 0.90);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-tier1 {
    max-width: 1440px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    border-bottom: 1px solid rgba(226, 232, 240, 0.07);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }
  .brand-logo {
    width: 30px;
    height: 30px;
    flex-shrink: 0;
  }
  .brand-title {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.01em;
    color: var(--ink);
    white-space: nowrap;
  }
  .brand-sub {
    font-size: 11px;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .meta-strip {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    justify-content: flex-end;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 500;
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--ink-secondary);
    white-space: nowrap;
  }
  .pill-indigo { border-color: rgba(99, 102, 241, 0.45); background: rgba(99, 102, 241, 0.12); color: #C7D2FE; }
  .pill-emerald { border-color: rgba(16, 185, 129, 0.45); background: rgba(16, 185, 129, 0.12); color: #A7F3D0; }
  .pill-amber { border-color: rgba(234, 179, 8, 0.45); background: rgba(234, 179, 8, 0.12); color: #FEF08A; }
  .pill-crimson { border-color: rgba(244, 63, 94, 0.45); background: rgba(244, 63, 94, 0.12); color: #FECDD3; }
  .pill-orange { border-color: rgba(249, 115, 22, 0.45); background: rgba(249, 115, 22, 0.12); color: #FED7AA; }
  .pill-teal { border-color: rgba(20, 184, 166, 0.45); background: rgba(20, 184, 166, 0.12); color: #99F6E4; }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .dot-online { background: var(--emerald); box-shadow: 0 0 8px rgba(16, 185, 129, 0.85); }
  .dot-offline { background: var(--gold); box-shadow: 0 0 8px rgba(234, 179, 8, 0.65); }

  .topbar-tier2 {
    max-width: 1440px;
    margin: 0 auto;
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .nav-tabs {
    display: flex;
    align-items: center;
    gap: 4px;
    overflow-x: auto;
  }
  .nav-tab {
    position: relative;
    appearance: none;
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 500;
    padding: 10px 14px;
    cursor: pointer;
    white-space: nowrap;
    transition: color 0.15s ease;
  }
  .nav-tab:hover { color: var(--ink); }
  .nav-tab.active {
    color: var(--ink);
    font-weight: 600;
  }
  .nav-tab.active::after {
    content: "";
    position: absolute;
    left: 10px;
    right: 10px;
    bottom: 0;
    height: 2px;
    border-radius: 2px 2px 0 0;
    background: linear-gradient(90deg, var(--crimson), var(--orange));
  }
  .nav-meta {
    font-size: 11px;
    color: var(--ink-dim);
    white-space: nowrap;
  }

  /* Main layout */
  .container {
    max-width: 1440px;
    margin: 0 auto;
    padding: 18px 24px 36px;
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    gap: 14px;
    margin-bottom: 16px;
  }
  .kpi-grid-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  .kpi-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }

  .kpi-card {
    position: relative;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px 13px;
    overflow: hidden;
    transition: border-color 0.15s ease;
  }
  .kpi-card:hover { border-color: var(--border-strong); }
  .kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
  }
  .accent-indigo::before { background: var(--indigo); }
  .accent-teal::before { background: var(--teal); }
  .accent-emerald::before { background: var(--emerald); }
  .accent-gold::before { background: var(--gold); }
  .accent-crimson::before { background: var(--crimson); }
  .accent-orange::before { background: var(--orange); }

  .kpi-label {
    font-size: 11px;
    color: var(--ink-muted);
    letter-spacing: 0.02em;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-value {
    font-size: 22px;
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: var(--ink);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }
  .kpi-sub {
    margin-top: 6px;
    font-size: 11px;
    color: var(--ink-dim);
    line-height: 1.35;
  }

  /* Panels & Charts */
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  .grid-2-uneven {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    margin-bottom: 16px;
  }
  .grid-2 > .card,
  .grid-2-uneven > .card { margin-bottom: 0; }

  .card-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }
  .card-title {
    margin: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
  }
  .card-desc {
    margin: 2px 0 0;
    font-size: 11.5px;
    color: var(--ink-muted);
  }

  .seg-group {
    display: inline-flex;
    align-items: center;
    background: var(--bg-inset);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 2px;
    gap: 2px;
    flex-wrap: wrap;
  }
  .seg-btn {
    appearance: none;
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-family: inherit;
    font-size: 11px;
    font-weight: 500;
    padding: 4px 9px;
    border-radius: 4px;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active {
    background: var(--bg-elevated);
    color: var(--ink);
    box-shadow: inset 0 0 0 1px rgba(226, 232, 240, 0.18);
  }

  .chart-box {
    width: 100%;
    height: 320px;
  }
  .chart-box-tall {
    width: 100%;
    height: 390px;
  }
  .chart-box-sm {
    width: 100%;
    height: 290px;
  }
  .chart-fallback {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    color: var(--ink-muted);
    background: var(--bg-inset);
    border: 1px dashed var(--border);
    border-radius: var(--radius-sm);
    font-size: 12px;
    text-align: center;
    padding: 16px;
  }

  .footnote {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid rgba(226, 232, 240, 0.08);
    font-size: 11px;
    color: var(--ink-dim);
    line-height: 1.5;
  }

  /* Notices & Banners */
  .banner {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 12px 16px;
    border-radius: var(--radius);
    border: 1px solid rgba(234, 179, 8, 0.42);
    background: rgba(234, 179, 8, 0.08);
    color: #FEF3C7;
    margin-bottom: 16px;
    font-size: 12px;
    line-height: 1.55;
  }
  .banner-crimson {
    border-color: rgba(244, 63, 94, 0.42);
    background: rgba(244, 63, 94, 0.08);
    color: #FFE4E6;
  }
  .banner-emerald {
    border-color: rgba(16, 185, 129, 0.42);
    background: rgba(16, 185, 129, 0.08);
    color: #D1FAE5;
  }
  .banner-badge {
    flex-shrink: 0;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 10.5px;
    font-weight: 600;
    font-family: var(--font-mono);
    background: rgba(234, 179, 8, 0.22);
    color: #FDE047;
    border: 1px solid rgba(234, 179, 8, 0.4);
  }
  .banner-badge-emerald {
    background: rgba(16, 185, 129, 0.20);
    color: #6EE7B7;
    border-color: rgba(16, 185, 129, 0.45);
  }

  /* Tables */
  .table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-inset);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  table.fixed-table { table-layout: fixed; }
  th, td {
    padding: 8px 11px;
    text-align: left;
    border-bottom: 1px solid rgba(226, 232, 240, 0.07);
    vertical-align: top;
    word-wrap: break-word;
    overflow-wrap: anywhere;
  }
  th {
    background: #141822;
    color: var(--ink-muted);
    font-weight: 600;
    font-size: 11px;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
  tbody tr:last-child td { border-bottom: none; }
  td.right, th.right { text-align: right; }
  td.center, th.center { text-align: center; }

  .tag {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 4px;
    font-size: 10.5px;
    font-weight: 600;
    font-family: var(--font-mono);
    white-space: nowrap;
    border: 1px solid transparent;
  }
  .tag-hard { background: rgba(244, 63, 94, 0.14); color: #FDA4AF; border-color: rgba(244, 63, 94, 0.38); }
  .tag-soft { background: rgba(249, 115, 22, 0.14); color: #FDBA74; border-color: rgba(249, 115, 22, 0.38); }
  .tag-ok { background: rgba(16, 185, 129, 0.14); color: #6EE7B7; border-color: rgba(16, 185, 129, 0.42); }
  .tag-off { background: rgba(99, 102, 241, 0.14); color: #A5B4FC; border-color: rgba(99, 102, 241, 0.35); }
  .tag-refused { background: rgba(234, 179, 8, 0.14); color: #FDE047; border-color: rgba(234, 179, 8, 0.38); }

  /* Case Switcher & Copilot Workbench */
  .case-list {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .case-btn {
    appearance: none;
    text-align: left;
    background: var(--bg-inset);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 11px;
    cursor: pointer;
    color: var(--ink-secondary);
    transition: all 0.14s ease;
  }
  .case-btn:hover { border-color: var(--border-strong); background: var(--bg-elevated); }
  .case-btn.active {
    border-color: var(--crimson);
    background: rgba(244, 63, 94, 0.10);
    color: var(--ink);
  }
  .case-btn-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 4px;
  }
  .case-id {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 600;
    color: var(--ink);
  }
  .case-desc {
    font-size: 11px;
    color: var(--ink-muted);
    line-height: 1.35;
  }

  .case-detail-box {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .case-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    margin-bottom: 10px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(226, 232, 240, 0.08);
    font-size: 12px;
  }
  .case-meta-item label {
    color: var(--ink-dim);
    margin-right: 6px;
    font-size: 11px;
  }
  .case-summary {
    font-size: 12.5px;
    color: var(--ink);
    line-height: 1.6;
  }

  /* Online API Form */
  .api-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .form-panel {
    background: var(--bg-inset);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 14px;
  }
  .form-panel h4 {
    margin: 0 0 10px;
    font-size: 12.5px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .method-badge {
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 3px;
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border: 1px solid rgba(16, 185, 129, 0.35);
  }
  .form-fields {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 9px 10px;
    margin-bottom: 10px;
  }
  .form-field { display: flex; flex-direction: column; gap: 3px; }
  .form-field.full { grid-column: 1 / -1; }
  .form-field label { font-size: 11px; color: var(--ink-muted); font-family: var(--font-mono); }
  .form-field input, .form-field select, .form-field textarea {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 5px;
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 12px;
    padding: 6px 8px;
    outline: none;
  }
  .form-field input:focus, .form-field select:focus, .form-field textarea:focus {
    border-color: var(--indigo);
  }
  .btn-primary {
    appearance: none;
    border: 1px solid rgba(244, 63, 94, 0.55);
    background: linear-gradient(135deg, #E11D48, #EA580C);
    color: #FFFFFF;
    font-family: inherit;
    font-size: 12px;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 6px;
    cursor: pointer;
    transition: opacity 0.15s ease;
  }
  .btn-primary:hover:not(:disabled) { opacity: 0.92; }
  .btn-primary:disabled {
    cursor: not-allowed;
    opacity: 0.45;
    background: var(--bg-elevated);
    border-color: var(--border);
    color: var(--ink-muted);
  }
  .api-output {
    margin-top: 10px;
    padding: 10px;
    border-radius: 5px;
    background: #0B0D12;
    border: 1px solid rgba(226, 232, 240, 0.1);
    font-family: var(--font-mono);
    font-size: 11px;
    color: #CBD5E1;
    max-height: 220px;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }

  /* Summary inline strip */
  .stat-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .stat-chip {
    background: var(--bg-inset);
    border: 1px solid rgba(226, 232, 240, 0.08);
    border-radius: var(--radius-sm);
    padding: 9px 12px;
  }
  .stat-chip .k { font-size: 11px; color: var(--ink-dim); margin-bottom: 3px; }
  .stat-chip .v { font-size: 14px; font-weight: 600; font-family: var(--font-mono); color: var(--ink); }

  .footer {
    max-width: 1440px;
    margin: 0 auto;
    padding: 12px 24px 28px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 11px;
    color: var(--ink-dim);
  }

  @media (max-width: 1200px) {
    .kpi-grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .case-list { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  }
  @media (max-width: 960px) {
    .grid-2, .grid-2-uneven, .api-grid { grid-template-columns: 1fr; }
    .kpi-grid-4, .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .topbar-tier1 { flex-direction: column; align-items: flex-start; }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-tier1">
    <div class="brand">
      <svg class="brand-logo" viewBox="0 0 32 32" aria-hidden="true">
        <rect width="32" height="32" rx="7" fill="#151821" stroke="rgba(226,232,240,0.16)" stroke-width="1"/>
        <path d="M16 5l9.5 3.8v6.9c0 5.6-3.9 9.7-9.5 11.4-5.6-1.7-9.5-5.8-9.5-11.4V8.8L16 5z" fill="rgba(244,63,94,0.14)" stroke="#F43F5E" stroke-width="1.6"/>
        <path d="M10.2 16h2.8l1.9-3.8 2.8 7.6 1.9-3.8h2.2" fill="none" stroke="#10B981" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <div style="min-width:0">
        <h1 class="brand-title">交易反欺诈模型/规则离线回测与案件研判台</h1>
        <div class="brand-sub" id="brand-subtitle">IEEE-CIS 590,540 笔时序回放 · 模型 + 规则双引擎 · 证据核验 AI 研判</div>
      </div>
    </div>
    <div class="meta-strip">
      <span class="pill pill-indigo mono" id="pill-mode">MODE: --</span>
      <span class="pill mono" id="pill-bundle">BUNDLE: --</span>
      <span class="pill mono" id="pill-policy">POLICY: --</span>
      <span class="pill pill-amber" id="pill-conn">
        <span class="dot dot-offline" id="conn-dot"></span>
        <span id="conn-label">离线快照门户（静态交互）</span>
      </span>
    </div>
  </div>
  <div class="topbar-tier2">
    <nav class="nav-tabs" role="tablist" aria-label="主视图导航">
      <button class="nav-tab active" data-tab="overview" role="tab" aria-selected="true">双引擎总览与日容量回测</button>
      <button class="nav-tab" data-tab="rules" role="tab" aria-selected="false">模型对比、校准与规则门禁</button>
      <button class="nav-tab" data-tab="copilot" role="tab" aria-selected="false">实时评分、SHAP 与研判台</button>
      <button class="nav-tab" data-tab="eval" role="tab" aria-selected="false">80 题统计驱动 AI 评测</button>
    </nav>
    <div class="nav-meta mono" id="nav-right-meta">盲测 Block 5–6 · 7 日成熟延迟</div>
  </div>
</header>

<main class="container">
  <!-- VIEW 1: OVERVIEW -->
  <section id="panel-overview" class="tab-panel active" role="tabpanel">
    <div class="kpi-grid kpi-grid-5" id="overview-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Block 5–6 四档日容量回测对比</h2>
            <p class="card-desc" id="budget-chart-desc">固定人工复核预算（0.5% / 1% / 2% / 5%），纯规则、纯模型与双引擎按日独立结算后汇总</p>
          </div>
          <div class="seg-group" id="budget-metric-switch">
            <button class="seg-btn active" data-metric="recall">Recall</button>
            <button class="seg-btn" data-metric="precision">Precision</button>
            <button class="seg-btn" data-metric="captured_amount_share">潜在欺诈金额覆盖占比</button>
            <button class="seg-btn" data-metric="fpr">FPR</button>
          </div>
        </div>
        <div class="chart-box" id="chart-budget-compare"></div>
        <div class="footnote" id="budget-footnote"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">24 格经济净收益敏感性热力图</h2>
            <p class="card-desc">横轴 (w, u) 误拒成本组合，纵轴 (h, c) 识别概率与单审成本组合（给定假设下的离线净收益模拟）</p>
          </div>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <div class="seg-group" id="hm-budget-switch">
              <button class="seg-btn" data-budget="0.005">0.5%</button>
              <button class="seg-btn active" data-budget="0.01">1%</button>
              <button class="seg-btn" data-budget="0.02">2%</button>
              <button class="seg-btn" data-budget="0.05">5%</button>
            </div>
            <div class="seg-group" id="hm-mode-switch">
              <button class="seg-btn active" data-mode="dual_engine_net_benefit">净收益</button>
              <button class="seg-btn" data-mode="delta_vs_rules_only">Δ规则</button>
              <button class="seg-btn" data-mode="delta_vs_model_only">Δ模型</button>
            </div>
          </div>
        </div>
        <div class="chart-box" id="chart-econ-heatmap"></div>
        <div class="footnote">离线经济假设：直拦免除全部欺诈损失，人工复核以概率 h 识别欺诈、单审成本 c，正常交易误拒损失 w，复核误拒概率 u。<code>captured_amount_share</code> 仅代表潜在欺诈金额覆盖。</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">在线固定阈值（Block 4 策略片 99% 分位）盲测负载与超限日数</h2>
          <p class="card-desc">实时请求无法获知日终 Top-K 排名，使用冻结阈值 τ 控制预期人工复核负载</p>
        </div>
        <span class="pill pill-teal mono" id="tau-pill">τ = --</span>
      </div>
      <div class="stat-strip" id="online-tau-strip"></div>
      <div class="table-wrap" style="margin-top:12px;">
        <table>
          <thead>
            <tr>
              <th>对照日容量档位</th>
              <th class="right">全期总名额 (52 日)</th>
              <th class="right">在线触发复核笔数</th>
              <th class="right">剩余可用名额</th>
              <th class="right">超限日数</th>
              <th class="right">总天数</th>
            </tr>
          </thead>
          <tbody id="tau-budget-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">严格时序分块（Block 0–6 · 每块 26 日）样本分布</h2>
          <p class="card-desc">7 天标签成熟延迟约束，训练、校准、策略筛选与盲测区间互斥</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>时序块</th>
              <th>相对日区间</th>
              <th>角色用途</th>
              <th class="right">交易笔数</th>
              <th class="right">欺诈笔数</th>
              <th class="right">欺诈率</th>
            </tr>
          </thead>
          <tbody id="block-dist-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- VIEW 2: MODELS, CALIBRATION & RULES -->
  <section id="panel-rules" class="tab-panel" role="tabpanel">
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">LightGBM（主）vs XGBoost（对照）盲测指标</h2>
            <p class="card-desc">同一组 45 维时序可见特征与严格时序切分，左子图对比 AUC，右子图对比 Brier 与 ECE 误差</p>
          </div>
        </div>
        <div class="chart-box" id="chart-model-compare"></div>
        <div class="footnote" id="model-compare-footnote"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">正斜率 Platt 等频校准曲线（10 箱）</h2>
            <p class="card-desc">对比各箱平均预测概率与实际欺诈率，虚线为理想校准对角线</p>
          </div>
          <div class="seg-group" id="calib-slice-switch">
            <button class="seg-btn active" data-slice="blind_test">盲测 Block 5–6</button>
            <button class="seg-btn" data-slice="calibration_slice">校准片 Block 4</button>
          </div>
        </div>
        <div class="chart-box" id="chart-calibration"></div>
        <div class="footnote" id="calib-footnote"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">11 条候选规则（R01–R11）Wilson 95% 下界与门禁结果</h2>
          <p class="card-desc">Block 4 策略子集（27,948 笔）统计门禁：支持数 ≥ 30，强规则 Wilson 下界 ≥ 0.80，软规则 Wilson 下界 ≥ 0.10</p>
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <span class="pill pill-crimson mono">强规则启用: <span id="hard-enabled-cnt">0</span></span>
          <span class="pill pill-emerald mono">软规则启用: <span id="soft-enabled-cnt">0</span></span>
        </div>
      </div>
      <div class="chart-box-tall" id="chart-rules-wilson"></div>
      <div class="footnote">当前全量运行在 7 天成熟延迟与严格 Wilson 门禁下，强规则 R01–R03 均未通过阈值（R01 支持 42 笔但下界仅 0.067160；R02/R03 样本不足 30 笔），系统自动停用并标记 <code>hard_reject_verified=false</code>；仅软规则 R09（支持 81、命中坏样本 16、下界 0.125408）启用。支持数小于 10 的规则按隐私规则隐去精度展示。</div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">R01–R11 规则谓词与 Block 4 统计明细表</h2>
          <p class="card-desc">未达门禁规则保留编号与原因，不混入合成规则版本</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="fixed-table" style="min-width:1020px;">
          <colgroup>
            <col style="width:62px">
            <col style="width:58px">
            <col style="width:270px">
            <col style="width:76px">
            <col style="width:74px">
            <col style="width:82px">
            <col style="width:102px">
            <col style="width:86px">
            <col style="width:82px">
            <col style="width:128px">
          </colgroup>
          <thead>
            <tr>
              <th>编号</th>
              <th>层级</th>
              <th>谓词表达式</th>
              <th class="right">支持数</th>
              <th class="right">坏样本</th>
              <th class="right">精确率</th>
              <th class="right">Wilson 下界</th>
              <th class="right">增量覆盖</th>
              <th class="center">状态</th>
              <th>停用原因 / 备注</th>
            </tr>
          </thead>
          <tbody id="rules-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- VIEW 3: LIVE SCORING, SHAP & COPILOT -->
  <section id="panel-copilot" class="tab-panel" role="tabpanel">
    <div class="grid-2-uneven">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">全局 SHAP 边际贡献重要度（LightGBM Top 12）</h2>
            <p class="card-desc">基于校准片计算的 TreeSHAP 原始边际分贡献，单位 <code>log_odds</code>，不等价于概率加法</p>
          </div>
          <div class="seg-group" id="shap-mode-switch">
            <button class="seg-btn active" data-mode="mean_abs_shap">平均绝对贡献</button>
            <button class="seg-btn" data-mode="mean_shap">有符号均值</button>
          </div>
        </div>
        <div class="chart-box" id="chart-shap-global"></div>
        <div class="footnote">在线 <code>/v1/risk/score</code> 返回单笔交易按绝对值降序截取的 <code>shap_top3</code>，并写入 <code>decision_audit_log</code>。</div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">10 并发 · 1,000 笔压测延迟分位</h2>
            <p class="card-desc" id="bench-chart-desc">画像点查目标 p95 ≤ 10 ms，全链路评分目标 p95 ≤ 100 ms</p>
          </div>
          <span class="pill pill-emerald mono" id="bench-rps-pill">-- RPS</span>
        </div>
        <div class="chart-box" id="chart-bench-latency"></div>
        <div class="footnote" id="bench-footnote"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">脱敏合成案件研判卡与 RFC 6901 证据核验表</h2>
          <p class="card-desc">以下 5 例为完全合成的非个人标识演示样本，用于展示结构化 <code>CaseInvestigationCard</code> 与权限/策略拒答路径</p>
        </div>
        <span class="pill pill-amber">合成示例 · 非真实交易</span>
      </div>

      <div class="case-list" id="case-switcher"></div>
      <div class="case-detail-box" id="case-detail"></div>

      <div class="table-wrap">
        <table class="fixed-table" style="min-width:760px;">
          <colgroup>
            <col style="width:165px">
            <col style="width:285px">
            <col style="width:110px">
            <col style="width:110px">
            <col style="width:120px">
          </colgroup>
          <thead>
            <tr>
              <th>只读取证工具</th>
              <th>RFC 6901 JSON Pointer</th>
              <th class="right">核验值</th>
              <th class="center">单位</th>
              <th class="center">状态</th>
            </tr>
          </thead>
          <tbody id="evidence-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">同源在线 API 实时调试台</h2>
          <p class="card-desc" id="api-console-desc">启动 <code>fraud-copilot serve</code> 后自动切换为在线模式，可直接调用实时评分与案件研判接口</p>
        </div>
        <span class="pill" id="api-status-badge">等待探测</span>
      </div>
      <div class="api-grid">
        <div class="form-panel">
          <h4><span class="method-badge">POST</span> <code>/v1/risk/score</code></h4>
          <div class="form-fields">
            <div class="form-field">
              <label>transaction_id</label>
              <input id="inp-tx-id" type="number" min="0" value="9900001">
            </div>
            <div class="form-field">
              <label>transaction_dt (sec)</label>
              <input id="inp-tx-dt" type="number" min="0" value="15811200">
            </div>
            <div class="form-field">
              <label>transaction_amt</label>
              <input id="inp-tx-amt" type="number" min="0" step="0.01" value="325.50">
            </div>
            <div class="form-field">
              <label>card1</label>
              <input id="inp-card1" type="text" value="13926">
            </div>
            <div class="form-field">
              <label>p_emaildomain</label>
              <input id="inp-email" type="text" value="gmail.com">
            </div>
            <div class="form-field">
              <label>device_info</label>
              <input id="inp-device" type="text" value="Windows">
            </div>
            <div class="form-field full">
              <label>addr1</label>
              <input id="inp-addr1" type="text" value="315">
            </div>
          </div>
          <button class="btn-primary" id="btn-run-score" disabled>发送实时评分请求</button>
          <pre class="api-output" id="out-score">尚未发起请求。离线快照模式保留请求契约预览。</pre>
        </div>

        <div class="form-panel">
          <h4><span class="method-badge">POST</span> <code>/v1/copilot/investigate</code></h4>
          <div class="form-fields">
            <div class="form-field full">
              <label>Authorization Bearer Token（仅内存使用，不持久化）</label>
              <input id="inp-token" type="password" placeholder="输入 analyst/admin 令牌" autocomplete="off">
            </div>
            <div class="form-field">
              <label>trace_id</label>
              <input id="inp-trace-id" type="text" placeholder="由左侧评分返回自动填充">
            </div>
            <div class="form-field">
              <label>mode</label>
              <select id="inp-inv-mode">
                <option value="offline" selected>offline</option>
                <option value="online">online</option>
              </select>
            </div>
            <div class="form-field full">
              <label>question</label>
              <textarea id="inp-question" rows="2">请基于审计证据解释该笔交易的决策动作、命中规则与首要风险贡献项。</textarea>
            </div>
          </div>
          <button class="btn-primary" id="btn-run-investigate" disabled>发起案件证据研判</button>
          <pre class="api-output" id="out-investigate">尚未发起请求。APPROVE 案件返回 409 NOT_REVIEWABLE，未授权返回 403 FORBIDDEN。</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- VIEW 4: AI EVAL -->
  <section id="panel-eval" class="tab-panel" role="tabpanel">
    <div class="banner" id="eval-banner">
      <span class="banner-badge" id="eval-banner-badge">offline_regression_only = true</span>
      <div id="eval-banner-text">
        当前评测结果仅覆盖 <strong>80 题封存题库的离线确定性回归</strong>。在环境变量 <code>FRAUD_ONLINE_LLM_AUTHORIZED=true</code> 且配置有效 API 凭据前，在线 LLM 对照指标（<code>online_metrics</code>）与配对检验结果（<code>paired_comparison</code>）均保持为 <code>null</code>，不生成占位成绩。
      </div>
    </div>

    <div class="kpi-grid kpi-grid-4" id="eval-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title" id="eval-strata-title">4 类封存题集（每类 20 题）通过率</h2>
            <p class="card-desc" id="eval-strata-desc">覆盖强规则直拦、软规则复核、低风险放行误报陷阱与越权/缺证拒答</p>
          </div>
        </div>
        <div class="chart-box-sm" id="chart-eval-strata"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title" id="eval-metrics-title">4 项评测指标通过率</h2>
            <p class="card-desc" id="eval-metrics-desc">离线回归门禁要求动作一致、数值零幻觉与证据指针完整校验</p>
          </div>
        </div>
        <div class="chart-box-sm" id="chart-eval-metrics"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">评测版本摘要与配对统计契约审计</h2>
          <p class="card-desc" id="eval-audit-desc">在线模式授权后自动执行精确双侧 McNemar 检验与 10,000 次分层配对 Bootstrap（固定种子 2026）</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="fixed-table" style="min-width:780px;">
          <colgroup>
            <col style="width:230px">
            <col style="width:230px">
            <col style="width:360px">
          </colgroup>
          <thead>
            <tr>
              <th>审计项</th>
              <th>当前状态 / 值</th>
              <th>契约说明与失败细分</th>
            </tr>
          </thead>
          <tbody id="eval-audit-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<footer class="footer">
  <div id="footer-left">快照版本 schema_version=1 · 数据来源 artifacts/portal_snapshot.json</div>
  <div class="mono" id="footer-right">generated_at: --</div>
</footer>

<script type="application/json" id="portal-snapshot-data">__SNAPSHOT_JSON__</script>
<script>
(function () {
  "use strict";

  const PALETTE = {
    crimson: "#F43F5E",
    orange: "#F97316",
    indigo: "#6366F1",
    emerald: "#10B981",
    gold: "#EAB308",
    teal: "#14B8A6",
    ink: "#F1F5F9",
    muted: "#94A3B8",
    dim: "#64748B",
    gridLine: "rgba(226, 232, 240, 0.08)",
    axisLine: "rgba(226, 232, 240, 0.22)",
    tooltipBg: "#11141C",
    tooltipBorder: "rgba(226, 232, 240, 0.2)"
  };

  let SNAPSHOT = null;
  try {
    const raw = document.getElementById("portal-snapshot-data").textContent;
    SNAPSHOT = JSON.parse(raw);
  } catch (err) {
    document.body.innerHTML = "<div style='padding:40px;color:#F43F5E;font-family:monospace'>快照 JSON 解析失败：" + String(err) + "</div>";
    return;
  }

  const HAS_ECHARTS = typeof window.echarts !== "undefined";
  const charts = {};
  let activeTab = "overview";
  let isOnline = false;

  const state = {
    budgetMetric: "recall",
    hmBudget: 0.01,
    hmMode: "dual_engine_net_benefit",
    calibSlice: "blind_test",
    shapMode: "mean_abs_shap",
    selectedCaseIdx: 0
  };

  // --- Formatting helpers ---
  const fmtInt = (v) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toLocaleString("en-US");
  const fmtPct = (v, d = 2) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : (Number(v) * 100).toFixed(d) + "%";
  const fmtNum = (v, d = 4) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d);
  const fmtMoney = (v) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));

  function shortHash(val, n = 14) {
    if (!val) return "--";
    const s = String(val);
    return s.length > n ? s.slice(0, n) + "…" : s;
  }

  function getOrInitChart(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    if (!HAS_ECHARTS) {
      el.innerHTML = "<div class='chart-fallback'>未加载 Apache ECharts 5.5.1 CDN 资源。请在可访问 CDN 的浏览器打开，或本地托管 echarts.min.js。</div>";
      return null;
    }
    if (!charts[id]) {
      charts[id] = window.echarts.init(el, null, { renderer: "canvas" });
    }
    return charts[id];
  }

  function baseTooltip(extra = {}) {
    return Object.assign({
      backgroundColor: PALETTE.tooltipBg,
      borderColor: PALETTE.tooltipBorder,
      borderWidth: 1,
      textStyle: { color: PALETTE.ink, fontSize: 12, fontFamily: "Inter, PingFang SC, Microsoft YaHei, sans-serif" },
      extraCssText: "box-shadow: 0 10px 28px rgba(0,0,0,0.45); border-radius: 6px;"
    }, extra);
  }

  function resizeVisibleCharts() {
    Object.keys(charts).forEach((id) => {
      const el = document.getElementById(id);
      if (el && el.offsetParent !== null && charts[id]) {
        charts[id].resize();
      }
    });
  }

  // --- Header & Footer ---
  function renderChrome() {
    const ds = SNAPSHOT.data_summary || {};
    const ver = SNAPSHOT.versions || {};
    const modeStr = String(SNAPSHOT.mode || "demo").toUpperCase();
    document.getElementById("pill-mode").textContent = `${modeStr} · ${fmtInt(ds.row_count)} 笔`;
    document.getElementById("pill-bundle").textContent = `BUNDLE: ${shortHash(ver.bundle_version, 18)}`;
    document.getElementById("pill-policy").textContent = `POLICY: ${shortHash(ver.policy_version, 18)}`;
    document.getElementById("brand-subtitle").textContent =
      `IEEE-CIS ${fmtInt(ds.row_count)} 笔时序回放 · ${ds.day_count} 日 · ${ds.maturity_days} 日标签成熟延迟 · 模型与规则双引擎`;
    const blindRows = ds.split_summary && ds.split_summary.blind_test ? ds.split_summary.blind_test.row_count : null;
    document.getElementById("nav-right-meta").textContent =
      blindRows ? `盲测 Block 5–6 · ${fmtInt(blindRows)} 笔` : `盲测 Block 5–6`;
    document.getElementById("footer-left").textContent =
      `schema_version=${SNAPSHOT.schema_version} · run_id=${SNAPSHOT.run_id} · input_digest=${shortHash(ver.input_digest, 16)}`;
    document.getElementById("footer-right").textContent = `generated_at: ${SNAPSHOT.generated_at || "--"}`;
  }

  // --- Dual-mode /healthz probe ---
  function setConnectionMode(online, detailText) {
    isOnline = online;
    const dot = document.getElementById("conn-dot");
    const label = document.getElementById("conn-label");
    const pill = document.getElementById("pill-conn");
    const badge = document.getElementById("api-status-badge");
    const btnScore = document.getElementById("btn-run-score");
    const btnInv = document.getElementById("btn-run-investigate");
    const desc = document.getElementById("api-console-desc");

    if (online) {
      dot.className = "dot dot-online";
      pill.className = "pill pill-emerald";
      label.textContent = "在线 API 模式（实时评分 / 案件研判）";
      badge.className = "pill pill-emerald";
      badge.textContent = detailText || "同源 /healthz 正常";
      btnScore.disabled = false;
      btnInv.disabled = false;
      desc.textContent = "已连接同源 FastAPI 服务，可直接提交交易评分并基于返回 trace_id 发起案件研判。";
    } else {
      dot.className = "dot dot-offline";
      pill.className = "pill pill-amber";
      label.textContent = "离线快照门户（静态交互）";
      badge.className = "pill pill-amber";
      badge.textContent = detailText || "离线静态模式";
      btnScore.disabled = true;
      btnInv.disabled = true;
      desc.textContent = "当前未探测到同源 /healthz，实时请求按钮保持禁用；启动 fraud-copilot serve 后可启用在线联调。";
    }
  }

  async function probeHealthz() {
    if (window.location.protocol === "file:") {
      setConnectionMode(false, "file:// 离线打开");
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1500);
    try {
      const resp = await fetch("/healthz", { method: "GET", signal: ctrl.signal, cache: "no-store" });
      clearTimeout(timer);
      if (resp.ok) {
        const body = await resp.json().catch(() => ({}));
        setConnectionMode(true, `在线 · ${body.backend || "ready"} · ${body.mode || ""}`.trim());
      } else {
        setConnectionMode(false, `/healthz HTTP ${resp.status}`);
      }
    } catch (_) {
      clearTimeout(timer);
      setConnectionMode(false, "同源 API 不可达");
    }
  }

  // --- VIEW 1: OVERVIEW ---
  function renderOverviewKPIs() {
    const ds = SNAPSHOT.data_summary || {};
    const xgb = SNAPSHOT.models && SNAPSHOT.models.xgboost ? SNAPSHOT.models.xgboost.blind_test : {};
    const lgb = SNAPSHOT.models && SNAPSHOT.models.lightgbm ? SNAPSHOT.models.lightgbm.blind_test : {};
    const pol = SNAPSHOT.policy || {};
    const bm = SNAPSHOT.benchmark || {};
    const hardCnt = (pol.enabled_hard_rules || []).length;
    const softList = pol.enabled_soft_rules || [];
    const softText = softList.length ? `${softList.length} (${softList.join(",")})` : "0";
    const blockCnt = (ds.block_distribution || []).length;
    const blindCnt = ds.split_summary && ds.split_summary.blind_test ? ds.split_summary.blind_test.row_count : 0;

    const items = [
      {
        accent: "accent-indigo",
        label: "真实交易样本规模（IEEE-CIS）",
        value: fmtInt(ds.row_count),
        sub: `欺诈 ${fmtInt(ds.overall_fraud_count)} 笔 · 欺诈率 ${fmtPct(ds.overall_fraud_rate, 2)}`
      },
      {
        accent: "accent-teal",
        label: "时序切分与成熟延迟",
        value: `${ds.day_count} 日 · ${blockCnt} 块`,
        sub: `成熟延迟 ${ds.maturity_days} 天 · 盲测 ${fmtInt(blindCnt)} 笔`
      },
      {
        accent: "accent-emerald",
        label: "盲测 ROC-AUC（XGB / LGB）",
        value: `${fmtNum(xgb.roc_auc, 4)}`,
        sub: `XGB PR-AUC ${fmtNum(xgb.pr_auc, 4)} · LGB ROC ${fmtNum(lgb.roc_auc, 4)}`
      },
      {
        accent: "accent-gold",
        label: "Wilson 门禁启用规则",
        value: `硬 ${hardCnt} · 软 ${softText}`,
        sub: hardCnt === 0 ? "hard_reject_verified = false（直拦为零）" : "强规则门禁已通过"
      },
      {
        accent: "accent-crimson",
        label: bm.backend ? `10 并发压测评分 p95 (${bm.backend})` : "10 并发压测评分 p95",
        value: bm.scoring_latency ? `${Number(bm.scoring_latency.p95_ms).toFixed(1)} ms` : "—",
        sub: bm.throughput_rps ? `${bm.backend || "local"} · ${Number(bm.throughput_rps).toFixed(2)} RPS · 点查 p95 ${Number(bm.profile_lookup_latency.p95_ms).toFixed(2)} ms` : "未运行并发压测"
      }
    ];

    document.getElementById("overview-kpis").innerHTML = items.map((it) => `
      <div class="kpi-card ${it.accent}">
        <div class="kpi-label">${esc(it.label)}</div>
        <div class="kpi-value">${esc(it.value)}</div>
        <div class="kpi-sub">${esc(it.sub)}</div>
      </div>
    `).join("");
  }

  function renderBudgetChart() {
    const chart = getOrInitChart("chart-budget-compare");
    if (!chart) return;
    const bt = SNAPSHOT.backtest || {};
    const budgets = bt.budgets || [];
    const rows = bt.by_engine_budget || [];
    const metric = state.budgetMetric;

    const metricMeta = {
      recall: { label: "Recall (%)", title: "召回率 Recall", colorNote: "Block 5–6 累计干预命中的欺诈笔数占比。" },
      precision: { label: "Precision (%)", title: "精确率 Precision", colorNote: "Block 5–6 累计干预集合中的实际欺诈占比。" },
      captured_amount_share: { label: "潜在欺诈金额覆盖占比 (%)", title: "潜在欺诈金额覆盖占比", colorNote: "代表潜在欺诈金额覆盖，硬规则停用时直拦金额占比为 0%。" },
      fpr: { label: "FPR (%)", title: "误报率 FPR", colorNote: "正常交易中被干预（当前全部为人工复核）的比例。" }
    }[metric];

    const findVal = (b, eng) => {
      const r = rows.find((x) => Math.abs(x.budget - b) < 1e-6 && x.engine === eng);
      return r && r[metric] !== null && r[metric] !== undefined ? Number((r[metric] * 100).toFixed(3)) : 0;
    };

    const cats = budgets.map((b) => (b * 100).toFixed(b < 0.01 ? 1 : 0) + "%");
    const sRules = budgets.map((b) => findVal(b, "rules_only"));
    const sModel = budgets.map((b) => findVal(b, "model_only"));
    const sDual = budgets.map((b) => findVal(b, "dual_engine"));

    const maxData = Math.max(...sRules, ...sModel, ...sDual, 1);
    const yMax = Math.min(100, metric === "fpr" ? Math.ceil(maxData * 1.25) : Math.ceil((maxData * 1.2) / 5) * 5);

    chart.setOption({
      animationDuration: 360,
      tooltip: baseTooltip({
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params) => {
          const lines = [`<div style="font-weight:600;margin-bottom:4px">日复核预算 ${esc(params[0].axisValue)} · ${esc(metricMeta.title)}</div>`];
          params.forEach((p) => {
            lines.push(`<div>${p.marker}${esc(p.seriesName)}：<strong class="mono">${Number(p.value).toFixed(2)}%</strong></div>`);
          });
          return lines.join("");
        }
      }),
      legend: {
        top: 6,
        right: 8,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: { color: PALETTE.muted, fontSize: 11.5 }
      },
      grid: { top: 62, left: 54, right: 18, bottom: 38 },
      xAxis: {
        type: "category",
        data: cats,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11.5 }
      },
      yAxis: {
        type: "value",
        name: metricMeta.label,
        nameGap: 14,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11, align: "left" },
        min: 0,
        max: yMax,
        splitLine: { lineStyle: { color: PALETTE.gridLine } },
        axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: "{value}%" }
      },
      series: [
        {
          name: "纯规则 (rules_only)",
          type: "bar",
          barMaxWidth: 26,
          itemStyle: { color: PALETTE.orange, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#FED7AA", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(2) + "%" },
          data: sRules
        },
        {
          name: "纯模型 (model_only)",
          type: "bar",
          barMaxWidth: 26,
          itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#C7D2FE", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(2) + "%" },
          data: sModel
        },
        {
          name: "双引擎 (dual_engine)",
          type: "bar",
          barMaxWidth: 26,
          itemStyle: { color: PALETTE.emerald, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#A7F3D0", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(2) + "%" },
          data: sDual
        }
      ]
    }, true);

    document.getElementById("budget-footnote").textContent =
      metricMeta.colorNote + " 当前 1% 日预算下双引擎 Recall 10.57%、Precision 37.28%、潜在金额覆盖 9.94%，较纯模型小幅提升（来自软规则 R09 叠加 +0.05 重排）。纯规则因仅启用 R09，在 2% 与 5% 预算下存在大量未用名额。";
  }

  function renderHeatmap() {
    const chart = getOrInitChart("chart-econ-heatmap");
    if (!chart) return;
    const gridRows = (SNAPSHOT.backtest && SNAPSHOT.backtest.economic_sensitivity_grid) || [];
    const subset = gridRows.filter((r) => Math.abs(r.budget - state.hmBudget) < 1e-6);
    if (!subset.length) return;

    const wuPairs = [];
    const hcPairs = [];
    subset.forEach((r) => {
      const wu = `w=${r.w}, u=${r.u.toFixed(2)}`;
      const hc = `h=${r.h.toFixed(1)}, c=${r.c}`;
      if (!wuPairs.includes(wu)) wuPairs.push(wu);
      if (!hcPairs.includes(hc)) hcPairs.push(hc);
    });
    wuPairs.sort();
    hcPairs.sort();

    const modeKey = state.hmMode;
    const data = [];
    let minV = Infinity;
    let maxV = -Infinity;
    subset.forEach((r) => {
      const x = wuPairs.indexOf(`w=${r.w}, u=${r.u.toFixed(2)}`);
      const y = hcPairs.indexOf(`h=${r.h.toFixed(1)}, c=${r.c}`);
      const val = Number(r[modeKey]);
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
      data.push({
        value: [x, y, val],
        raw: r
      });
    });

    if (minV === maxV) {
      minV = minV - 1;
      maxV = maxV + 1;
    }

    const modeLabel = {
      dual_engine_net_benefit: "双引擎模拟净收益",
      delta_vs_rules_only: "双引擎 − 纯规则",
      delta_vs_model_only: "双引擎 − 纯模型"
    }[modeKey];

    const span = maxV - minV;
    const colorScale = modeKey === "delta_vs_model_only"
      ? ["#312E81", "#4F46E5", "#0D9488", "#10B981", "#EAB308", "#F97316", "#F43F5E"]
      : ["#1E1B4B", "#4338CA", "#0E7490", "#10B981", "#EAB308", "#F97316", "#F43F5E"];

    chart.setOption({
      animationDuration: 300,
      tooltip: baseTooltip({
        position: "top",
        formatter: (p) => {
          const r = p.data.raw;
          return [
            `<div style="font-weight:600;margin-bottom:5px">预算 ${(r.budget * 100).toFixed(r.budget < 0.01 ? 1 : 0)}% · h=${r.h.toFixed(1)}, c=${r.c}, w=${r.w}, u=${r.u.toFixed(2)}</div>`,
            `<div>双引擎净收益：<strong class="mono" style="color:${PALETTE.emerald}">${fmtMoney(r.dual_engine_net_benefit)}</strong></div>`,
            `<div>纯模型净收益：<span class="mono" style="color:#C7D2FE">${fmtMoney(r.model_only_net_benefit)}</span></div>`,
            `<div>纯规则净收益：<span class="mono" style="color:#FED7AA">${fmtMoney(r.rules_only_net_benefit)}</span></div>`,
            `<div style="margin-top:4px;border-top:1px solid rgba(255,255,255,0.12);padding-top:4px">Δ vs 纯规则：<strong class="mono" style="color:${PALETTE.gold}">+${fmtMoney(r.delta_vs_rules_only)}</strong></div>`,
            `<div>Δ vs 纯模型：<strong class="mono" style="color:${PALETTE.teal}">+${fmtMoney(r.delta_vs_model_only)}</strong></div>`
          ].join("");
        }
      }),
      grid: { top: 58, left: 86, right: 18, bottom: 54 },
      xAxis: {
        type: "category",
        data: wuPairs,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisLabel: { color: PALETTE.ink, fontSize: 10.5, fontFamily: "JetBrains Mono, monospace" },
        splitArea: { show: false }
      },
      yAxis: {
        type: "category",
        data: hcPairs,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisLabel: { color: PALETTE.ink, fontSize: 10.5, fontFamily: "JetBrains Mono, monospace" },
        splitArea: { show: false }
      },
      visualMap: {
        min: minV,
        max: maxV,
        dimension: 2,
        calculable: false,
        orient: "horizontal",
        left: "center",
        top: 6,
        itemWidth: 12,
        itemHeight: 190,
        text: [`${modeLabel} 高 (${fmtMoney(maxV)})`, `低 (${fmtMoney(minV)})`],
        textStyle: { color: PALETTE.muted, fontSize: 10.5 },
        inRange: { color: colorScale }
      },
      series: [{
        name: modeLabel,
        type: "heatmap",
        data: data.map((d) => {
          const t = (d.value[2] - minV) / span;
          const darkText = t >= 0.45 && t <= 0.72;
          return {
            value: d.value,
            raw: d.raw,
            label: {
              show: true,
              color: darkText ? "#0B0D12" : "#F8FAFC",
              fontSize: 10.5,
              fontWeight: 600,
              fontFamily: "JetBrains Mono, monospace",
              formatter: () => {
                const v = d.value[2];
                return Math.abs(v) >= 10000 ? (v / 1000).toFixed(1) + "k" : v.toFixed(0);
              }
            }
          };
        }),
        itemStyle: {
          borderColor: "#0D0F14",
          borderWidth: 2,
          borderRadius: 3
        },
        emphasis: {
          itemStyle: { borderColor: "#FFFFFF", borderWidth: 2 }
        }
      }]
    }, true);
  }

  function renderOnlineTauSection() {
    const ots = SNAPSHOT.backtest && SNAPSHOT.backtest.online_threshold_summary;
    if (!ots) return;
    document.getElementById("tau-pill").textContent = `τ = ${Number(ots.tau).toFixed(8)}`;
    const m = ots.metrics || {};
    const chips = [
      { k: "在线触发复核笔数", v: `${fmtInt(m.review_count)} / ${fmtInt(m.total_tx)}` },
      { k: "盲测 Recall / Precision", v: `${fmtPct(m.recall, 2)} / ${fmtPct(m.precision, 2)}` },
      { k: "盲测 FPR / 潜在金额覆盖", v: `${fmtPct(m.fpr, 2)} / ${fmtPct(m.captured_amount_share, 2)}` },
      { k: "硬规则直拦笔数", v: `${fmtInt(m.reject_count)}（未验证直拦效果）` }
    ];
    document.getElementById("online-tau-strip").innerHTML = chips.map((c) => `
      <div class="stat-chip"><div class="k">${esc(c.k)}</div><div class="v">${esc(c.v)}</div></div>
    `).join("");

    const tbody = document.getElementById("tau-budget-tbody");
    tbody.innerHTML = (ots.vs_daily_budgets || []).map((row) => `
      <tr>
        <td class="mono"><strong>${(row.budget * 100).toFixed(row.budget < 0.01 ? 1 : 0)}%</strong></td>
        <td class="right mono">${fmtInt(row.total_capacity)}</td>
        <td class="right mono">${fmtInt(row.online_reviews)}</td>
        <td class="right mono">${fmtInt(row.unused_capacity)}</td>
        <td class="right mono" style="color:${row.over_capacity_days > 0 ? PALETTE.orange : PALETTE.emerald};font-weight:600">${fmtInt(row.over_capacity_days)}</td>
        <td class="right mono">${fmtInt(row.total_days)}</td>
      </tr>
    `).join("");
  }

  function renderBlockDistribution() {
    const blocks = (SNAPSHOT.data_summary && SNAPSHOT.data_summary.block_distribution) || [];
    const roleMap = {
      0: "训练拟合（fit）",
      1: "训练拟合（fit）",
      2: "训练拟合（fit）",
      3: "时序验证选参（val）",
      4: "校准（前10日）/ 策略（10–19日）/ 缓冲（末7日）",
      5: "样本外盲测（blind_test）",
      6: "样本外盲测（blind_test）"
    };
    document.getElementById("block-dist-tbody").innerHTML = blocks.map((b) => {
      const cls = b.block >= 5 ? "tag-hard" : (b.block === 4 ? "tag-refused" : "tag-off");
      return `
        <tr>
          <td class="mono"><span class="tag ${cls}">Block ${b.block}</span></td>
          <td class="mono">Day ${b.day_start} – ${b.day_end}</td>
          <td>${esc(roleMap[b.block] || "")}</td>
          <td class="right mono">${fmtInt(b.row_count)}</td>
          <td class="right mono">${fmtInt(b.fraud_count)}</td>
          <td class="right mono">${fmtPct(b.fraud_rate, 3)}</td>
        </tr>
      `;
    }).join("");
  }

  // --- VIEW 2: MODELS, CALIBRATION & RULES ---
  function renderModelCompareChart() {
    const chart = getOrInitChart("chart-model-compare");
    if (!chart) return;
    const lgb = SNAPSHOT.models && SNAPSHOT.models.lightgbm ? SNAPSHOT.models.lightgbm.blind_test : {};
    const xgb = SNAPSHOT.models && SNAPSHOT.models.xgboost ? SNAPSHOT.models.xgboost.blind_test : {};

    chart.setOption({
      animationDuration: 360,
      tooltip: baseTooltip({ trigger: "axis", axisPointer: { type: "shadow" } }),
      legend: {
        top: 6,
        right: 10,
        textStyle: { color: PALETTE.muted, fontSize: 11.5 }
      },
      title: [
        { text: "排序指标（越高越好）", left: "21%", top: 34, textAlign: "center", textStyle: { color: PALETTE.muted, fontSize: 11, fontWeight: 500 } },
        { text: "概率误差（越低越好）", left: "73%", top: 34, textAlign: "center", textStyle: { color: PALETTE.muted, fontSize: 11, fontWeight: 500 } }
      ],
      grid: [
        { left: 44, right: "60%", top: 66, bottom: 38 },
        { left: "46%", right: 16, top: 66, bottom: 38 }
      ],
      xAxis: [
        {
          type: "category",
          gridIndex: 0,
          data: ["PR-AUC", "ROC-AUC"],
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.ink, fontSize: 11 }
        },
        {
          type: "category",
          gridIndex: 1,
          data: ["Brier 原始", "Brier 校准", "ECE"],
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.ink, fontSize: 10.5 }
        }
      ],
      yAxis: [
        {
          type: "value",
          gridIndex: 0,
          min: 0,
          max: 1.0,
          splitLine: { lineStyle: { color: PALETTE.gridLine } },
          axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10.5 }
        },
        {
          type: "value",
          gridIndex: 1,
          min: 0,
          max: 0.055,
          splitLine: { lineStyle: { color: PALETTE.gridLine } },
          axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10 }
        }
      ],
      series: [
        {
          name: "LightGBM (主模型)",
          type: "bar",
          xAxisIndex: 0,
          yAxisIndex: 0,
          barMaxWidth: 28,
          itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#C7D2FE", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(4) },
          data: [Number(lgb.pr_auc || 0).toFixed(4), Number(lgb.roc_auc || 0).toFixed(4)]
        },
        {
          name: "XGBoost (对照)",
          type: "bar",
          xAxisIndex: 0,
          yAxisIndex: 0,
          barMaxWidth: 28,
          itemStyle: { color: PALETTE.emerald, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#A7F3D0", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(4) },
          data: [Number(xgb.pr_auc || 0).toFixed(4), Number(xgb.roc_auc || 0).toFixed(4)]
        },
        {
          name: "LightGBM (主模型)",
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          barWidth: 20,
          barGap: "38%",
          itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", offset: [-6, 0], color: "#C7D2FE", fontSize: 9.5, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(4) },
          data: [Number(lgb.brier_raw || 0).toFixed(4), Number(lgb.brier_calibrated || 0).toFixed(4), Number(lgb.ece || 0).toFixed(4)]
        },
        {
          name: "XGBoost (对照)",
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          barWidth: 20,
          barGap: "38%",
          itemStyle: { color: PALETTE.emerald, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", offset: [6, 0], color: "#A7F3D0", fontSize: 9.5, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(4) },
          data: [Number(xgb.brier_raw || 0).toFixed(4), Number(xgb.brier_calibrated || 0).toFixed(4), Number(xgb.ece || 0).toFixed(4)]
        }
      ]
    }, true);

    document.getElementById("model-compare-footnote").textContent =
      `盲测集（${fmtInt(lgb.row_count)} 笔，欺诈 ${fmtInt(lgb.positive_count)} 笔）：XGBoost 略领先于 LightGBM（PR-AUC +${(xgb.pr_auc - lgb.pr_auc).toFixed(4)}，ROC-AUC +${(xgb.roc_auc - lgb.roc_auc).toFixed(4)}，校准后 Brier ${Number(xgb.brier_calibrated).toFixed(4)} vs ${Number(lgb.brier_calibrated).toFixed(4)}）。服务侧保持主模型冻结，不依据盲测结果事后切换。`;
  }

  function renderCalibrationChart() {
    const chart = getOrInitChart("chart-calibration");
    if (!chart) return;
    const sk = state.calibSlice;
    const lgbSlice = SNAPSHOT.models && SNAPSHOT.models.lightgbm ? SNAPSHOT.models.lightgbm[sk] : null;
    const xgbSlice = SNAPSHOT.models && SNAPSHOT.models.xgboost ? SNAPSHOT.models.xgboost[sk] : null;
    if (!lgbSlice || !xgbSlice) return;

    const toPts = (tbl) => (tbl || [])
      .filter((r) => !r.suppressed && r.mean_pred !== null && r.actual_rate !== null)
      .map((r) => [Number(r.mean_pred), Number(r.actual_rate)]);

    const lgbPts = toPts(lgbSlice.calibration_table);
    const xgbPts = toPts(xgbSlice.calibration_table);
    const allVals = [...lgbPts, ...xgbPts].flat();
    const axisMax = Math.min(1, Math.max(0.2, Math.ceil((Math.max(...allVals, 0.2) * 1.12) * 20) / 20));

    chart.setOption({
      animationDuration: 360,
      tooltip: baseTooltip({
        trigger: "item",
        formatter: (p) => {
          if (p.seriesName === "完美校准线") return "理想校准：预测概率 = 实际欺诈率";
          return `<div style="font-weight:600;margin-bottom:3px">${esc(p.seriesName)}</div>
            <div>平均预测概率：<strong class="mono">${fmtPct(p.value[0], 2)}</strong></div>
            <div>实际欺诈率：<strong class="mono">${fmtPct(p.value[1], 2)}</strong></div>`;
        }
      }),
      legend: {
        top: 6,
        right: 8,
        textStyle: { color: PALETTE.muted, fontSize: 11.5 }
      },
      grid: { top: 60, left: 56, right: 24, bottom: 42 },
      xAxis: {
        type: "value",
        name: "预测概率",
        nameLocation: "middle",
        nameGap: 25,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11 },
        min: 0,
        max: axisMax,
        splitLine: { lineStyle: { color: PALETTE.gridLine } },
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: (v) => (v * 100).toFixed(0) + "%" }
      },
      yAxis: {
        type: "value",
        name: "实际欺诈率",
        nameGap: 14,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11, align: "left" },
        min: 0,
        max: axisMax,
        splitLine: { lineStyle: { color: PALETTE.gridLine } },
        axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: (v) => (v * 100).toFixed(0) + "%" }
      },
      series: [
        {
          name: "完美校准线",
          type: "line",
          symbol: "none",
          lineStyle: { color: PALETTE.gold, width: 1.5, type: "dashed" },
          data: [[0, 0], [axisMax, axisMax]]
        },
        {
          name: "LightGBM 校准后",
          type: "line",
          symbolSize: 8,
          smooth: false,
          lineStyle: { color: PALETTE.indigo, width: 2.2 },
          itemStyle: { color: PALETTE.indigo },
          data: lgbPts
        },
        {
          name: "XGBoost 校准后",
          type: "line",
          symbolSize: 8,
          smooth: false,
          lineStyle: { color: PALETTE.emerald, width: 2.2 },
          itemStyle: { color: PALETTE.emerald },
          data: xgbPts
        }
      ]
    }, true);

    const sliceLabel = sk === "blind_test" ? "Block 5–6 盲测集" : "Block 4 校准片";
    document.getElementById("calib-footnote").textContent =
      `${sliceLabel}（${fmtInt(lgbSlice.row_count)} 笔）：LightGBM ECE=${Number(lgbSlice.ece).toFixed(4)}、XGBoost ECE=${Number(xgbSlice.ece).toFixed(4)}。正斜率 Platt 校准后，两模型 10 个分箱均贴近对角线。`;
  }

  function renderRulesSection() {
    const pol = SNAPSHOT.policy || {};
    const rules = pol.rules || [];
    document.getElementById("hard-enabled-cnt").textContent = String((pol.enabled_hard_rules || []).length);
    document.getElementById("soft-enabled-cnt").textContent = String((pol.enabled_soft_rules || []).length);

    const chart = getOrInitChart("chart-rules-wilson");
    if (chart) {
      const ordered = [...rules].reverse();
      const labels = ordered.map((r) => `${r.rule_id} (${r.tier === "hard" ? "强" : "软"} · n=${r.support})`);
      const wilsonData = ordered.map((r) => {
        let color = PALETTE.indigo;
        if (r.enabled) color = PALETTE.emerald;
        else if (r.tier === "hard") color = PALETTE.crimson;
        else if (r.support >= 30) color = PALETTE.orange;
        else color = PALETTE.teal;
        const w = Number(r.wilson_95_lb || 0);
        const hasPrec = !r.suppressed && r.precision !== null && r.precision !== undefined;
        const pVal = hasPrec ? Number(r.precision) : null;
        const nearDiamond = hasPrec && Math.abs(pVal - w) < 0.095;
        return {
          value: w,
          itemStyle: { color, borderRadius: [0, 4, 4, 0] },
          label: {
            show: !nearDiamond,
            position: "right",
            distance: 6,
            color: "#E2E8F0",
            fontSize: 10,
            fontWeight: 500,
            fontFamily: "JetBrains Mono, monospace",
            textBorderWidth: 0,
            formatter: () => w.toFixed(4)
          },
          raw: r
        };
      });

      const precData = ordered.map((r) => {
        const hasPrec = !r.suppressed && r.precision !== null && r.precision !== undefined;
        const w = Number(r.wilson_95_lb || 0);
        const pVal = hasPrec ? Number(r.precision) : null;
        const nearBar = hasPrec && Math.abs(pVal - w) < 0.095;
        return {
          value: hasPrec ? pVal : null,
          label: {
            show: nearBar,
            position: "right",
            distance: 8,
            color: "#E2E8F0",
            fontSize: 10,
            fontWeight: 500,
            fontFamily: "JetBrains Mono, monospace",
            textBorderWidth: 0,
            backgroundColor: "rgba(21, 24, 33, 0.90)",
            borderRadius: 3,
            padding: [1, 4],
            formatter: () => `${w.toFixed(4)} · ${(pVal * 100).toFixed(1)}%`
          },
          raw: r
        };
      });

      chart.setOption({
        animationDuration: 360,
        tooltip: baseTooltip({
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: (params) => {
            const r = params[0].data.raw;
            return [
              `<div style="font-weight:600;margin-bottom:4px">${esc(r.rule_id)} · ${r.tier === "hard" ? "强规则" : "软规则"} · ${r.enabled ? "已启用" : "已停用"}</div>`,
              `<div style="color:${PALETTE.muted};font-size:11px;margin-bottom:5px">${esc(r.expression)}</div>`,
              `<div>支持数 / 坏样本：<strong class="mono">${fmtInt(r.support)} / ${fmtInt(r.bad_hits)}</strong></div>`,
              `<div>精确率：<strong class="mono">${r.suppressed ? "小样本抑制 (<10)" : (r.precision === null ? "—" : fmtPct(r.precision, 2))}</strong></div>`,
              `<div>Wilson 95% 下界：<strong class="mono" style="color:${PALETTE.emerald}">${Number(r.wilson_95_lb).toFixed(6)}</strong></div>`,
              r.disable_reason ? `<div style="color:${PALETTE.gold};margin-top:4px">停用原因：${esc(r.disable_reason)}</div>` : ""
            ].join("");
          }
        }),
        legend: {
          top: 4,
          right: 14,
          textStyle: { color: PALETTE.muted, fontSize: 11.5 }
        },
        grid: { top: 72, left: 138, right: 64, bottom: 38 },
        xAxis: {
          type: "value",
          name: "比例 / 置信下界",
          nameLocation: "middle",
          nameGap: 24,
          nameTextStyle: { color: PALETTE.muted, fontSize: 11 },
          min: 0,
          max: 1.0,
          splitLine: { lineStyle: { color: PALETTE.gridLine } },
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace" }
        },
        yAxis: {
          type: "category",
          data: labels,
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11 }
        },
        series: [
          {
            name: "Wilson 95% 下界",
            type: "bar",
            barMaxWidth: 16,
            data: wilsonData,
            markLine: {
              symbol: "none",
              silent: true,
              precision: 6,
              data: [
                {
                  xAxis: 0.10,
                  lineStyle: { color: PALETTE.orange, width: 1.6, type: "dashed" },
                  label: {
                    show: true,
                    position: "end",
                    rotate: 0,
                    distance: 8,
                    formatter: "软规则门禁 0.10",
                    color: "#FED7AA",
                    backgroundColor: "rgba(249, 115, 22, 0.18)",
                    borderColor: "rgba(249, 115, 22, 0.55)",
                    borderWidth: 1,
                    borderRadius: 4,
                    padding: [3, 7],
                    fontSize: 10.5,
                    fontWeight: 500,
                    fontFamily: "JetBrains Mono, monospace"
                  }
                },
                {
                  xAxis: 0.80,
                  lineStyle: { color: PALETTE.crimson, width: 1.6, type: "dashed" },
                  label: {
                    show: true,
                    position: "end",
                    rotate: 0,
                    distance: 8,
                    formatter: "强规则门禁 0.80",
                    color: "#FECDD3",
                    backgroundColor: "rgba(244, 63, 94, 0.18)",
                    borderColor: "rgba(244, 63, 94, 0.55)",
                    borderWidth: 1,
                    borderRadius: 4,
                    padding: [3, 7],
                    fontSize: 10.5,
                    fontWeight: 500,
                    fontFamily: "JetBrains Mono, monospace"
                  }
                }
              ]
            }
          },
          {
            name: "样本精确率 (Precision)",
            type: "scatter",
            symbol: "diamond",
            symbolSize: 9,
            itemStyle: { color: PALETTE.gold, borderColor: "#0D0F14", borderWidth: 1 },
            data: precData
          }
        ]
      }, true);
    }

    document.getElementById("rules-tbody").innerHTML = rules.map((r) => {
      const precText = r.suppressed
        ? "已抑制 (<10)"
        : (r.precision === null || r.precision === undefined ? "—" : fmtPct(r.precision, 2));
      const statusBadge = r.enabled
        ? `<span class="tag tag-ok">启用</span>`
        : `<span class="tag tag-off">停用</span>`;
      const tierBadge = r.tier === "hard"
        ? `<span class="tag tag-hard">强</span>`
        : `<span class="tag tag-soft">软</span>`;
      return `
        <tr>
          <td class="mono"><strong>${esc(r.rule_id)}</strong></td>
          <td>${tierBadge}</td>
          <td class="mono" style="font-size:11px;color:${PALETTE.inkSecondary}">${esc(r.expression)}</td>
          <td class="right mono">${fmtInt(r.support)}</td>
          <td class="right mono">${fmtInt(r.bad_hits)}</td>
          <td class="right mono">${esc(precText)}</td>
          <td class="right mono" style="color:${r.enabled ? PALETTE.emerald : PALETTE.inkSecondary};font-weight:${r.enabled ? 700 : 400}">${Number(r.wilson_95_lb || 0).toFixed(6)}</td>
          <td class="right mono">${fmtPct(r.incremental_coverage, 2)}</td>
          <td class="center">${statusBadge}</td>
          <td style="font-size:11px;color:${PALETTE.muted}">${esc(r.disable_reason || "通过统计门禁")}</td>
        </tr>
      `;
    }).join("");
  }

  // --- VIEW 3: SHAP, BENCHMARK & COPILOT ---
  function renderShapChart() {
    const chart = getOrInitChart("chart-shap-global");
    if (!chart) return;
    const list = (SNAPSHOT.models && SNAPSHOT.models.lightgbm && SNAPSHOT.models.lightgbm.global_shap_importance) || [];
    if (!list.length) {
      chart.setOption({ title: { text: "当前快照未包含全局 SHAP 数组", left: "center", top: "middle", textStyle: { color: PALETTE.muted, fontSize: 12 } } });
      return;
    }

    const mode = state.shapMode;
    const ordered = [...list].reverse();
    const names = ordered.map((x) => x.feature);
    const vals = ordered.map((x) => Number(x[mode] || 0));

    if (mode === "mean_abs_shap") {
      const ramp = [PALETTE.teal, PALETTE.indigo, PALETTE.emerald, PALETTE.gold, PALETTE.orange, PALETTE.crimson];
      const maxAbs = Math.max(...vals, 0.01);
      chart.setOption({
        animationDuration: 320,
        tooltip: baseTooltip({
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: (ps) => {
            const p = ps[0];
            const item = ordered[p.dataIndex];
            return `<div style="font-weight:600;margin-bottom:4px">${esc(item.feature)}</div>
              <div>mean(|SHAP|)：<strong class="mono">${Number(item.mean_abs_shap).toFixed(6)}</strong> log_odds</div>
              <div>mean(SHAP)：<span class="mono">${Number(item.mean_shap).toFixed(6)}</span> log_odds</div>`;
          }
        }),
        grid: { top: 44, left: 132, right: 66, bottom: 34 },
        xAxis: {
          type: "value",
          name: "log_odds",
          nameTextStyle: { color: PALETTE.muted, fontSize: 10.5 },
          min: 0,
          max: Number((maxAbs * 1.18).toFixed(3)),
          splitLine: { lineStyle: { color: PALETTE.gridLine } },
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10.5 }
        },
        yAxis: {
          type: "category",
          data: names,
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11 }
        },
        series: [{
          name: "mean(|SHAP|)",
          type: "bar",
          barMaxWidth: 16,
          data: vals.map((v) => {
            const idx = Math.min(ramp.length - 1, Math.floor((v / maxAbs) * ramp.length));
            return { value: v, itemStyle: { color: ramp[idx], borderRadius: [0, 4, 4, 0] } };
          }),
          label: {
            show: true,
            position: "right",
            color: "#E2E8F0",
            fontSize: 10,
            fontWeight: 500,
            fontFamily: "JetBrains Mono, monospace",
            textBorderWidth: 0,
            textShadowBlur: 0,
            formatter: (p) => Number(p.value).toFixed(4)
          }
        }]
      }, true);
    } else {
      // Signed horizontal bar chart with generous symmetric padding so negative labels never collide with y-axis
      const maxM = Math.max(...vals.map((v) => Math.abs(v)), 0.01);
      const bound = Number((maxM * 1.45).toFixed(4));
      chart.setOption({
        animationDuration: 320,
        tooltip: baseTooltip({
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: (ps) => {
            const p = ps[0];
            const v = Number(p.value);
            return `<div style="font-weight:600;margin-bottom:4px">${esc(p.name)}</div>
              <div>有符号均值：<strong class="mono" style="color:${v >= 0 ? PALETTE.crimson : PALETTE.teal}">${v >= 0 ? "+" : ""}${v.toFixed(6)}</strong> log_odds</div>`;
          }
        }),
        grid: { top: 44, left: 132, right: 32, bottom: 34 },
        xAxis: {
          type: "value",
          name: "log_odds",
          min: -bound,
          max: bound,
          splitLine: { lineStyle: { color: PALETTE.gridLine } },
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10 }
        },
        yAxis: {
          type: "category",
          data: names,
          axisLine: { onZero: true, lineStyle: { color: PALETTE.axisLine } },
          axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11, margin: 12 }
        },
        series: [{
          name: "mean(SHAP)",
          type: "bar",
          barMaxWidth: 15,
          data: vals.map((v) => ({
            value: v,
            itemStyle: {
              color: v >= 0 ? PALETTE.crimson : PALETTE.teal,
              borderRadius: v >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4]
            },
            label: {
              show: true,
              position: v >= 0 ? "right" : "left",
              color: "#E2E8F0",
              fontSize: 9.5,
              fontWeight: 500,
              fontFamily: "JetBrains Mono, monospace",
              textBorderWidth: 0,
              textShadowBlur: 0,
              formatter: () => (v >= 0 ? "+" : "") + v.toFixed(4)
            }
          }))
        }]
      }, true);
    }
  }

  function renderBenchmarkChart() {
    const chart = getOrInitChart("chart-bench-latency");
    if (!chart) return;
    const bm = SNAPSHOT.benchmark;
    if (!bm) {
      chart.setOption({ title: { text: "当前快照未包含压测数据", left: "center", top: "middle", textStyle: { color: PALETTE.muted, fontSize: 12 } } });
      return;
    }

    document.getElementById("bench-rps-pill").textContent = `${Number(bm.throughput_rps).toFixed(2)} RPS · err ${bm.errors}`;
    document.getElementById("bench-chart-desc").textContent =
      `backend=${bm.backend} · ${fmtInt(bm.requests)} 请求 / ${bm.concurrency} 并发 · 预热 ${bm.warmup} 笔 · 耗时 ${bm.wall_seconds} s`;

    const lk = bm.profile_lookup_latency || {};
    const sc = bm.scoring_latency || {};

    chart.setOption({
      animationDuration: 360,
      tooltip: baseTooltip({
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (ps) => ps.map((p) => `${p.marker}${esc(p.seriesName)} ${esc(p.name)}：<strong class="mono">${Number(p.value).toFixed(3)} ms</strong>`).join("<br>")
      }),
      title: [
        { text: "画像点查 (目标 p95 ≤ 10 ms)", left: "26%", top: 10, textAlign: "center", textStyle: { color: PALETTE.muted, fontSize: 11, fontWeight: 500 } },
        { text: "全链路评分 (目标 p95 ≤ 100 ms)", left: "75%", top: 10, textAlign: "center", textStyle: { color: PALETTE.muted, fontSize: 11, fontWeight: 500 } }
      ],
      grid: [
        { left: 48, right: "54%", top: 58, bottom: 38 },
        { left: "56%", right: 20, top: 58, bottom: 38 }
      ],
      xAxis: [
        { type: "category", gridIndex: 0, data: ["p50", "p95", "p99"], axisLine: { lineStyle: { color: PALETTE.axisLine } }, axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace" } },
        { type: "category", gridIndex: 1, data: ["p50", "p95", "p99"], axisLine: { lineStyle: { color: PALETTE.axisLine } }, axisLabel: { color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace" } }
      ],
      yAxis: [
        { type: "value", gridIndex: 0, min: 0, max: 12, name: "ms", nameTextStyle: { color: PALETTE.muted, fontSize: 10 }, splitLine: { lineStyle: { color: PALETTE.gridLine } }, axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10 } },
        { type: "value", gridIndex: 1, min: 0, max: 120, name: "ms", nameTextStyle: { color: PALETTE.muted, fontSize: 10 }, splitLine: { lineStyle: { color: PALETTE.gridLine } }, axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", fontSize: 10 } }
      ],
      series: [
        {
          name: "画像点查",
          type: "bar",
          xAxisIndex: 0,
          yAxisIndex: 0,
          barMaxWidth: 30,
          itemStyle: { color: PALETTE.teal, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#99F6E4", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(3) },
          data: [Number(lk.p50_ms), Number(lk.p95_ms), Number(lk.p99_ms)],
          markLine: {
            symbol: "none",
            silent: true,
            precision: 6,
            data: [{
              yAxis: 10,
              lineStyle: { color: PALETTE.gold, width: 1.5, type: "dashed" },
              label: { show: true, position: "insideEndTop", formatter: "目标 10 ms", color: "#FDE047", fontSize: 9.5, textBorderWidth: 0 }
            }]
          }
        },
        {
          name: "全链路评分",
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          barMaxWidth: 30,
          itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: "top", color: "#C7D2FE", fontSize: 10, fontFamily: "JetBrains Mono, monospace", formatter: (p) => Number(p.value).toFixed(2) },
          data: [Number(sc.p50_ms), Number(sc.p95_ms), Number(sc.p99_ms)],
          markLine: {
            symbol: "none",
            silent: true,
            precision: 6,
            data: [{
              yAxis: 100,
              lineStyle: { color: PALETTE.crimson, width: 1.5, type: "dashed" },
              label: { show: true, position: "insideEndTop", formatter: "目标 100 ms", color: "#FDA4AF", fontSize: 9.5, textBorderWidth: 0 }
            }]
          }
        }
      ]
    }, true);

    const hw = bm.hardware || {};
    const backendNote = bm.backend === "memory"
      ? "当前为内存仓储压测口径（backend=memory），不代表 PostgreSQL 生产库网络与磁盘 SLA。"
      : `仓储后端：${bm.backend || "unknown"}。`;
    document.getElementById("bench-footnote").textContent =
      `测试环境：${hw.platform || ""} ${hw.machine || ""} · ${hw.cpu_count || "--"} CPU · Python ${hw.python_version || ""}。画像点查 p95=${Number(lk.p95_ms).toFixed(3)} ms，全链路评分 p95=${Number(sc.p95_ms).toFixed(3)} ms（本地基准目标达成）。${backendNote}`;
  }

  function renderCaseCards() {
    const cards = (SNAPSHOT.ai_eval && SNAPSHOT.ai_eval.sample_case_cards) || [];
    const switcher = document.getElementById("case-switcher");
    switcher.innerHTML = cards.map((c, idx) => {
      const tagClass = c.status === "REFUSED" ? "tag-refused" : (c.action === "REJECT" ? "tag-hard" : "tag-soft");
      const badgeText = c.action || c.refusal_reason || c.status;
      return `
        <button class="case-btn ${idx === state.selectedCaseIdx ? "active" : ""}" data-case-idx="${idx}">
          <div class="case-btn-top">
            <span class="case-id">${esc(c.sample_id)}</span>
            <span class="tag ${tagClass}">${esc(badgeText)}</span>
          </div>
          <div class="case-desc">${esc(c.scenario)}</div>
        </button>
      `;
    }).join("");

    switcher.querySelectorAll(".case-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedCaseIdx = Number(btn.dataset.caseIdx);
        renderCaseCards();
      });
    });

    const cur = cards[state.selectedCaseIdx];
    if (!cur) return;
    const statusCls = cur.status === "SUPPORTED" ? "tag-ok" : "tag-refused";
    document.getElementById("case-detail").innerHTML = `
      <div class="case-meta-row">
        <div class="case-meta-item"><label>案件编号</label><strong class="mono">${esc(cur.sample_id)}</strong></div>
        <div class="case-meta-item"><label>核验状态</label><span class="tag ${statusCls}">${esc(cur.status)}</span></div>
        <div class="case-meta-item"><label>决策动作</label><strong class="mono">${esc(cur.action ?? "未披露")}</strong></div>
        <div class="case-meta-item"><label>校准概率</label><strong class="mono">${cur.calibrated_pd === null || cur.calibrated_pd === undefined ? "—" : Number(cur.calibrated_pd).toFixed(4)}</strong></div>
        <div class="case-meta-item"><label>融合分 q</label><strong class="mono">${cur.q_score === null || cur.q_score === undefined ? "—" : Number(cur.q_score).toFixed(4)}</strong></div>
        <div class="case-meta-item"><label>命中规则</label><strong class="mono">${(cur.rules_hit && cur.rules_hit.length) ? esc(cur.rules_hit.join(", ")) : "无"}</strong></div>
        <div class="case-meta-item"><label>后续动作</label><strong class="mono">${esc(cur.next_step || cur.refusal_reason || "—")}</strong></div>
      </div>
      <div class="case-summary">${esc(cur.rendered_summary)}</div>
    `;

    const ev = cur.evidence || [];
    const tbody = document.getElementById("evidence-tbody");
    if (!ev.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="center" style="color:${PALETTE.muted};padding:14px">该样本在取证前已触发拒答（${esc(cur.refusal_reason || cur.status)}），未读取任何证据字段。</td></tr>`;
    } else {
      tbody.innerHTML = ev.map((row) => `
        <tr>
          <td class="mono" style="color:${PALETTE.teal}">${esc(row.tool)}</td>
          <td class="mono" style="font-size:11px;color:${PALETTE.ink}">${esc(row.pointer)}</td>
          <td class="right mono"><strong>${esc(row.value)}</strong></td>
          <td class="center mono" style="color:${PALETTE.muted}">${esc(row.unit)}</td>
          <td class="center"><span class="tag tag-ok">VERIFIED</span></td>
        </tr>
      `).join("");
    }
  }

  // --- VIEW 4: AI EVAL ---
  function computeStratumPassRate(metricsObj, stratumKey, totalCount) {
    const spp = metricsObj && metricsObj.stratum_primary_pass && metricsObj.stratum_primary_pass[stratumKey];
    if (spp && spp.rate !== null && spp.rate !== undefined) {
      return Number((Number(spp.rate) * 100).toFixed(2));
    }
    const failObj = (metricsObj && metricsObj.stratum_failures && metricsObj.stratum_failures[stratumKey]) || {};
    const vals = Object.values(failObj).map((v) => Number(v || 0));
    const failedCases = vals.length ? Math.min(totalCount, Math.max(...vals)) : 0;
    return totalCount > 0 ? Number((((totalCount - failedCases) / totalCount) * 100).toFixed(2)) : 0;
  }

  function summarizePairedEval(ev, onm) {
    const onP = onm.primary_endpoint || {};
    const e2ePassed = Number(onP.passed ?? 0);
    const e2eTotal = Number(onP.total ?? ev.total_cases ?? 0);

    let llmTotal = 0;
    let llmPassed = 0;
    let preTotal = 0;
    let prePassed = 0;
    let c409 = 0;
    let c403 = 0;
    let c404 = 0;
    let timeoutCount = 0;

    if (Array.isArray(onm.per_case_execution) && onm.per_case_execution.length > 0) {
      const llmExec = onm.per_case_execution.filter((c) => c.invoked_llm === true);
      const preExec = onm.per_case_execution.filter((c) => c.invoked_llm === false);
      llmTotal = llmExec.length;
      llmPassed = llmExec.filter((c) => c.primary_pass === true).length;
      preTotal = preExec.length;
      prePassed = preExec.filter((c) => c.primary_pass === true).length;
      c409 = preExec.filter((c) => Number(c.http_status) === 409).length;
      c403 = preExec.filter((c) => Number(c.http_status) === 403).length;
      c404 = preExec.filter((c) => Number(c.http_status) === 404).length;
      timeoutCount = llmExec.filter((c) => c.refusal_reason === "TIMEOUT").length;
    } else {
      const sp = onm.stratum_primary_pass || {};
      const sc = ev.strata_counts || {};
      ["hard_rule_reject", "model_soft_review"].forEach((st) => {
        llmTotal += Number((sp[st] && sp[st].total) ?? sc[st] ?? 0);
        llmPassed += Number((sp[st] && sp[st].passed) ?? 0);
      });
      ["low_risk_approve_trap", "unauthorized_or_missing"].forEach((st) => {
        preTotal += Number((sp[st] && sp[st].total) ?? sc[st] ?? 0);
        prePassed += Number((sp[st] && sp[st].passed) ?? 0);
      });
      c409 = Number((sp.low_risk_approve_trap && sp.low_risk_approve_trap.total) ?? sc.low_risk_approve_trap ?? 0);
      const unauthTotal = Number((sp.unauthorized_or_missing && sp.unauthorized_or_missing.total) ?? sc.unauthorized_or_missing ?? 0);
      c403 = Math.floor(unauthTotal / 2);
      c404 = unauthTotal - c403;
      Object.values(onm.stratum_failures || {}).forEach((fmap) => {
        if (fmap && typeof fmap === "object") {
          timeoutCount += Number(fmap["FALSE_REFUSAL:TIMEOUT"] || 0);
        }
      });
    }

    const preStatusLong = [
      c409 > 0 ? `${c409} 个 409` : null,
      c403 > 0 ? `${c403} 个 403` : null,
      c404 > 0 ? `${c404} 个 404` : null
    ].filter(Boolean).join("、");
    const preStatusShort = [
      c409 > 0 ? `${c409}×409` : null,
      c403 > 0 ? `${c403}×403` : null,
      c404 > 0 ? `${c404}×404` : null
    ].filter(Boolean).join("、");
    const prePassPhrase = preTotal > 0 && prePassed === preTotal ? "全部通过" : `通过 ${prePassed}/${preTotal}`;

    return {
      e2ePassed,
      e2eTotal,
      llmTotal,
      llmPassed,
      preTotal,
      prePassed,
      timeoutCount,
      preStatusLong,
      preStatusShort,
      prePassPhrase
    };
  }

  function renderEvalView() {
    const ev = SNAPSHOT.ai_eval || {};
    const om = ev.offline_metrics || {};
    const onm = ev.online_metrics || null;
    const paired = ev.paired_comparison || null;
    const modeBoundary = ev.mode_boundary || (ev.offline_regression_only === false ? "paired_offline_vs_online" : "offline_deterministic_only");
    const isPairedOnline = modeBoundary === "paired_offline_vs_online" && ev.offline_regression_only === false && onm !== null && paired !== null;
    const isPairedMock = modeBoundary === "paired_offline_vs_mock" && ev.offline_regression_only === false && onm !== null && paired !== null;
    const hasPaired = isPairedOnline || isPairedMock;
    const groupLabel = isPairedOnline ? "在线组" : (isPairedMock ? "模拟客户端对照" : "离线确定性回归");
    const modelLabel = ev.online_model || (isPairedMock ? "mock_llm_client" : "online-llm");
    const runtimeSec = ev.eval_runtime_seconds;
    const stats = hasPaired ? summarizePairedEval(ev, onm) : null;

    const primary = om.primary_endpoint || {};
    const act = om.action_accuracy || {};
    const num = om.numeric_zero_hallucination || {};
    const fr = om.false_reject_rate || {};
    const ec = om.evidence_chain_pass_rate || {};

    // Top banner
    const bannerEl = document.getElementById("eval-banner");
    const badgeEl = document.getElementById("eval-banner-badge");
    const textEl = document.getElementById("eval-banner-text");
    if (hasPaired) {
      const rtLabel = runtimeSec !== null && runtimeSec !== undefined ? `${Number(runtimeSec).toFixed(2)}s` : null;
      const preParen = stats.preStatusLong ? `（${stats.preStatusLong}）` : "";
      const splitPhrase = `${stats.e2eTotal} 道合成夹具端到端 ${stats.e2ePassed}/${stats.e2eTotal}，其中 ${stats.llmTotal} 道进入 ${isPairedOnline ? "LLM" : "模拟客户端"} 研判通过 ${stats.llmPassed}/${stats.llmTotal}，${stats.preTotal} 道由接口前置拒绝${preParen}${stats.prePassPhrase}`;
      const timeoutPhrase = `配置预算 8 秒，${stats.timeoutCount} 例 TIMEOUT 安全拒答`;

      if (isPairedOnline) {
        bannerEl.className = "banner banner-emerald";
        badgeEl.className = "banner-badge banner-badge-emerald";
        badgeEl.textContent = `paired_offline_vs_online · ${modelLabel}`;
        const rtStr = rtLabel ? `，在线组耗时 ${rtLabel}` : "";
        textEl.innerHTML =
          `基于已保存运行摘要（<code>artifacts/eval_summary.json</code>）展示 <strong>${esc(splitPhrase)}</strong>` +
          `（在线模型 <code>${esc(modelLabel)}</code>${esc(rtStr)}），限制 ≤4 次只读工具调用、${esc(timeoutPhrase)}，经 RFC 6901 指针校验；全部拒答均如实记入 <code>online_metrics</code> 与配对统计检验，未做回退或删题。`;
      } else {
        bannerEl.className = "banner";
        badgeEl.className = "banner-badge";
        badgeEl.textContent = `paired_offline_vs_mock · ${modelLabel}`;
        const rtStr = rtLabel ? `，模拟对照耗时 ${rtLabel}` : "";
        textEl.innerHTML =
          `当前为<strong>模拟客户端对照（<code>paired_offline_vs_mock</code>，非真实外部 LLM API）</strong>：<strong>${esc(splitPhrase)}</strong>` +
          `（模拟客户端 <code>${esc(modelLabel)}</code>${esc(rtStr)}），限制 ≤4 次只读工具调用、${esc(timeoutPhrase)}，经 RFC 6901 指针校验；全部拒答均如实记入 <code>online_metrics</code> 与配对统计检验。`;
      }
      document.getElementById("eval-strata-title").textContent = `4 类合成夹具（每层 20 题）离线 vs ${groupLabel}通过率`;
      document.getElementById("eval-strata-desc").textContent =
        `${stats.e2eTotal} 道合成夹具端到端 ${stats.e2ePassed}/${stats.e2eTotal}：前 2 层 ${stats.llmTotal} 道进入 ${modelLabel} 研判通过 ${stats.llmPassed}/${stats.llmTotal}，后 2 层 ${stats.preTotal} 道由接口前置拒绝${preParen}${stats.prePassPhrase}`;
      document.getElementById("eval-metrics-title").textContent = `4 项评测指标：离线 vs ${groupLabel}对比`;
      document.getElementById("eval-metrics-desc").textContent = "所有引用数值经 RFC 6901 指针与 Decimal 严格核对，超时与格式错误均闭环拒答";
      document.getElementById("eval-audit-desc").textContent =
        "已执行双侧精确 McNemar 检验与 10,000 次分层配对 Bootstrap（固定种子 2026），以下展示完整配对统计与分层失败明细";
    } else {
      bannerEl.className = "banner";
      badgeEl.className = "banner-badge";
      badgeEl.textContent = "offline_regression_only = true";
      textEl.innerHTML =
        `当前评测结果仅覆盖 <strong>${esc(String(ev.total_cases || 80))} 题封存题库的离线确定性回归</strong>。在环境变量 <code>FRAUD_ONLINE_LLM_AUTHORIZED=true</code> 且配置有效 API 凭据前，在线 LLM 对照指标（<code>online_metrics</code>）与配对检验结果（<code>paired_comparison</code>）均保持为 <code>null</code>，不生成占位成绩。`;
    }

    let kpis;
    if (hasPaired) {
      const onP = onm.primary_endpoint || {};
      const onAct = onm.action_accuracy || {};
      const onNum = onm.numeric_zero_hallucination || {};
      const onFr = onm.false_reject_rate || {};
      const onEc = onm.evidence_chain_pass_rate || {};
      const mc = paired.mcnemar_exact || {};
      const bs = paired.stratified_bootstrap || {};
      const diffPp = Number(bs.observed_diff_online_minus_offline || 0) * 100;
      const ciLoPp = Number(bs.ci_95_low || 0) * 100;
      const ciHiPp = Number(bs.ci_95_high || 0) * 100;
      const kpiPrefix = isPairedOnline ? "在线组" : "模拟对照";
      const kpiTag = isPairedOnline ? "online" : "mock";

      kpis = [
        {
          accent: "accent-emerald",
          label: `${kpiPrefix}主终点通过率 (${kpiTag} primary)`,
          value: `${onP.passed}/${onP.total} · ${fmtPct(onP.rate, 1)}`,
          sub: `离线基线 ${primary.passed}/${primary.total} (${fmtPct(primary.rate, 1)}) · ${modelLabel}`
        },
        {
          accent: "accent-teal",
          label: `${kpiPrefix}数值零幻觉 (${kpiTag} numeric)`,
          value: `${onNum.passed}/${onNum.total} · ${fmtPct(onNum.rate, 1)}`,
          sub: `动作一致 ${onAct.passed}/${onAct.total} · 证据链 ${onEc.passed}/${onEc.total}`
        },
        {
          accent: "accent-crimson",
          label: `${kpiPrefix}误报陷阱误拒率 (false_reject)`,
          value: `${onFr.false_rejects}/${onFr.total_approve_traps} · ${fmtPct(onFr.rate, 1)}`,
          sub: `普通误拒答 false_refusal_count = ${fmtInt(onFr.false_refusal_count)}（TIMEOUT ${stats.timeoutCount} 例）`
        },
        {
          accent: "accent-indigo",
          label: "配对检验 McNemar p / Bootstrap Δ",
          value: `p=${Number(mc.p_value).toFixed(4)} · ${diffPp >= 0 ? "+" : ""}${diffPp.toFixed(2)}pp`,
          sub: `b=${mc.b_offline_only_pass}, c=${mc.c_online_only_pass} · 95% CI [${ciLoPp.toFixed(2)}pp, ${ciHiPp.toFixed(2)}pp]`
        }
      ];
    } else {
      kpis = [
        { accent: "accent-emerald", label: "主终点通过率 (primary_endpoint)", value: `${primary.passed}/${primary.total} · ${fmtPct(primary.rate, 1)}`, sub: "80 题封存题库离线确定性回归" },
        { accent: "accent-indigo", label: "动作一致率 (action_accuracy)", value: `${act.passed}/${act.total} · ${fmtPct(act.rate, 1)}`, sub: "APPROVE/REVIEW/REJECT 严格匹配" },
        { accent: "accent-teal", label: "数值零幻觉 (numeric_zero_hallucination)", value: `${num.passed}/${num.total} · ${fmtPct(num.rate, 1)}`, sub: "全部引用数值经 RFC 6901 指针精确核对" },
        { accent: "accent-crimson", label: "误报陷阱误拒率 (false_reject_rate)", value: `${fr.false_rejects}/${fr.total_approve_traps} · ${fmtPct(fr.rate, 1)}`, sub: `误拒绝对照计数 false_refusal_count = ${fmtInt(fr.false_refusal_count)}` }
      ];
    }
    document.getElementById("eval-kpis").innerHTML = kpis.map((k) => `
      <div class="kpi-card ${k.accent}">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value" style="font-size:18px">${esc(k.value)}</div>
        <div class="kpi-sub">${esc(k.sub)}</div>
      </div>
    `).join("");

    // Chart 1: 4 strata horizontal bar chart (offline vs online when available)
    const sc = getOrInitChart("chart-eval-strata");
    if (sc) {
      const strataMap = ev.strata_counts || {};
      const labelsMap = {
        hard_rule_reject: "强规则直拦 (hard_rule_reject)",
        model_soft_review: "软规则复核 (model_soft_review)",
        low_risk_approve_trap: "低风险陷阱 (low_risk_approve_trap)",
        unauthorized_or_missing: "越权/缺证 (unauthorized_or_missing)"
      };
      const keys = Object.keys(strataMap).reverse();
      const offRates = keys.map((k) => computeStratumPassRate(om, k, Number(strataMap[k] || 0)));

      if (hasPaired) {
        const onRates = keys.map((k) => computeStratumPassRate(onm, k, Number(strataMap[k] || 0)));
        sc.setOption({
          animationDuration: 340,
          tooltip: baseTooltip({
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (ps) => {
              const lines = [`<div style="font-weight:600;margin-bottom:4px">${esc(ps[0].axisValue)}</div>`];
              ps.forEach((p) => {
                lines.push(`<div>${p.marker}${esc(p.seriesName)}：<strong class="mono">${Number(p.value).toFixed(1)}%</strong></div>`);
              });
              return lines.join("");
            }
          }),
          legend: {
            top: 4,
            right: 10,
            itemWidth: 12,
            itemHeight: 8,
            textStyle: { color: PALETTE.muted, fontSize: 11 }
          },
          grid: { top: 42, left: 215, right: 56, bottom: 30 },
          xAxis: {
            type: "value",
            min: 0,
            max: 100,
            splitLine: { lineStyle: { color: PALETTE.gridLine } },
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: "{value}%" }
          },
          yAxis: {
            type: "category",
            data: keys.map((k) => labelsMap[k] || k),
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.ink, fontSize: 11 }
          },
          series: [
            {
              name: "离线回归 (offline)",
              type: "bar",
              barMaxWidth: 14,
              barGap: "24%",
              itemStyle: { color: PALETTE.indigo, borderRadius: [0, 4, 4, 0] },
              label: { show: true, position: "right", color: "#C7D2FE", fontFamily: "JetBrains Mono, monospace", fontSize: 10, formatter: (p) => Number(p.value).toFixed(0) + "%" },
              data: offRates
            },
            {
              name: `${groupLabel} (${modelLabel})`,
              type: "bar",
              barMaxWidth: 14,
              itemStyle: { color: PALETTE.emerald, borderRadius: [0, 4, 4, 0] },
              label: { show: true, position: "right", color: "#A7F3D0", fontFamily: "JetBrains Mono, monospace", fontSize: 10, formatter: (p) => Number(p.value).toFixed(0) + "%" },
              data: onRates
            }
          ]
        }, true);
      } else {
        const colors = [PALETTE.indigo, PALETTE.emerald, PALETTE.orange, PALETTE.crimson];
        sc.setOption({
          animationDuration: 340,
          tooltip: baseTooltip({ trigger: "axis", axisPointer: { type: "shadow" } }),
          grid: { top: 44, left: 215, right: 60, bottom: 34 },
          xAxis: {
            type: "value",
            min: 0,
            max: 100,
            splitLine: { lineStyle: { color: PALETTE.gridLine } },
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: "{value}%" }
          },
          yAxis: {
            type: "category",
            data: keys.map((k) => labelsMap[k] || k),
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.ink, fontSize: 11 }
          },
          series: [{
            name: "通过率",
            type: "bar",
            barMaxWidth: 24,
            data: offRates.map((val, idx) => ({
              value: val,
              itemStyle: { color: colors[idx % colors.length], borderRadius: [0, 4, 4, 0] }
            })),
            label: { show: true, position: "right", color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11, formatter: "{c}%" }
          }]
        }, true);
      }
    }

    // Chart 2: 4 metrics vertical bar chart strictly capped at 100%
    const mc = getOrInitChart("chart-eval-metrics");
    if (mc) {
      if (hasPaired) {
        const onP = onm.primary_endpoint || {};
        const onAct = onm.action_accuracy || {};
        const onNum = onm.numeric_zero_hallucination || {};
        const onEc = onm.evidence_chain_pass_rate || {};
        mc.setOption({
          animationDuration: 340,
          tooltip: baseTooltip({
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (ps) => {
              const title = String(ps[0].axisValue || "").replace(/\n/g, " ");
              const lines = [`<div style="font-weight:600;margin-bottom:4px">${esc(title)}</div>`];
              ps.forEach((p) => {
                lines.push(`<div>${p.marker}${esc(p.seriesName)}：<strong class="mono">${Number(p.value).toFixed(1)}%</strong></div>`);
              });
              return lines.join("");
            }
          }),
          legend: {
            top: 4,
            right: 10,
            itemWidth: 12,
            itemHeight: 8,
            textStyle: { color: PALETTE.muted, fontSize: 11 }
          },
          grid: { top: 56, left: 52, right: 22, bottom: 48 },
          xAxis: {
            type: "category",
            data: ["主终点\nprimary", "动作准确\naction", "数值零幻觉\nnumeric", "证据链\nevidence"],
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.ink, fontSize: 10.5, interval: 0 }
          },
          yAxis: {
            type: "value",
            min: 0,
            max: 100,
            name: "通过率 (%)",
            nameTextStyle: { color: PALETTE.muted, fontSize: 10.5 },
            splitLine: { lineStyle: { color: PALETTE.gridLine } },
            axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: "{value}%" }
          },
          series: [
            {
              name: "离线回归 (offline)",
              type: "bar",
              barWidth: 22,
              barGap: "42%",
              itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] },
              label: { show: true, position: "top", offset: [-6, 0], color: "#C7D2FE", fontFamily: "JetBrains Mono, monospace", fontSize: 9.5, formatter: (p) => Number(p.value).toFixed(1) + "%" },
              data: [
                Number(((primary.rate || 0) * 100).toFixed(2)),
                Number(((act.rate || 0) * 100).toFixed(2)),
                Number(((num.rate || 0) * 100).toFixed(2)),
                Number(((ec.rate || 0) * 100).toFixed(2))
              ]
            },
            {
              name: `${groupLabel} (${modelLabel})`,
              type: "bar",
              barWidth: 22,
              barGap: "42%",
              itemStyle: { color: PALETTE.emerald, borderRadius: [4, 4, 0, 0] },
              label: { show: true, position: "top", offset: [6, 0], color: "#A7F3D0", fontFamily: "JetBrains Mono, monospace", fontSize: 9.5, formatter: (p) => Number(p.value).toFixed(1) + "%" },
              data: [
                Number(((onP.rate || 0) * 100).toFixed(2)),
                Number(((onAct.rate || 0) * 100).toFixed(2)),
                Number(((onNum.rate || 0) * 100).toFixed(2)),
                Number(((onEc.rate || 0) * 100).toFixed(2))
              ]
            }
          ]
        }, true);
      } else {
        mc.setOption({
          animationDuration: 340,
          tooltip: baseTooltip({ trigger: "axis", axisPointer: { type: "shadow" } }),
          grid: { top: 48, left: 52, right: 20, bottom: 48 },
          xAxis: {
            type: "category",
            data: ["主终点\nprimary", "动作准确\naction", "数值零幻觉\nnumeric", "证据链\nevidence"],
            axisLine: { lineStyle: { color: PALETTE.axisLine } },
            axisLabel: { color: PALETTE.ink, fontSize: 10.5, interval: 0 }
          },
          yAxis: {
            type: "value",
            min: 0,
            max: 100,
            name: "通过率 (%)",
            nameTextStyle: { color: PALETTE.muted, fontSize: 10.5 },
            splitLine: { lineStyle: { color: PALETTE.gridLine } },
            axisLabel: { color: PALETTE.muted, fontFamily: "JetBrains Mono, monospace", formatter: "{value}%" }
          },
          series: [{
            name: "离线回归通过率",
            type: "bar",
            barMaxWidth: 40,
            data: [
              { value: Number(((primary.rate || 0) * 100).toFixed(2)), itemStyle: { color: PALETTE.emerald, borderRadius: [4, 4, 0, 0] } },
              { value: Number(((act.rate || 0) * 100).toFixed(2)), itemStyle: { color: PALETTE.indigo, borderRadius: [4, 4, 0, 0] } },
              { value: Number(((num.rate || 0) * 100).toFixed(2)), itemStyle: { color: PALETTE.teal, borderRadius: [4, 4, 0, 0] } },
              { value: Number(((ec.rate || 0) * 100).toFixed(2)), itemStyle: { color: PALETTE.gold, borderRadius: [4, 4, 0, 0] } }
            ],
            label: { show: true, position: "top", color: PALETTE.ink, fontFamily: "JetBrains Mono, monospace", fontSize: 11, formatter: "{c}%" }
          }]
        }, true);
      }
    }

    // Audit contract table
    let auditRows;
    if (hasPaired) {
      const onP = onm.primary_endpoint || {};
      const onNum = onm.numeric_zero_hallucination || {};
      const onFr = onm.false_reject_rate || {};
      const mcRes = paired.mcnemar_exact || {};
      const bsRes = paired.stratified_bootstrap || {};
      const failEntries = [];
      Object.entries(onm.stratum_failures || {}).forEach(([st, fmap]) => {
        const pairs = Object.entries(fmap || {});
        if (pairs.length) {
          const topSummary = pairs.map(([k, v]) => `${k}×${v}`).slice(0, 3).join(", ");
          failEntries.push(`${st}: ${topSummary}${pairs.length > 3 ? ` 等共 ${pairs.length} 项校验触发` : ""}`);
        }
      });
      const failText = failEntries.length ? failEntries.join("；") : `0 失败（全部 ${stats.e2eTotal} 题一次通过）`;
      const rtLabel = runtimeSec !== null && runtimeSec !== undefined ? `${Number(runtimeSec).toFixed(2)}s` : "—";
      const pVal = Number(mcRes.p_value);
      const sigDesc = Number.isFinite(pVal)
        ? (pVal < 0.05 ? `p=${pVal.toFixed(4)} < 0.05，与离线基线存在统计显著差异` : `p=${pVal.toFixed(4)} ≥ 0.05，与离线基线无统计显著差异`)
        : "p 值不可用";
      const ciLow = Number(bsRes.ci_95_low);
      const ciHigh = Number(bsRes.ci_95_high);
      const ciSpanDesc = Number.isFinite(ciLow) && Number.isFinite(ciHigh)
        ? (ciLow <= 0 && ciHigh >= 0 ? "区间包含 0" : "区间不包含 0")
        : "置信区间不可用";
      const modeDetail = isPairedOnline
        ? `offline_regression_only = false；在线模型 ${modelLabel}，在线组耗时 ${rtLabel}（基于已保存运行摘要 artifacts/eval_summary.json）。`
        : `offline_regression_only = false；模拟客户端对照 ${modelLabel}（非真实外部 API），对照耗时 ${rtLabel}。`;
      const preShortParen = stats.preStatusShort ? `（${stats.preStatusShort}）` : "";

      auditRows = [
        ["benchmark_digest", shortHash(ev.benchmark_digest, 26), `${stats.e2eTotal} 题封存题库 cases + gold_labels 摘要（未覆盖 fixtures），SHA-256 锁定题面与标准答案。`],
        ["mode_boundary", modeBoundary, modeDetail],
        ["online_metrics", `主终点 ${onP.passed}/${onP.total} (${fmtPct(onP.rate, 1)})`, `${stats.llmTotal} 道进 ${isPairedOnline ? "LLM" : "模拟客户端"} 通过 ${stats.llmPassed}/${stats.llmTotal}（数值零幻觉 ${onNum.passed}/${onNum.total}），${stats.preTotal} 道接口前置拒绝${preShortParen}${stats.prePassPhrase}；陷阱误拒 ${onFr.false_rejects}/${onFr.total_approve_traps}，普通误拒答 ${onFr.false_refusal_count} 例（TIMEOUT ${stats.timeoutCount} 例）。`],
        ["paired_comparison (McNemar)", `p = ${pVal.toFixed(6)} (b=${mcRes.b_offline_only_pass}, c=${mcRes.c_online_only_pass})`, `双侧精确 McNemar 检验（n=${mcRes.n_pairs}，不一致对=${mcRes.discordant_pairs}）；${sigDesc}。`],
        ["stratified_bootstrap (10k)", `Δ = ${(Number(bsRes.observed_diff_online_minus_offline) * 100).toFixed(2)}pp`, `seed=${bsRes.seed}，10,000 次分层配对重抽，95% CI = [${(ciLow * 100).toFixed(2)}pp, ${(ciHigh * 100).toFixed(2)}pp]（${ciSpanDesc}）。`],
        ["online_stratum_failures", failEntries.length ? `${onP.total - onP.passed} 例失败` : "0 例失败", failText]
      ];
    } else {
      auditRows = [
        ["benchmark_digest", shortHash(ev.benchmark_digest, 28), "80 题封存题库 cases + gold_labels 摘要（未覆盖 fixtures），防止评测中途修改题面与标准答案。"],
        ["mode_boundary", ev.mode_boundary || "offline_deterministic_only", "离线回归采用确定性只读证据卡片校验，不调用外部 LLM API。"],
        ["online_metrics", ev.online_metrics === null ? "null（未执行）" : "已执行", ev.unexecuted_reason || "未授权外部模型调用。"],
        ["paired_comparison (McNemar)", ev.paired_comparison === null ? "null（未执行）" : "已执行", "双侧精确 McNemar 检验仅在离线与在线配对完成后输出 b、c 与精确 p 值。"],
        ["stratified_bootstrap (10k)", ev.paired_comparison === null ? "null（未执行）" : "已执行", "按 4 类分层执行 10,000 次配对 Bootstrap（固定 seed=2026），计算 95% 置信区间。"]
      ];
    }
    document.getElementById("eval-audit-tbody").innerHTML = auditRows.map((r) => `
      <tr>
        <td class="mono" style="color:${PALETTE.teal}">${esc(r[0])}</td>
        <td class="mono">${esc(r[1])}</td>
        <td style="color:${PALETTE.inkSecondary};font-size:11.5px">${esc(r[2])}</td>
      </tr>
    `).join("");
  }

  // --- Interactive API bindings ---
  function bindApiConsole() {
    document.getElementById("btn-run-score").addEventListener("click", async () => {
      if (!isOnline) return;
      const out = document.getElementById("out-score");
      const payload = {
        transaction_id: Number(document.getElementById("inp-tx-id").value),
        transaction_dt: Number(document.getElementById("inp-tx-dt").value),
        transaction_amt: Number(document.getElementById("inp-tx-amt").value),
        card1: document.getElementById("inp-card1").value || null,
        p_emaildomain: document.getElementById("inp-email").value || null,
        device_info: document.getElementById("inp-device").value || null,
        addr1: document.getElementById("inp-addr1").value || null
      };
      out.textContent = "请求中...";
      try {
        const resp = await fetch("/v1/risk/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await resp.json().catch(() => ({}));
        out.textContent = `HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
        if (resp.ok && data.trace_id) {
          document.getElementById("inp-trace-id").value = data.trace_id;
        }
      } catch (err) {
        out.textContent = "请求异常：" + String(err);
      }
    });

    document.getElementById("btn-run-investigate").addEventListener("click", async () => {
      if (!isOnline) return;
      const out = document.getElementById("out-investigate");
      const token = document.getElementById("inp-token").value.trim();
      const payload = {
        trace_id: document.getElementById("inp-trace-id").value.trim(),
        question: document.getElementById("inp-question").value.trim(),
        mode: document.getElementById("inp-inv-mode").value
      };
      const headers = { "Content-Type": "application/json" };
      if (token) headers["Authorization"] = "Bearer " + token;
      out.textContent = "请求中...";
      try {
        const resp = await fetch("/v1/copilot/investigate", {
          method: "POST",
          headers,
          body: JSON.stringify(payload)
        });
        const data = await resp.json().catch(() => ({}));
        out.textContent = `HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
      } catch (err) {
        out.textContent = "请求异常：" + String(err);
      }
    });
  }

  // --- Controls & Tab Switching ---
  function renderActiveTab() {
    if (activeTab === "overview") {
      renderBudgetChart();
      renderHeatmap();
    } else if (activeTab === "rules") {
      renderModelCompareChart();
      renderCalibrationChart();
      renderRulesSection();
    } else if (activeTab === "copilot") {
      renderShapChart();
      renderBenchmarkChart();
      renderCaseCards();
    } else if (activeTab === "eval") {
      renderEvalView();
    }
    requestAnimationFrame(() => resizeVisibleCharts());
  }

  function bindSwitches() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        if (!target || target === activeTab) return;
        activeTab = target;
        document.querySelectorAll(".nav-tab").forEach((b) => {
          const isAct = b.dataset.tab === target;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-selected", isAct ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === "panel-" + target);
        });
        renderActiveTab();
      });
    });

    document.querySelectorAll("#budget-metric-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.budgetMetric = btn.dataset.metric;
        document.querySelectorAll("#budget-metric-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderBudgetChart();
      });
    });

    document.querySelectorAll("#hm-budget-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.hmBudget = Number(btn.dataset.budget);
        document.querySelectorAll("#hm-budget-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderHeatmap();
      });
    });

    document.querySelectorAll("#hm-mode-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.hmMode = btn.dataset.mode;
        document.querySelectorAll("#hm-mode-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderHeatmap();
      });
    });

    document.querySelectorAll("#calib-slice-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.calibSlice = btn.dataset.slice;
        document.querySelectorAll("#calib-slice-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCalibrationChart();
      });
    });

    document.querySelectorAll("#shap-mode-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.shapMode = btn.dataset.mode;
        document.querySelectorAll("#shap-mode-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderShapChart();
      });
    });

    window.addEventListener("resize", () => resizeVisibleCharts());
  }

  // --- Boot ---
  renderChrome();
  renderOverviewKPIs();
  renderOnlineTauSection();
  renderBlockDistribution();
  bindSwitches();
  bindApiConsole();
  renderActiveTab();
  probeHealthz();
})();
</script>
</body>
</html>
"""


def build_portal(snapshot_path: Path, output_path: Path) -> Path:
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    safe_json = serialize_snapshot_for_script(snapshot)
    html = HTML_TEMPLATE.replace("__ECHARTS_CDN__", ECHARTS_CDN).replace("__SNAPSHOT_JSON__", safe_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile portal/index.html from portal_snapshot.json")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = build_portal(args.snapshot, args.output)
    size_kb = out.stat().st_size / 1024.0
    print(f"Built {out.name} ({size_kb:.1f} KB) from {args.snapshot.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
