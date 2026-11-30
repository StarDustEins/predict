"""Visual system for the single-page Reactive operations console."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    st.html(
        """
        <style>
          :root {
            --surface: #171a16;
            --surface-raised: #1d211c;
            --line: #2c312a;
            --ink: #ecefe8;
            --muted: #969f93;
            --accent: #8fd3b6;
            --accent-ink: #10251b;
          }

          .block-container {
            max-width: 1720px;
            padding: 1.15rem 2rem 2rem;
          }
          [data-testid="stHeader"] {background: transparent;}
          h1, h2, h3, p, label {font-family: "Avenir Next", "PingFang SC", sans-serif;}
          h2 {font-size: 1.25rem !important; font-weight: 650 !important;}
          h3 {font-size: 1.08rem !important; font-weight: 650 !important;}
          [data-testid="stMetricValue"], [data-testid="stNumberInput"] input {
            font-variant-numeric: tabular-nums;
          }
          [data-testid="stCaption"] {color: var(--muted);}

          .console-brand {
            color: var(--ink);
            font-size: 1.42rem;
            font-weight: 720;
            letter-spacing: -.035em;
            line-height: 1.15;
            padding-top: .3rem;
          }
          .console-brand span {
            color: var(--muted);
            font-size: .83rem;
            font-weight: 500;
            letter-spacing: .08em;
            margin-left: .75rem;
          }
          .console-brand-sub {
            color: var(--muted);
            font-size: .74rem;
            margin-top: .32rem;
          }
          .section-kicker {
            color: var(--muted);
            font-size: .72rem;
            font-weight: 650;
            letter-spacing: .13em;
            text-transform: uppercase;
          }
          .market-quote {
            color: var(--muted);
            font-size: .8rem;
            font-variant-numeric: tabular-nums;
            padding-top: .25rem;
            text-align: right;
          }
          .market-quote strong {color: var(--ink); font-size: .95rem; font-weight: 600;}

          .st-key-command-bar {margin-bottom: 1rem;}
          .st-key-command-bar [data-testid="stSegmentedControl"] {max-width: 230px;}
          .st-key-command-bar [data-testid="stSelectbox"] {max-width: 180px;}

          .st-key-kpi-strip {
            background: var(--surface);
            border-color: var(--line) !important;
            margin-bottom: 1rem;
            padding: .55rem 1rem .65rem;
          }
          .st-key-kpi-strip [data-testid="stMetric"] {
            border: 0;
            padding: .15rem .65rem;
          }
          .st-key-kpi-strip [data-testid="stMetricLabel"] {font-size: .74rem;}
          .st-key-kpi-strip [data-testid="stMetricValue"] {
            font-size: 1.38rem;
            font-weight: 620;
            letter-spacing: -.025em;
          }

          .st-key-notification-strip {
            background: var(--surface);
            border-color: var(--line) !important;
            margin: -.35rem 0 1rem;
            padding: .55rem .9rem .7rem;
          }
          .st-key-notification-strip [data-testid="stToggle"] {min-height: 2.5rem;}
          .st-key-notification-strip .stButton button {
            background: var(--accent);
            color: var(--accent-ink);
            font-weight: 700;
          }

          .st-key-strategy-rail, .st-key-detail-panel {
            background: var(--surface);
            border-color: var(--line) !important;
          }
          .st-key-strategy-rail {padding: .85rem .7rem .75rem;}
          .st-key-strategy-rail [data-testid="stDataFrame"] {
            font-size: .82rem;
            font-variant-numeric: tabular-nums;
          }
          .st-key-strategy-rail [data-testid="stDataFrame"] [role="row"] {
            cursor: pointer;
          }

          .st-key-detail-panel {padding: .9rem 1.15rem .8rem;}
          .st-key-detail-panel [data-testid="stMetric"] {border: 0; padding: 0;}
          .st-key-detail-panel [data-testid="stMetricLabel"] {font-size: .72rem;}
          .st-key-detail-panel [data-testid="stMetricValue"] {font-size: 1.18rem;}
          .st-key-detail-panel [data-testid="stForm"] {border: 0; padding: 0;}
          .st-key-selected-metrics {margin: .2rem 0 .55rem;}
          .st-key-execution-switches {
            background: var(--surface-raised);
            border-color: var(--line) !important;
            margin-bottom: .65rem;
            padding: .45rem .85rem .25rem;
          }
          .st-key-execution-switches [data-testid="stToggle"] {min-height: 2.8rem;}
          .st-key-detail-panel [data-testid="stExpander"] {
            border-color: var(--line);
            background: transparent;
          }
          .st-key-detail-panel .stFormSubmitButton button {
            background: var(--accent);
            color: var(--accent-ink);
            font-weight: 700;
          }

          .st-key-market-section {margin-top: 1.25rem;}
          .st-key-decision-panel {
            background: var(--surface);
            border-color: var(--line) !important;
            padding: .65rem .75rem;
          }
          .st-key-decision-panel [data-testid="stDataFrame"] {font-size: .78rem;}

          @media (max-width: 900px) {
            .block-container {padding: .8rem 1rem 1.5rem;}
            .console-brand span {display: block; margin: .25rem 0 0;}
            .market-quote {text-align: left;}
            .st-key-kpi-strip {padding: .45rem;}
          }
        </style>
        """
    )
