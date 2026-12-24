"""Arayüzün ortak görünümü: CSS ve küçük HTML yardımcıları."""
import html

import streamlit as st

# Grafiklerde ve kartlarda iki sistemin sabit renkleri (her sayfada aynı).
COLORS = {"RAG'li": "#257de0", "RAG'siz": "#f47230", "TR": "#257de0", "EN": "#f47230"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #4f46e5 0%, #2563eb 55%, #0ea5e9 100%);
       color: #fff; padding: 1.4rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(79,70,229,.18);}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .25rem 0; padding: 0;}
.hero p {margin: 0; opacity: .92; font-size: 1rem;}
.chips {margin-top: .7rem;}
.chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
       color: #fff; padding: .15rem .65rem; border-radius: 999px; font-size: .8rem; margin: 0 .35rem .3rem 0;}
.answer-card {background: #fff; border-radius: 14px; padding: 1rem 1.2rem; border: 1px solid #e4e6ef;
              border-top: 5px solid var(--c); box-shadow: 0 4px 14px rgba(31,35,51,.05); margin-bottom: .8rem;}
.answer-card .name {font-weight: 700; color: var(--c); font-size: .85rem; letter-spacing: .04em;
                    text-transform: uppercase; margin-bottom: .4rem;}
.answer-card .text {font-size: 1.05rem; line-height: 1.55; color: #1f2333;}
.stat-row {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .5rem; margin: .2rem 0 .8rem 0;}
.stat {background: #fff; border: 1px solid #e4e6ef; border-radius: 12px;
       padding: .55rem .8rem;}
.stat .label {font-size: .75rem; color: #6b7080;}
.stat .value {font-size: 1.25rem; font-weight: 700; color: #1f2333;}
.ref {background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 12px; padding: .7rem 1rem; margin: .4rem 0 1rem 0;}
.ref b {color: #065f46;}
.badge {display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .75rem;
        font-weight: 600; background: #eef0f7; color: #3b3f52; margin-right: .3rem;}
.badge.ok {background: #dcfce7; color: #166534;}
.hit {background: #fff; border: 1px solid #e4e6ef; border-radius: 12px; padding: .6rem .9rem; margin-bottom: .5rem;}
.hit.evidence {border-color: #86efac; background: #f0fdf4;}
.hit .top {display: flex; justify-content: space-between; align-items: center; font-size: .85rem; color: #3b3f52;}
.bar {height: 6px; background: #eef0f7; border-radius: 4px; margin: .45rem 0 .2rem 0; overflow: hidden;}
.bar > div {height: 100%; background: #4f46e5; border-radius: 4px;}
.kpi {background: #fff; border: 1px solid #e4e6ef; border-radius: 14px; padding: .9rem 1.1rem; height: 100%;}
.kpi .label {font-size: .8rem; color: #6b7080;}
.kpi .value {font-size: 1.8rem; font-weight: 800; color: #1f2333; line-height: 1.2;}
.kpi .note {font-size: .78rem; color: #6b7080;}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(title: str, subtitle: str, chips=()):
    chip_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips)
    st.markdown(f'<div class="hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p>'
                f'<div class="chips">{chip_html}</div></div>', unsafe_allow_html=True)


def stats(items):
    """items: [(etiket, değer), ...] küçük istatistik kutuları."""
    boxes = "".join(f'<div class="stat"><div class="label">{esc(k)}</div>'
                    f'<div class="value">{esc(v)}</div></div>' for k, v in items)
    st.markdown(f'<div class="stat-row">{boxes}</div>', unsafe_allow_html=True)


def kpi(col, label, value, note=""):
    col.markdown(f'<div class="kpi"><div class="label">{esc(label)}</div>'
                 f'<div class="value">{esc(value)}</div><div class="note">{esc(note)}</div></div>',
                 unsafe_allow_html=True)
