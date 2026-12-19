"""
Reusable HTML/CSS UI components for the Dark Botanical-Tech Scientific Lab theme.
"""

from __future__ import annotations

import html
import streamlit as st

from src.data_loader import SPECIES_COLORS


def load_css(css_path: str = "assets/style.css") -> None:
    """Inject custom CSS into the Streamlit app."""
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_sidebar_brand(n_unique: int = 149) -> None:
    """Render custom IrisTaxon Lab SVG logo and branding in sidebar."""
    st.sidebar.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:0.75rem;padding:0.4rem 0.2rem 1rem 0.2rem;border-bottom:1px solid rgba(139,92,246,0.2);margin-bottom:0.9rem;">
          <div style="width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,rgba(139,92,246,0.28),rgba(16,185,129,0.22));border:1px solid rgba(139,92,246,0.45);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <svg width="26" height="26" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M32 8C37 18 44 24 44 33C44 40 38.6 46 32 46C25.4 46 20 40 20 33C20 24 27 18 32 8Z" fill="#8B5CF6" fill-opacity="0.85"/>
              <path d="M32 34C22 30 12 34 10 42C16 47 25 46 32 42Z" fill="#10B981" fill-opacity="0.85"/>
              <path d="M32 34C42 30 52 34 54 42C48 47 39 46 32 42Z" fill="#06B6D4" fill-opacity="0.85"/>
              <circle cx="32" cy="34" r="4" fill="#F59E0B"/>
              <path d="M32 45V56" stroke="#10B981" stroke-width="3" stroke-linecap="round"/>
            </svg>
          </div>
          <div>
            <div style="font-size:1.05rem;font-weight:800;letter-spacing:-0.02em;color:#F9FAFB;line-height:1.15;">IrisTaxon Lab</div>
            <div style="font-size:0.72rem;color:#9CA3AF;font-weight:500;">Taksonomi &amp; Audit Morfometrik</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(dataset_label: str, n_unique: int) -> None:
    """Render dataset status card at the bottom of the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-status">
          <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;color:#10B981;font-weight:700;margin-bottom:0.35rem;">
            <span class="status-dot"></span>Pipeline Aktif
          </div>
          <div style="font-size:0.82rem;color:#F3F4F6;font-weight:600;font-family:'JetBrains Mono',monospace;">
            {html.escape(dataset_label)}
          </div>
          <div style="font-size:0.76rem;color:#9CA3AF;margin-top:0.25rem;">
            {n_unique} Sampel Unik &bull; Zero Leakage
          </div>
          <div style="font-size:0.72rem;color:#6B7280;margin-top:0.45rem;border-top:1px solid rgba(255,255,255,0.06);padding-top:0.4rem;">
            10-Fold Stratified CV &bull; Hold-Out 80:20
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner() -> None:
    """Render the executive Hero Banner with UDINUS pill badge and author card."""
    st.markdown(
        """
        <div class="hero-banner">
          <div style="display:grid;grid-template-columns:2.2fr 1fr;gap:1.5rem;align-items:center;">
            <div>
              <div class="hero-pill">UDINUS &bull; TEKNIK INFORMATIKA &bull; PENAMBANG DATA 2026</div>
              <h1 class="hero-title">
                Analisis Komparatif KNN, Decision Tree, dan Gaussian Na&iuml;ve Bayes pada Klasifikasi Taksonomi Spesies Tanaman Iris
              </h1>
              <p class="hero-subtitle">
                Evaluasi Dampak Diskrepansi Data (<code>iris.data</code> vs <code>bezdekIris.data</code>),
                Standarisasi Fitur &amp; Rekayasa Morfologi, serta Interpretabilitas Model Bebas Data Leakage.
              </p>
            </div>
            <div class="author-card">
              <div class="author-label">Peneliti &amp; Pengembang</div>
              <div class="author-name">Handika</div>
              <div class="author-meta">
                NIM: <span class="mono-font" style="color:#DDD6FE;">A11.2024.15755</span><br>
                S1 Teknik Informatika &bull; Fakultas Teknologi Cerdas<br>
                Universitas Dian Nuswantoro (UDINUS)<br>
                Dosen: <strong style="color:#E5E7EB;">Junta Zeniarja, M.Kom</strong>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#8B5CF6") -> None:
    """Render a Glassmorphism KPI Card."""
    st.markdown(
        f"""
        <div class="glass-card" style="border-top: 2px solid {accent};">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(value)}</div>
          <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(icon: str, title: str) -> None:
    """Render a clean styled section header."""
    icon_html = f'<span style="font-size:1.25rem;">{icon}</span>' if icon else ""
    st.markdown(
        f"""
        <div class="section-header">
          {icon_html}
          <h3>{html.escape(title)}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


def species_badge_html(species: str) -> str:
    """Return HTML for a glowing species pill badge."""
    cls_map = {
        "Iris-setosa": "badge-setosa",
        "Iris-versicolor": "badge-versicolor",
        "Iris-virginica": "badge-virginica",
    }
    cls = cls_map.get(species, "badge-virginica")
    color = SPECIES_COLORS.get(species, "#8B5CF6")
    return (
        f'<span class="species-badge {cls}">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{color};display:inline-block;"></span>'
        f'{html.escape(species)}</span>'
    )


def render_callout(message: str, variant: str = "info", title: str = "") -> None:
    """Render a styled callout box (info, warning, success)."""
    title_html = f"<div style='font-weight:700;margin-bottom:0.25rem;'>{html.escape(title)}</div>" if title else ""
    st.markdown(
        f"""
        <div class="callout-box callout-{variant}">
          {title_html}
          <div style="font-size:0.88rem;line-height:1.55;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
