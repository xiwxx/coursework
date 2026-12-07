# -*- coding: utf-8 -*-
"""Интерактивный модуль визуализации сходимости функциональных рядов.

Веб-приложение на Streamlit: выбор ряда из каталога или ввод общего члена,
параметры исследования, графики частичных сумм/остатка/членов ряда,
анимация роста n, анализ сходимости и отчёт.
"""

import os
import tempfile

import numpy as np
import sympy as sp
import streamlit as st
import plotly.io as pio

from catalog import CATALOG
from core.series_core import (parse_term, partial_sums, terms_on_grid,
                              limit_sum, SeriesError)
from core.analysis import numeric_analysis
from core.report import build_report_text, build_report_docx
from viz.plots import (fig_partial_sums, fig_remainder, fig_terms,
                       fig_animation, export_gif)

st.set_page_config(page_title="Визуализация сходимости рядов",
                   page_icon="📈", layout="wide")
pio.templates.default = "plotly_white"

# ─────────────────────────── оформление ─────────────────────────────────────
st.markdown("""
<style>
  /* вкладки */
  [data-baseweb="tab"] { font-size: 1.02rem; font-weight: 600; }
  /* карточки показателей */
  div[data-testid="stMetric"] {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 14px 18px;
  }
  /* боковая панель */
  section[data-testid="stSidebar"] { background: #fbfcfe; }
  /* заголовок приложения */
  .app-title {
      font-size: 1.9rem; font-weight: 800; line-height: 1.25;
      margin-bottom: 0;
  }
  .app-subtitle { color: #64748b; margin-top: 4px; }
  /* блок с формулой ряда */
  .formula-card {
      background: linear-gradient(135deg, #f0f9ff 0%, #eef2ff 100%);
      border: 1px solid #dbeafe;
      border-radius: 14px;
      padding: 14px 22px;
      margin: 10px 0 18px 0;
  }
</style>""", unsafe_allow_html=True)

st.markdown(
    '<p class="app-title">📈 Визуализация сходимости функциональных рядов</p>'
    '<p class="app-subtitle">Учебный вычислительный модуль: частичные суммы, '
    'остаток, область и равномерность сходимости, признаки.</p>',
    unsafe_allow_html=True)


def series_latex(expr: sp.Expr, n_start: int) -> str:
    """LaTeX-запись ряда: S(x) = Σ_{n=n0}^∞ a_n(x)."""
    return rf"S(x) \;=\; \sum_{{n={n_start}}}^{{\infty}} {sp.latex(expr)}"


def status_box(ok: bool, true_text: str, false_text: str):
    """Цветной статус-блок: зелёный/красный."""
    if ok:
        st.success(true_text)
    else:
        st.error(false_text)


# ─────────────────────────── боковая панель: выбор ряда ───────────────────────
with st.sidebar:
    st.header("1️⃣ Выбор ряда")
    mode = st.radio("Источник ряда",
                    ["Каталог эталонных рядов", "Свой ряд (формула)"])

    p_val = 2.0
    if mode == "Каталог эталонных рядов":
        names = [c["name"] for c in CATALOG]
        idx = st.selectbox("Ряд", range(len(names)),
                           format_func=lambda i: names[i])
        meta = dict(CATALOG[idx])
        term_str = meta["term"]
        with st.expander("ℹ️ О выбранном ряде"):
            st.markdown(f"**Область сходимости:** {meta['domain']}\n\n"
                        f"**Равномерность:** {meta['uniform']}")
        if "params" in meta:
            for pname, default in meta["params"].items():
                p_val = st.number_input(f"Параметр {pname}", value=default,
                                        step=0.1, format="%.2f")
    else:
        term_str = st.text_input("Формула общего члена a_n(x)",
                                 value="sin(n*x)/n**2",
                                 help="Синтаксис: n — номер члена, x — переменная. "
                                      "Примеры: x**n/factorial(n), "
                                      "(-1)**n*x**n/n, sin(n*x)/n**2")
        meta = {
            "name": "Свой ряд: Σ aₙ(x)",
            "term": term_str,
            "domain": "определяется численно по графикам и анализу",
            "uniform": "определяется численно по поведению sup |Rₙ(x)|",
            "note": "Пользовательский ряд.",
        }

    st.header("2️⃣ Параметры")
    n_max = st.slider("Число членов для графиков N", 5, 200, 60)
    n_start = st.number_input("Начальный номер n₀", 0, 10,
                              value=meta.get("n_start", 1))
    c1, c2 = st.columns(2)
    x_min = c1.number_input("x_min", value=-0.9, step=0.5)
    x_max = c2.number_input("x_max", value=0.9, step=0.5)
    grid_n = st.slider("Плотность сетки x", 100, 2000, 600)

    st.caption("💡 Для рядов Фурье возьмите отрезок [-π, π] ≈ [-3.14, 3.14].")

# ─────────────────────────── вычисления ──────────────────────────────────────
try:
    expr = parse_term(term_str)
except SeriesError as exc:
    st.error(f"Ошибка в формуле ряда: {exc}")
    st.stop()

xs = np.linspace(x_min, x_max, grid_n)
n_list = sorted({1, 2, 3, 5, 10, 20, 50, n_max})
n_list = [n for n in n_list if n_start <= n <= n_max]

try:
    with st.spinner("Вычисление частичных сумм…"):
        sums = partial_sums(expr, n_start, n_max, xs, p_val)
        S = limit_sum(expr, n_start, xs, p_val=p_val)
        terms = terms_on_grid(expr, [k for k in (1, 2, 5, 10) if k >= n_start],
                              xs, p_val)
except (SeriesError, ZeroDivisionError, OverflowError) as exc:
    st.error(f"Ошибка вычисления: {exc}")
    st.stop()

with st.spinner("Анализ сходимости…"):
    res = numeric_analysis(expr, n_start, xs, n_list, p_val)

meta["term_str"] = term_str
params = {"x_min": x_min, "x_max": x_max, "n_max": n_max}

# ─────────────────────────── формула ряда ────────────────────────────────────
st.latex(series_latex(expr, n_start))

# ─────────────────────────── вкладки ─────────────────────────────────────────
tab_graphs, tab_anim, tab_report = st.tabs(
    ["📊 Графики", "🎬 Анимация", "📋 Анализ и отчёт"])

with tab_graphs:
    st.plotly_chart(fig_partial_sums(sums, xs, n_list), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_remainder(sums, S, xs, n_list, logy=True),
                        use_container_width=True)
    with c2:
        st.plotly_chart(fig_terms(terms, xs), use_container_width=True)
    st.info("**Логарифмическая шкала остатка.** Прямая убывающая линия "
            "соответствует быстрому (экспоненциальному) уменьшению ошибки.")

with tab_anim:
    st.plotly_chart(fig_animation(sums, xs), use_container_width=True)
    st.caption("▶ Нажмите Play — число членов n будет расти, и кривая Sₙ(x) "
               "будет приближаться к предельной сумме.")
    if st.button("🎬 Экспорт анимации в GIF"):
        gif_path = os.path.join(tempfile.gettempdir(), "series_anim.gif")
        try:
            with st.spinner("Сборка GIF-кадров (может занять около минуты)…"):
                export_gif(sums, xs, gif_path)
            with open(gif_path, "rb") as fh:
                st.download_button("Скачать GIF", fh.read(),
                                   file_name="series_animation.gif",
                                   mime="image/gif")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось собрать GIF: {exc}")

with tab_report:
    # ── сводка числовых показателей ──
    m1, m2, m3, m4 = st.columns(4)
    if res.get("is_power"):
        m1.metric("Радиус сходимости R", str(res["radius"]))
    else:
        m1.metric("Радиус сходимости R", "—", help="ряд не степенной")
    if res.get("q_median") is not None:
        m2.metric("q (Д’Аламбер)", f"{res['q_median']:.3f}")
    else:
        m2.metric("q (Д’Аламбер)", "—")
    m3.metric("Σ Mₖ (Вейерштрасс)", f"{res['M_sum']:.3f}")
    m4.metric("sup |R_N(x)|", f"{res['remainder_sup'][-1][1]:.3g}")

    st.divider()

    col_r, col_t = st.columns([3, 2])

    with col_r:
        st.subheader("Признаки сходимости")

        # признак Д’Аламбера
        if res.get("q_median") is not None:
            q = res["q_median"]
            st.latex(r"q = \lim_{n\to\infty}"
                     r"\left|\frac{a_{n+1}(x)}{a_n(x)}\right|"
                     rf"\;\approx\; {q:.4f}")
            if q < 1:
                status_box(True, "q < 1 — ряд сходится абсолютно "
                                 "(признак Д’Аламбера)",
                           "")
            elif q > 1:
                status_box(False, "", "q > 1 — ряд расходится "
                                      "(признак Д’Аламбера)")
            else:
                st.warning("q ≈ 1 — признак Д’Аламбера не даёт ответа, "
                           "используются другие признаки")

        # признак Вейерштрасса
        st.latex(r"M_n = \sup_{x\in[a,b]}|a_n(x)|,"
                 r"\qquad \sum_{n=1}^{\infty} M_n < \infty"
                 r"\;\Rightarrow\; \text{равномерная сходимость}")
        status_box(bool(res["M_converges"]),
                   f"Ряд мажорант сходится (Σ Mₖ ≈ {res['M_sum']:.4f}) — "
                   f"равномерная и абсолютная сходимость (признак Вейерштрасса)",
                   f"Ряд мажорант расходится (Σ Mₖ ≈ {res['M_sum']:.4f}) — "
                   f"признак Вейерштрасса не применим")

        # радиус сходимости (Коши–Адамар)
        if res.get("is_power"):
            st.subheader("Степенной ряд")
            st.latex(rf"c_n = {sp.latex(res['c_n'])}")
            st.latex(r"R = \frac{1}{\limsup_{n\to\infty}\sqrt[n]{|c_n|}}"
                     rf"\;=\; {sp.latex(res['radius'])}")
            st.info(f"Способ: {res['radius_how']}. Внутри интервала (−R, R) "
                    f"ряд сходится абсолютно, на границе — требует "
                    f"отдельного исследования.")

        # равномерная сходимость
        st.subheader("Равномерная сходимость")
        st.latex(r"R_n(x) = S(x) - S_n(x),\qquad "
                 r"M_n = \sup_{x\in[a,b]}|R_n(x)| \xrightarrow[n\to\infty]{} 0"
                 r"\;\Rightarrow\; \text{равномерно}")
        status_box(bool(res["uniform_trend"]),
                   "sup |Rₙ(x)| убывает к нулю — сходимость равномерная "
                   "на выбранном отрезке",
                   "sup |Rₙ(x)| не стремится к нулю — равномерной сходимости "
                   "на выбранном отрезке нет (сходимость поточечная)")
        st.bar_chart({f"n = {n}": v for n, v in res["remainder_sup"]},
                     height=260)

        st.subheader("Теоретическая справка")
        st.info(f"**Область сходимости:** {meta['domain']}\n\n"
                f"**Равномерность:** {meta['uniform']}")
        with st.expander("📌 Примечание к ряду"):
            st.write(meta["note"])

    with col_t:
        st.subheader("Экспорт")
        st.caption("Отчёт содержит разбор ряда по ГОСТ-оформлению: "
                   "признаки, оценка остатка, вывод.")
        text = build_report_text(meta, params, res)
        st.download_button("📄 Скачать отчёт (DOCX)",
                           build_report_docx(meta, params, res),
                           file_name="series_report.docx",
                           mime="application/vnd.openxmlformats-officedocument"
                                ".wordprocessingml.document",
                           use_container_width=True)
        st.download_button("📃 Скачать отчёт (TXT)", text,
                           file_name="series_report.txt", mime="text/plain",
                           use_container_width=True)
        with st.expander("Предпросмотр отчёта"):
            st.code(text)

st.divider()
st.caption("Разработано в рамках курсовой работы «Разработка интерактивного "
           "вычислительного модуля для визуализации сходимости функциональных "
           "рядов». Технологии: Python, NumPy, SymPy, Plotly, Streamlit.")
