# -*- coding: utf-8 -*-
"""Формирование отчёта по ряду (текст и DOCX)."""

import io
from datetime import datetime

from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING


def build_report_text(meta, params, res) -> str:
    """Собирает отчёт в виде строки с разделами."""
    lines = []
    lines.append("ОТЧЁТ О СХОДИМОСТИ РЯДА")
    lines.append("=" * 60)
    lines.append(f"Ряд: {meta['name']}")
    lines.append(f"Общий член: a_n = {meta['term_str']}")
    lines.append(f"Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
    lines.append("")
    lines.append("1. ПАРАМЕТРЫ ИССЛЕДОВАНИЯ")
    lines.append(f"   Отрезок x: [{params['x_min']}, {params['x_max']}]")
    lines.append(f"   Число членов для графиков: {params['n_max']}")
    lines.append(f"   Суммирование для предельной суммы: до n = 300")
    lines.append("")
    lines.append("2. ОБЛАСТЬ СХОДИМОСТИ")
    lines.append(f"   {meta['domain']}")
    if res.get("is_power"):
        lines.append(f"   Радиус сходимости: R = {res['radius']} "
                     f"({res['radius_how']})")
        lines.append(f"   Коэффициент c_n: {res['c_n']}")
    lines.append("")
    lines.append("3. ПРИЗНАКИ СХОДИМОСТИ")
    if res.get("q_median") is not None:
        q = res["q_median"]
        if q < 1:
            concl = "q < 1 — признак Д’Аламбера указывает на абсолютную сходимость"
        elif q > 1:
            concl = "q > 1 — признак Д’Аламбера указывает на расходимость"
        else:
            concl = "q ≈ 1 — признак Д’Аламбера не даёт ответа, нужны другие признаки"
        lines.append(f"   Признак Д’Аламбера: q = lim |a_(n+1)/a_n| ≈ {q:.4f}. {concl}.")
    lines.append(f"   Мажоранта Вейерштрасса: M_n = sup_x |a_n(x)|; "
                 f"Σ M_k ≈ {res['M_sum']:.4f}; "
                 f"ряд мажорант {'сходится' if res['M_converges'] else 'расходится'} "
                 f"(относительный прирост хвоста {res['M_growth']:.2e}).")
    lines.append("")
    lines.append("4. РАВНОМЕРНАЯ СХОДИМОСТЬ")
    lines.append(f"   {meta['uniform']}")
    trend = "убывает к нулю" if res["uniform_trend"] else "не стремится к нулю"
    lines.append("   Численно: M_n = sup_x |R_n(x)|:")
    for n, v in res["remainder_sup"]:
        lines.append(f"     n = {n:>4}: sup |R_n| = {v:.6g}")
    lines.append(f"   Поведение M_n: {trend}.")
    lines.append("")
    lines.append("5. ПРИМЕЧАНИЕ")
    lines.append(f"   {meta['note']}")
    lines.append("")
    lines.append("ВЫВОД")
    if res.get("is_power"):
        lines.append(f"   Ряд степенной с радиусом R = {res['radius']}; внутри "
                     f"интервала (-R, R) сходится абсолютно.")
    if res["uniform_trend"] and res["M_converges"]:
        lines.append("   Численные данные согласуются с равномерной (и абсолютной) "
                     "сходимостью на выбранном отрезке.")
    elif res["uniform_trend"]:
        lines.append("   Остаток убывает к нулю равномерно на выбранном отрезке.")
    else:
        lines.append("   Численные данные указывают на отсутствие равномерной "
                     "сходимости на выбранном отрезке (сходимость поточечная).")
    return "\n".join(lines)


def build_report_docx(meta, params, res) -> bytes:
    """Отчёт в формате DOCX (Times New Roman 14, полуторный интервал)."""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(14)
    pf = style.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.first_line_indent = Cm(1.25)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("ОТЧЁТ О СХОДИМОСТИ РЯДА")
    r.bold = True

    doc.add_paragraph(f"Ряд: {meta['name']}")
    doc.add_paragraph(f"Общий член: a_n = {meta['term_str']}")
    doc.add_paragraph(f"Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}")

    doc.add_heading("Параметры исследования", level=2)
    doc.add_paragraph(f"Отрезок x: [{params['x_min']}, {params['x_max']}]")
    doc.add_paragraph(f"Число членов для графиков: {params['n_max']}")

    doc.add_heading("Область сходимости", level=2)
    doc.add_paragraph(meta["domain"])
    if res.get("is_power"):
        doc.add_paragraph(f"Радиус сходимости: R = {res['radius']} "
                          f"({res['radius_how']})")

    doc.add_heading("Признаки сходимости", level=2)
    if res.get("q_median") is not None:
        doc.add_paragraph(
            f"Признак Д’Аламбера: q = lim |a_(n+1)/a_n| ≈ {res['q_median']:.4f}.")
    doc.add_paragraph(
        f"Мажоранта Вейерштрасса: M_n = sup_x |a_n(x)|; Σ M_k ≈ "
        f"{res['M_sum']:.4f}; ряд мажорант "
        f"{'сходится' if res['M_converges'] else 'расходится'}.")

    doc.add_heading("Равномерная сходимость", level=2)
    doc.add_paragraph(meta["uniform"])
    table = doc.add_table(rows=1, cols=2)
    hdr = table.rows[0].cells
    hdr[0].text = "n"
    hdr[1].text = "sup_x |R_n(x)|"
    for n, v in res["remainder_sup"]:
        row = table.add_row().cells
        row[0].text = str(n)
        row[1].text = f"{v:.6g}"

    doc.add_heading("Примечание", level=2)
    doc.add_paragraph(meta["note"])

    doc.add_heading("Вывод", level=2)
    if res.get("is_power"):
        doc.add_paragraph(f"Ряд степенной с радиусом сходимости "
                          f"R = {res['radius']}; внутри (-R, R) сходится абсолютно.")
    if res["uniform_trend"] and res["M_converges"]:
        doc.add_paragraph("Численные данные согласуются с равномерной "
                          "(и абсолютной) сходимостью на выбранном отрезке.")
    elif res["uniform_trend"]:
        doc.add_paragraph("Остаток убывает к нулю равномерно на выбранном отрезке.")
    else:
        doc.add_paragraph("Численные данные указывают на отсутствие равномерной "
                          "сходимости на выбранном отрезке.")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
