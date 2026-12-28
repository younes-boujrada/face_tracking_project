#!/usr/bin/env python3
"""Génère la présentation académique PowerPoint du projet (16:9, thème sombre).

Le script crée ``livrables/presentation_reconnaissance_faciale.pptx`` à partir
des informations réelles du projet v3.0.0 : quatre espaces, pipeline YuNet /
SFace, paramètres de ``RecognitionConfig``, stockage SQLite local et 112 tests.

Utilisation (depuis la racine du projet) :

    .\\.venv\\Scripts\\python.exe tools/generate_ppt.py

Si les captures ``livrables/captures/enregistrement.png`` et
``livrables/captures/reconnaissance.png`` existent, elles sont insérées
automatiquement dans la diapositive de démonstration ; sinon des cadres réservés
propres sont affichés.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "livrables" / "presentation_reconnaissance_faciale.pptx"
CAPTURES_DIR = ROOT / "livrables" / "captures"

# -- Palette alignée sur face_tracking/theme.py --------------------------------
BG = RGBColor.from_string("12161B")
PANEL = RGBColor.from_string("1A1F26")
FIELD = RGBColor.from_string("232A33")
BORDER = RGBColor.from_string("2A323C")
FG = RGBColor.from_string("E7ECF3")
MUTED = RGBColor.from_string("93A0B1")
ACCENT = RGBColor.from_string("F0B429")
ACCENT_DIM = RGBColor.from_string("2B2514")
ERROR = RGBColor.from_string("F87171")
SUCCESS = RGBColor.from_string("34D399")
WARN = RGBColor.from_string("FBBF24")
VIDEO_BG = RGBColor.from_string("0A0D11")
MUTED_BAR = RGBColor.from_string("556579")

TITLE_FONT = "Segoe UI"
BODY_FONT = "Segoe UI"
MONO_FONT = "Consolas"

SLIDE_W = 13.333
SLIDE_H = 7.5
X0 = 0.65
CONTENT_W = SLIDE_W - 2 * X0
TOTAL_SLIDES = 10

MEMBERS = ("BOUJRADA Younes", "EL AZIRHI Oussama", "MALDANI Moustafa")


# -- Utilitaires de dessin ------------------------------------------------------
def set_background(slide, color: RGBColor = BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x: float, y: float, w: float, h: float, color: RGBColor,
             line: RGBColor | None = None, line_width: float = 0.75):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    return shape


def add_card(slide, x: float, y: float, w: float, h: float, *, fill: RGBColor | None = PANEL,
             line: RGBColor | None = BORDER, line_width: float = 0.75, radius: float = 0.06,
             shape_type=MSO_SHAPE.ROUNDED_RECTANGLE):
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shape.adjustments[0] = radius
        except (IndexError, ValueError):
            pass
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    return shape


def add_circle(slide, x: float, y: float, diameter: float, *, fill: RGBColor | None = None,
               line: RGBColor | None = ACCENT, line_width: float = 1.0):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(diameter), Inches(diameter))
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    return shape


def _prepare_frame(tf, *, anchor=MSO_ANCHOR.TOP, margins: float = 0.0) -> None:
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margins)
    tf.margin_right = Inches(margins)
    tf.margin_top = Inches(margins)
    tf.margin_bottom = Inches(margins)


def _style_run(run, text: str, *, size: float, color: RGBColor, bold: bool = False,
               italic: bool = False, font: str = BODY_FONT) -> None:
    run.text = text
    face = run.font
    face.name = font
    face.size = Pt(size)
    face.bold = bold
    face.italic = italic
    face.color.rgb = color


def add_text(slide, x: float, y: float, w: float, h: float, text: str, *,
             size: float = 14, color: RGBColor = FG, bold: bool = False, italic: bool = False,
             font: str = BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing: float | None = None, space_after: float = 0, margins: float = 0.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    _prepare_frame(tf, anchor=anchor, margins=margins)
    lines = str(text).split("\n")
    for index, line in enumerate(lines):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.alignment = align
        if line_spacing is not None:
            paragraph.line_spacing = line_spacing
        if space_after:
            paragraph.space_after = Pt(space_after)
        run = paragraph.add_run()
        _style_run(run, line, size=size, color=color, bold=bold, italic=italic, font=font)
    return box


def add_line_runs(slide, x: float, y: float, w: float, h: float, runs, *,
                  size: float = 12, color: RGBColor = FG, bold: bool = False,
                  font: str = BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
                  margins: float = 0.0, line_spacing: float | None = None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    _prepare_frame(tf, anchor=anchor, margins=margins)
    paragraph = tf.paragraphs[0]
    paragraph.alignment = align
    if line_spacing is not None:
        paragraph.line_spacing = line_spacing
    for item in runs:
        if isinstance(item, str):
            text, opts = item, {}
        else:
            text, opts = item
        run = paragraph.add_run()
        _style_run(
            run, text,
            size=opts.get("size", size),
            color=opts.get("color", color),
            bold=opts.get("bold", bold),
            italic=opts.get("italic", False),
            font=opts.get("font", font),
        )
    return box


def _set_bullet(paragraph, bullet_color: RGBColor = ACCENT, char: str = "•", indent_in: float = 0.26) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buClr", "a:buFont", "a:buSzPct"):
        for element in pPr.findall(qn(tag)):
            pPr.remove(element)
    bu_clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = bu_clr.makeelement(qn("a:srgbClr"), {"val": str(bullet_color)})
    bu_clr.append(srgb)
    bu_font = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
    bu_char = pPr.makeelement(qn("a:buChar"), {"char": char})
    pPr.append(bu_clr)
    pPr.append(bu_font)
    pPr.append(bu_char)


def add_bullets(slide, x: float, y: float, w: float, h: float, items, *,
                size: float = 12.5, color: RGBColor = FG, bullet_color: RGBColor = ACCENT,
                lead_color: RGBColor = FG, desc_color: RGBColor = MUTED,
                space_after: float = 8, line_spacing: float = 1.12,
                anchor=MSO_ANCHOR.TOP, margins: float = 0.0, indent_in: float = 0.26,
                bullet_char: str = "•", font: str = BODY_FONT, separator: str = " — "):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    _prepare_frame(tf, anchor=anchor, margins=margins)
    for index, item in enumerate(items):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.line_spacing = line_spacing
        if index < len(items) - 1:
            paragraph.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, desc = item
            run = paragraph.add_run()
            _style_run(run, lead, size=size, color=lead_color, bold=True, font=font)
            if desc:
                sep_run = paragraph.add_run()
                _style_run(sep_run, separator, size=size, color=desc_color, font=font)
                desc_run = paragraph.add_run()
                _style_run(desc_run, desc, size=size, color=desc_color, font=font)
        else:
            run = paragraph.add_run()
            _style_run(run, str(item), size=size, color=color, font=font)
        _set_bullet(paragraph, bullet_color=bullet_color, char=bullet_char, indent_in=indent_in)
    return box


def add_chip(slide, x: float, y: float, w: float, h: float, text: str, *,
             fill: RGBColor = FIELD, line: RGBColor = BORDER, color: RGBColor = FG,
             size: float = 10, bold: bool = True, font: str = MONO_FONT):
    add_card(slide, x, y, w, h, fill=fill, line=line, line_width=0.6, radius=0.25)
    add_text(slide, x, y, w, h, text, size=size, color=color, bold=bold, font=font,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_brackets(slide, x: float, y: float, w: float, h: float, *, color: RGBColor = ACCENT,
                 length: float = 0.38, thickness: float = 0.035) -> None:
    add_rect(slide, x, y, length, thickness, color)
    add_rect(slide, x, y, thickness, length, color)
    add_rect(slide, x + w - length, y, length, thickness, color)
    add_rect(slide, x + w - thickness, y, thickness, length, color)
    add_rect(slide, x, y + h - thickness, length, thickness, color)
    add_rect(slide, x, y + h - length, thickness, length, color)
    add_rect(slide, x + w - length, y + h - thickness, length, thickness, color)
    add_rect(slide, x + w - thickness, y + h - length, thickness, length, color)


def add_arrow(slide, x: float, y: float, *, w: float = 0.22, h: float = 0.3,
              color: RGBColor = ACCENT):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


# -- Structure commune des diapositives ----------------------------------------
def add_footer(slide, number: int, *, with_rule: bool = True) -> None:
    if with_rule:
        add_rect(slide, X0, 7.01, CONTENT_W, 0.012, BORDER)
    add_text(
        slide, X0, 7.08, CONTENT_W - 1.2, 0.24,
        "EMSI Casablanca  •  5e année, Data Science & IA  •  Année universitaire 2026–2027",
        size=9.5, color=MUTED, font=BODY_FONT,
    )
    add_text(
        slide, SLIDE_W - X0 - 1.0, 7.08, 1.0, 0.24, f"{number:02d} / {TOTAL_SLIDES:02d}",
        size=9.5, color=MUTED, font=MONO_FONT, align=PP_ALIGN.RIGHT,
    )


def new_slide(prs: Presentation, kicker: str, title: str, number: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_rect(slide, X0, 0.38, 0.075, 0.22, ACCENT)
    add_text(slide, X0 + 0.16, 0.33, 8.0, 0.28, kicker, size=11.5, color=ACCENT, bold=True)
    add_text(slide, X0, 0.64, CONTENT_W - 0.8, 0.6, title, size=28, color=FG, bold=True,
             font=TITLE_FONT)
    add_text(slide, SLIDE_W - X0 - 1.0, 0.35, 1.0, 0.24, "v3.0.0", size=10, color=MUTED,
             font=MONO_FONT, align=PP_ALIGN.RIGHT)
    add_footer(slide, number)
    return slide


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# -- Diapositive 1 : titre -----------------------------------------------------
def slide_title(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)

    add_rect(slide, 0.65, 0.62, 0.075, 0.24, ACCENT)
    add_text(slide, 0.83, 0.58, 8.0, 0.3,
             "EMSI CASABLANCA  •  5e ANNÉE  •  FILIÈRE DATA SCIENCE & IA",
             size=11, color=ACCENT, bold=True)
    add_text(slide, 0.65, 1.0, 8.1, 0.78, "Reconnaissance faciale", size=40, color=FG,
             bold=True, font=TITLE_FONT)
    add_text(slide, 0.65, 1.74, 8.1, 0.72, "locale & suivi de visages", size=36, color=ACCENT,
             bold=True, font=TITLE_FONT)
    add_text(slide, 0.65, 2.58, 8.1, 0.38,
             "Système 100 % local, privacy-first — zéro cloud, zéro API externe",
             size=15, color=MUTED)
    add_rect(slide, 0.65, 3.12, 7.65, 0.012, BORDER)

    add_text(slide, 0.65, 3.30, 4.0, 0.24, "MEMBRES DU GROUPE", size=10, color=MUTED, bold=True)
    for index, name in enumerate(MEMBERS):
        card_x = 0.65 + index * 2.6
        add_card(slide, card_x, 3.64, 2.45, 1.12, fill=PANEL, line=BORDER)
        add_rect(slide, card_x + 0.17, 3.86, 0.05, 0.62, ACCENT)
        add_text(slide, card_x + 0.32, 3.81, 2.02, 0.35, name, size=12.5, color=FG, bold=True)
        add_text(slide, card_x + 0.32, 4.19, 2.02, 0.24, "Membre du groupe", size=9.5, color=MUTED)

    add_text(slide, 0.65, 5.12, 8.0, 0.32,
             "EMSI Casablanca — 5e année, Filière Data Science & IA",
             size=12.5, color=FG, bold=True)
    add_text(slide, 0.65, 5.46, 8.0, 0.28,
             "Année universitaire 2026–2027  •  Décembre 2026  •  Version 3.0.0",
             size=11, color=MUTED)

    # Visuel de droite : cadre de détection et briques locales.
    card_x, card_y, card_w, card_h = 8.95, 0.9, 3.72, 5.78
    add_card(slide, card_x, card_y, card_w, card_h, fill=PANEL, line=BORDER, radius=0.045)
    add_rect(slide, card_x + 0.28, card_y + 0.30, 0.045, 0.34, ACCENT)
    add_text(slide, card_x + 0.42, card_y + 0.25, 2.8, 0.28, "PIPELINE LOCAL", size=10.5,
             color=ACCENT, bold=True)
    add_text(slide, card_x + 0.42, card_y + 0.52, 2.8, 0.24, "4 étapes  •  0 appel réseau",
             size=10, color=MUTED)

    frame_x, frame_y, frame_w, frame_h = 9.72, 1.85, 2.18, 2.25
    add_card(slide, frame_x, frame_y, frame_w, frame_h, fill=VIDEO_BG, line=BORDER, radius=0.08)
    add_brackets(slide, frame_x + 0.14, frame_y + 0.16, frame_w - 0.28, frame_h - 0.32,
                 color=ACCENT, length=0.34, thickness=0.032)
    add_text(slide, frame_x, frame_y + 0.66, frame_w, 0.55, "128D", size=30, color=ACCENT,
             bold=True, font=MONO_FONT, align=PP_ALIGN.CENTER)
    add_text(slide, frame_x, frame_y + 1.28, frame_w, 0.28, "descripteur SFace", size=10,
             color=FG, align=PP_ALIGN.CENTER)
    add_text(slide, frame_x, frame_y + 1.55, frame_w, 0.24, "normalisé L2", size=9.5,
             color=MUTED, align=PP_ALIGN.CENTER)

    add_text(slide, card_x + 0.30, 4.24, 2.8, 0.22, "PIÈCES 100 % LOCALES", size=9.5,
             color=MUTED, bold=True)
    chips = (
        ("YuNet", "détection 5 points"),
        ("SFace", "embedding 128D"),
        ("SQLite", "data/visages.db"),
    )
    for index, (name, detail) in enumerate(chips):
        row_y = 4.53 + index * 0.65
        add_card(slide, card_x + 0.30, row_y, 3.12, 0.53, fill=FIELD, line=BORDER, radius=0.14)
        add_text(slide, card_x + 0.45, row_y + 0.13, 1.0, 0.26, name, size=10.5, color=ACCENT,
                 bold=True, font=MONO_FONT)
        add_text(slide, card_x + 1.48, row_y + 0.15, 1.85, 0.24, detail, size=9.5, color=FG)

    add_text(slide, SLIDE_W - X0 - 1.0, 7.08, 1.0, 0.24, "01 / 10", size=9.5, color=MUTED,
             font=MONO_FONT, align=PP_ALIGN.RIGHT)
    set_notes(slide, """
Bonjour, nous présentons notre projet de système local de reconnaissance faciale
et de suivi de visages, version 3.0.0. L'objectif est de montrer qu'une chaîne
complète de détection, reconnaissance et stockage peut fonctionner entièrement
sur un ordinateur, sans cloud ni API externe. Le projet est réalisé à EMSI
Casablanca en 5e année Data Science & IA par Younes, Oussama et Moustafa.
""")


# -- Diapositive 2 : problématique & objectifs ---------------------------------
def slide_problem(prs: Presentation) -> None:
    slide = new_slide(prs, "PROBLÉMATIQUE & OBJECTIFS",
                      "Pourquoi un système 100 % local ?", 2)

    panels = (
        (0.65, "LE CONSTAT", "Données sensibles, services opaques", [
            ("Biométrie sensible", "une image de visage est une donnée personnelle à protéger"),
            ("Cloud & API tierces", "envoi d'images hors machine, coûts et dépendance à Internet"),
            ("Boîte noire", "peu de visibilité sur le stockage et l'usage des données"),
            ("Contrainte de démonstration", "l'établissement doit pouvoir fonctionner hors ligne"),
        ]),
        (6.78, "NOS OBJECTIFS", "Local, privé, contrôlé", [
            ("100 % local", "détection, alignement, matching et stockage sur la machine"),
            ("Zéro cloud / zéro API", "aucune image transmise, aucun service payant, aucun compte"),
            ("Privacy-first", "base vide au départ ; « Personne inconnue » sans détail personnel"),
            ("Décision humaine", "aucune validation automatique : l'utilisateur Valide ou Refuse"),
        ]),
    )
    for panel_x, label, heading, items in panels:
        add_card(slide, panel_x, 1.55, 5.9, 4.0, fill=PANEL, line=BORDER, radius=0.035)
        add_text(slide, panel_x + 0.32, 1.78, 4.0, 0.24, label, size=10.5, color=ACCENT, bold=True)
        add_text(slide, panel_x + 0.32, 2.05, 5.25, 0.4, heading, size=18, color=FG, bold=True,
                 font=TITLE_FONT)
        add_bullets(slide, panel_x + 0.32, 2.63, 5.25, 2.72, items, size=12.2,
                    lead_color=FG, desc_color=MUTED, space_after=10, line_spacing=1.1)

    add_card(slide, 0.65, 5.78, CONTENT_W, 0.85, fill=PANEL, line=ACCENT, line_width=0.9,
             radius=0.06)
    add_rect(slide, 0.65, 5.78, 0.075, 0.85, ACCENT)
    add_text(slide, 0.98, 5.94, 6.9, 0.5, "« Aucune image ne quitte l'ordinateur. »",
             size=19, color=FG, bold=True)
    add_text(slide, 7.7, 5.97, 4.7, 0.5,
             "Les modèles et les données restent sur le poste, même sans Internet.",
             size=11.2, color=MUTED, align=PP_ALIGN.RIGHT)
    set_notes(slide, """
Le point de départ est simple : une image de visage est une donnée personnelle
sensible. Les solutions cloud impliquent d'envoyer ces images à un tiers, avec
des coûts récurrents et une dépendance à la connexion. Nous avons donc posé trois
objectifs : tout traiter localement, garantir la confidentialité dès la
conception, et garder l'humain comme seul décideur d'une validation d'identité.
""")


# -- Diapositive 3 : les quatre espaces ----------------------------------------
def slide_spaces(prs: Presentation) -> None:
    slide = new_slide(prs, "VUE D'ENSEMBLE", "Quatre espaces, un seul système local", 3)
    cards = (
        ("01", "GALERIE", "Enregistrement", "Construire la galerie locale", [
            "Caméra + contrôle qualité",
            "Fiche d'état civil complète",
            "Photo JPEG + descripteur 128D",
            "Anti-doublon CIN et visage",
        ]),
        ("02", "TEMPS RÉEL", "Reconnaissance", "Identifier en temps réel", [
            "Flux caméra annoté",
            "Score cosinus + marge",
            "Vivacité et 3 confirmations",
            "Valider / Refuser manuellement",
        ]),
        ("03", "ADMINISTRATION", "Gestion des personnes", "Administrer les fiches", [
            "Recherche sans accents",
            "Modifier les informations",
            "Remplacer la photo",
            "Supprimer fiche, photo, historique",
        ]),
        ("04", "SUIVI", "Suivi", "Le moteur de suivi historique", [
            "YuNet ou Haar au choix",
            "IDs, lissage, traînées",
            "Multi-visages temps réel",
            "CLI vidéo / image / webcam",
        ]),
    )
    card_w, gap = 2.9, 0.145
    for index, (num, tag, title, subtitle, features) in enumerate(cards):
        card_x = X0 + index * (card_w + gap)
        add_card(slide, card_x, 1.58, card_w, 4.85, fill=PANEL, line=BORDER, radius=0.04)
        add_text(slide, card_x + 0.22, 1.78, 0.6, 0.24, num, size=11, color=ACCENT, bold=True,
                 font=MONO_FONT)
        add_text(slide, card_x + 0.75, 1.80, card_w - 0.95, 0.22, tag, size=8.5, color=MUTED,
                 bold=True, align=PP_ALIGN.RIGHT)
        add_rect(slide, card_x + 0.22, 2.13, 0.5, 0.04, ACCENT)
        title_size = 15.5 if len(title) > 16 else 16.5
        add_text(slide, card_x + 0.22, 2.26, card_w - 0.44, 0.36, title, size=title_size,
                 color=FG, bold=True, font=TITLE_FONT)
        add_text(slide, card_x + 0.22, 2.66, card_w - 0.44, 0.3, subtitle, size=10.3, color=MUTED)
        add_rect(slide, card_x + 0.22, 3.08, card_w - 0.44, 0.012, BORDER)
        add_bullets(slide, card_x + 0.22, 3.22, card_w - 0.40, 2.95, features, size=11,
                    color=FG, bullet_color=ACCENT, space_after=8, line_spacing=1.1,
                    indent_in=0.22)
    add_text(slide, X0, 6.58, CONTENT_W, 0.28,
             "Point d'entrée unique : python main.py  •  thème sombre cohérent (#12161b / #f0b429)  •  barre latérale : navigation, compteur, état des modèles",
             size=10.5, color=MUTED)
    set_notes(slide, """
L'application s'organise en quatre espaces accessibles depuis une barre latérale
commune. Enregistrement construit la galerie avec une photo de référence et une
fiche. Reconnaissance identifie en direct un candidat et laisse l'utilisateur
valider ou refuser. Gestion des personnes permet de rechercher, modifier,
remplacer la photo ou supprimer une fiche. Suivi conserve le moteur historique de
détection et de pistage multi-visages, également disponible en ligne de commande.
""")


# -- Diapositive 4 : pipeline technique ----------------------------------------
def slide_pipeline(prs: Presentation) -> None:
    slide = new_slide(prs, "PIPELINE TECHNIQUE", "De l'image au descripteur, puis au score", 4)
    steps = (
        ("01", "Caméra", "flux caméra, vidéo ou image fixe", "OpenCV VideoCapture", False),
        ("02", "Détection YuNet", "visage + 5 points de repère", "cv2.FaceDetectorYN", False),
        ("03", "Alignement SFace", "recadrage canonique du visage", "FaceRecognizerSF.alignCrop", False),
        ("04", "Descripteur 128D", "vecteur float32 normalisé L2", "FaceRecognizerSF.feature", True),
        ("05", "Similarité cosinus", "produit scalaire contre la galerie", "seuil 0,40  •  marge 0,08", True),
    )
    card_w, gap = 2.18, 0.28
    for index, (num, title, desc, tag, key) in enumerate(steps):
        card_x = X0 + index * (card_w + gap)
        fill = ACCENT_DIM if key else PANEL
        line = ACCENT if key else BORDER
        add_card(slide, card_x, 1.75, card_w, 2.02, fill=fill, line=line,
                 line_width=1.4 if key else 0.75, radius=0.06)
        add_text(slide, card_x + 0.16, 1.88, 0.5, 0.22, num, size=10.5, color=ACCENT, bold=True,
                 font=MONO_FONT)
        add_text(slide, card_x + 0.16, 2.13, card_w - 0.3, 0.33, title, size=14.2, color=FG,
                 bold=True, font=TITLE_FONT)
        add_text(slide, card_x + 0.16, 2.57, card_w - 0.3, 0.56, desc, size=10, color=MUTED,
                 line_spacing=1.05)
        add_text(slide, card_x + 0.16, 3.30, card_w - 0.28, 0.42, tag, size=8.2,
                 color=ACCENT if key else MUTED, font=MONO_FONT, line_spacing=1.0)
        if index < len(steps) - 1:
            add_arrow(slide, card_x + card_w + 0.025, 2.61, w=0.22, h=0.30)

    # Règle de décision.
    add_card(slide, 0.65, 4.20, 5.9, 2.15, fill=PANEL, line=BORDER, radius=0.04)
    add_text(slide, 0.90, 4.38, 4.0, 0.24, "RÈGLE DE DÉCISION", size=10.5, color=ACCENT, bold=True)
    add_text(slide, 0.90, 4.73, 2.15, 0.34, "score ≥ 0,40", size=15.5, color=ACCENT, bold=True,
             font=MONO_FONT)
    add_text(slide, 3.15, 4.78, 3.0, 0.28, "similarité minimale", size=12, color=FG)
    add_text(slide, 0.90, 5.20, 2.45, 0.34, "score1 − score2 ≥ 0,08", size=13.6, color=ACCENT,
             bold=True, font=MONO_FONT)
    add_text(slide, 3.48, 5.24, 2.8, 0.28, "marge anti-confusion", size=12, color=FG)
    add_rect(slide, 0.90, 5.68, 5.35, 0.012, BORDER)
    add_line_runs(slide, 0.90, 5.80, 5.35, 0.3, [
        ("Sinon → ", {"color": MUTED, "bold": True}),
        ("Personne inconnue", {"color": ERROR, "bold": True}),
        (" (aucun détail affiché)", {"color": MUTED}),
    ], size=12.2)

    # Garanties de session.
    add_card(slide, 6.78, 4.20, 5.9, 2.15, fill=PANEL, line=BORDER, radius=0.04)
    add_text(slide, 7.03, 4.38, 4.0, 0.24, "GARANTIES DE SESSION", size=10.5, color=ACCENT, bold=True)
    add_bullets(slide, 7.03, 4.72, 5.40, 1.50, [
        "3 images cohérentes avant d'afficher une identité",
        "12 images sans visage → réinitialisation complète",
        "Descripteurs L2 : cosinus = produit scalaire dans [−1, 1]",
        "Galerie relue depuis SQLite local à chaque session",
    ], size=11.5, color=FG, bullet_color=ACCENT, space_after=5, line_spacing=1.05,
        indent_in=0.24)
    set_notes(slide, """
Le pipeline est entièrement exécuté par OpenCV. YuNet localise le visage et fournit
cinq points de repère. SFace aligne alors le visage, puis calcule un descripteur
de 128 flottants normalisé en norme L2. La similarité cosinus se réduit donc au
produit scalaire entre le vecteur requête et chaque profil de la galerie. Un
candidat n'est retenu que si le meilleur score dépasse 0,40 et devance le
deuxième profil d'au moins 0,08 ; sinon on affiche « Personne inconnue ».
""")


# -- Diapositive 5 : qualité, vivacité & validation ----------------------------
def slide_quality(prs: Presentation) -> None:
    slide = new_slide(prs, "FIABILITÉ & SÉCURITÉ", "Qualité, vivacité & validation humaine", 5)
    cards = (
        ("QUALITÉ DU VISAGE", "Contrôle qualité avant capture", [
            "Taille : 110 px pour enregistrer, 80 px pour reconnaître",
            "Score YuNet ≥ 0,70 et netteté Laplacien ≥ 15",
            "Visage de face : proxy de lacet ≤ 0,35",
            "Refus clair : visage trop petit, flou ou de profil",
        ]),
        ("DÉFI DE VIVACITÉ", "Anti-photo par géométrie du visage", [
            "Référence : médiane du proxy de lacet sur 3 images",
            "Mouvement du nez perpendiculaire à l'axe yeux–bouche",
            "Variation ≥ 0,07 sur 2 images, délai maximal 10 s",
            "Une photo plane déplacée ou inclinée ne déclenche rien",
        ]),
        ("STABILITÉ & ANTI-CONFUSION", "Trois confirmations, seuil et marge", [
            "3 images cohérentes avant d'afficher un nom",
            "Seuil 0,40 ET marge de 0,08 sur le deuxième profil",
            "12 images sans visage → retour à l'état neutre",
            "Anti-doublon à l'enregistrement : similarité 0,55",
        ]),
        ("VALIDATION HUMAINE", "L'administrateur décide toujours", [
            "Boutons Valider / Refuser toujours requis",
            "Trace SQLite : résultat, confiance, horodatage",
            "Effacement immédiat si inconnu ou personne différente",
            "Aucune photo ni détail sans candidat stable",
        ]),
    )
    card_w, card_h = 5.92, 2.18
    positions = ((0.65, 1.58), (6.76, 1.58), (0.65, 3.93), (6.76, 3.93))
    for (card_x, card_y), (tag, title, bullets) in zip(positions, cards):
        add_card(slide, card_x, card_y, card_w, card_h, fill=PANEL, line=BORDER, radius=0.045)
        add_text(slide, card_x + 0.26, card_y + 0.17, card_w - 0.5, 0.22, tag, size=9.5,
                 color=ACCENT, bold=True)
        add_text(slide, card_x + 0.26, card_y + 0.40, card_w - 0.5, 0.34, title, size=16,
                 color=FG, bold=True, font=TITLE_FONT)
        add_bullets(slide, card_x + 0.26, card_y + 0.86, card_w - 0.48, 1.22, bullets, size=11,
                    color=FG, bullet_color=ACCENT, space_after=4, line_spacing=1.04,
                    indent_in=0.23)

    add_card(slide, 0.65, 6.24, CONTENT_W, 0.43, fill=PANEL, line=ACCENT, line_width=0.75,
             radius=0.1)
    add_rect(slide, 0.65, 6.24, 0.07, 0.43, ACCENT)
    add_text(slide, 0.92, 6.31, CONTENT_W - 0.45, 0.3,
             "Limite assumée : une vidéo d'un vrai visage rejouée sur un écran peut tromper cette heuristique géométrique.",
             size=11.3, color=WARN)
    set_notes(slide, """
Avant toute capture, le visage doit être assez grand, net, détecté avec un score
suffisant et de face. La vivacité est une heuristique sans modèle supplémentaire :
on mesure le déplacement du nez perpendiculairement à l'axe yeux-bouche, ce qui
traduit une rotation de la tête qu'une photo plane ne produit pas. Trois
confirmations sont nécessaires pour afficher un nom, avec seuil et marge. Enfin,
la validation reste toujours manuelle et chaque décision est tracée en base.
""")


# -- Diapositive 6 : architecture logicielle & base locale ---------------------
def slide_architecture(prs: Presentation) -> None:
    slide = new_slide(prs, "ARCHITECTURE LOGICIELLE", "Modules testables, données strictement locales", 6)
    layers = (
        ("01  •  INTERFACE", "Tkinter / ttk", "app.py  •  *_page.py  •  theme.py",
         "Navigation 4 espaces, fiches, aperçu caméra, thème sombre partagé"),
        ("02  •  CAPTURE", "Fil caméra dédié", "camera.py",
         "Capture dans un thread ; files de messages et images PPM vers Tkinter"),
        ("03  •  MOTEUR", "Reconnaissance & suivi", "recognition.py  •  pipeline.py",
         "YuNet, SFace, qualité, vivacité, matching ; détection et suivi multi-visages"),
        ("04  •  PERSISTANCE", "Base locale", "database.py",
         "SQLite + photos ; une connexion par opération, accessible interface et caméra"),
    )
    layer_y, layer_h, layer_gap = 1.58, 1.04, 0.14
    for index, (label, title, modules, description) in enumerate(layers):
        y = layer_y + index * (layer_h + layer_gap)
        add_card(slide, 0.65, y, 5.85, layer_h, fill=PANEL, line=BORDER, radius=0.05)
        add_rect(slide, 0.65, y, 0.055, layer_h, ACCENT)
        add_text(slide, 0.88, y + 0.11, 2.5, 0.2, label, size=8.6, color=ACCENT, bold=True,
                 font=MONO_FONT)
        add_text(slide, 0.88, y + 0.30, 2.6, 0.28, title, size=14, color=FG, bold=True,
                 font=TITLE_FONT)
        add_text(slide, 3.55, y + 0.32, 2.78, 0.24, modules, size=8.6, color=MUTED,
                 font=MONO_FONT, align=PP_ALIGN.RIGHT)
        add_text(slide, 0.88, y + 0.66, 5.35, 0.28, description, size=10.3, color=MUTED)

    panel_x, panel_y, panel_w, panel_h = 6.75, 1.58, 5.93, 4.72
    add_card(slide, panel_x, panel_y, panel_w, panel_h, fill=PANEL, line=BORDER, radius=0.04)
    add_text(slide, panel_x + 0.30, panel_y + 0.20, 4.5, 0.22, "STOCKAGE LOCAL", size=10.5,
             color=ACCENT, bold=True)
    add_text(slide, panel_x + 0.30, panel_y + 0.46, 5.25, 0.34,
             "data/visages.db + data/photos/", size=15, color=FG, bold=True, font=MONO_FONT)

    # Table personnes.
    tx, ty, tw, th = panel_x + 0.30, panel_y + 0.95, 5.33, 1.68
    add_card(slide, tx, ty, tw, th, fill=FIELD, line=BORDER, radius=0.05)
    add_text(slide, tx + 0.18, ty + 0.10, 3.0, 0.25, "personnes", size=11, color=ACCENT,
             bold=True, font=MONO_FONT)
    add_text(slide, tx + 0.18, ty + 0.42, tw - 0.36, 1.15,
             "id  •  nom  •  prenom  •  cin_normalise UNIQUE\n"
             "photo_fichier  •  visage_embedding BLOB (128D)\n"
             "date_creation  •  date_modification  •  modele_embedding",
             size=9.2, color=FG, font=MONO_FONT, line_spacing=1.3)

    # Table validations.
    vx, vy, vw, vh = panel_x + 0.30, panel_y + 2.75, 5.33, 0.92
    add_card(slide, vx, vy, vw, vh, fill=FIELD, line=BORDER, radius=0.05)
    add_text(slide, vx + 0.18, vy + 0.10, 3.0, 0.25, "validations", size=11, color=ACCENT,
             bold=True, font=MONO_FONT)
    add_text(slide, vx + 0.18, vy + 0.40, vw - 0.36, 0.45,
             "personne_id → FK CASCADE  •  resultat (valide/refuse)\nconfiance  •  date_heure",
             size=9.2, color=FG, font=MONO_FONT, line_spacing=1.25)

    # Photos.
    px, py, pw, ph = panel_x + 0.30, panel_y + 3.79, 5.33, 0.58
    add_card(slide, px, py, pw, ph, fill=FIELD, line=BORDER, radius=0.12)
    add_text(slide, px + 0.18, py + 0.17, 2.9, 0.26, "data/photos/person_<uuid>.jpg",
             size=9.8, color=ACCENT, bold=True, font=MONO_FONT)
    add_text(slide, px + 3.2, py + 0.18, 1.95, 0.24, "JPEG qualité 95", size=9.5, color=MUTED,
             align=PP_ALIGN.RIGHT)
    add_text(slide, panel_x + 0.30, panel_y + 4.44, 5.3, 0.22,
             "Base vide au premier lancement — aucune donnée de démonstration",
             size=9.2, color=MUTED)

    add_text(slide, X0, 6.47, CONTENT_W, 0.28,
             "1 connexion SQLite par opération  •  data/ et output/ exclus de Git  •  suppression en cascade (fiche + photo + validations)",
             size=10.5, color=MUTED)
    set_notes(slide, """
Le code est découpé en modules testables : interface Tkinter, fil caméra, moteur
de reconnaissance et persistance. Le fil caméra communique par files et images
PPM, et chaque opération SQLite ouvre sa propre connexion. Tout est stocké dans
data/visages.db et data/photos/. La base démarre vide et la suppression d'une
personne efface en cascade sa fiche, son descripteur, sa photo et ses validations.
""")


# -- Diapositive 7 : tests & validation ----------------------------------------
def slide_tests(prs: Presentation) -> None:
    slide = new_slide(prs, "TESTS & VALIDATION", "112 tests automatisés, tous au vert", 7)
    kpis = (
        ("112", "tests automatisés — OK", "unittest  •  ~1,5 s", 30),
        ("57", "nouveaux tests", "base, reconnaissance, caméra, UI", 30),
        ("4/4", "modèles vérifiés", "YuNet, SFace, 2 cascades Haar", 30),
        ("100 %", "local & hors ligne", "0 API externe  •  0 cloud", 27),
    )
    card_w, gap, card_y, card_h = 2.9, 0.145, 1.58, 1.42
    for index, (value, label, sub, value_size) in enumerate(kpis):
        card_x = X0 + index * (card_w + gap)
        add_card(slide, card_x, card_y, card_w, card_h, fill=PANEL, line=BORDER, radius=0.05)
        add_text(slide, card_x + 0.20, card_y + 0.12, card_w - 0.35, 0.52, value, size=value_size,
                 color=ACCENT, bold=True, font=MONO_FONT)
        add_text(slide, card_x + 0.20, card_y + 0.69, card_w - 0.32, 0.26, label, size=11.5,
                 color=FG, bold=True)
        add_text(slide, card_x + 0.20, card_y + 0.98, card_w - 0.32, 0.24, sub, size=9.2,
                 color=MUTED)

    # Répartition des tests.
    panel_x, panel_y, panel_w, panel_h = 0.65, 3.22, 5.9, 3.05
    add_card(slide, panel_x, panel_y, panel_w, panel_h, fill=PANEL, line=BORDER, radius=0.04)
    add_text(slide, panel_x + 0.22, panel_y + 0.17, 4.5, 0.24, "RÉPARTITION DES 112 TESTS",
             size=10.5, color=ACCENT, bold=True)
    add_text(slide, panel_x + 0.22, panel_y + 0.44, 4.5, 0.24,
             "55 tests existants + 57 nouveaux", size=10, color=MUTED)
    rows = (
        ("Suivi & socle existant", 55, MUTED_BAR),
        ("Reconnaissance & vivacité", 31, ACCENT),
        ("Enregistrement", 10, ACCENT),
        ("Base locale", 8, ACCENT),
        ("Fil caméra", 8, ACCENT),
    )
    track_x = panel_x + 2.62
    track_w = 2.15
    for index, (label, value, bar_color) in enumerate(rows):
        row_y = panel_y + 0.86 + index * 0.40
        add_text(slide, panel_x + 0.22, row_y - 0.02, 2.32, 0.26, label, size=10, color=FG)
        add_card(slide, track_x, row_y + 0.04, track_w, 0.16, fill=FIELD, line=None, radius=0.5)
        add_card(slide, track_x, row_y + 0.04, max(0.10, track_w * value / 55.0), 0.16,
                 fill=bar_color, line=None, radius=0.5)
        add_text(slide, panel_x + panel_w - 0.82, row_y - 0.02, 0.6, 0.26, str(value), size=10,
                 color=FG, bold=True, font=MONO_FONT, align=PP_ALIGN.RIGHT)

    # Stack et vérifications.
    rx, ry, rw, rh = 6.78, 3.22, 5.9, 3.05
    add_card(slide, rx, ry, rw, rh, fill=PANEL, line=BORDER, radius=0.04)
    add_text(slide, rx + 0.22, ry + 0.17, 4.5, 0.24, "STACK & VÉRIFICATIONS", size=10.5,
             color=ACCENT, bold=True)
    chips = ("Python 3.11", "OpenCV 4.14", "Tkinter / ttk", "SQLite", "unittest", "Windows 11")
    chip_w, chip_gap = 1.72, 0.09
    for index, chip in enumerate(chips):
        col, row = index % 3, index // 3
        chip_x = rx + 0.22 + col * (chip_w + chip_gap)
        chip_y = ry + 0.52 + row * 0.42
        add_chip(slide, chip_x, chip_y, chip_w, 0.32, chip, size=9.2)
    add_bullets(slide, rx + 0.22, ry + 1.44, rw - 0.44, 1.22, [
        ("Tests", "python -m unittest discover -s tests -q"),
        ("Modèles", "python tools/fetch_models.py --check"),
        ("Détecteurs", "python main.py --list-detectors"),
        ("Smoke GUI", "4 espaces, fiche candidat, effacement inconnu"),
    ], size=10.3, lead_color=FG, desc_color=MUTED, bullet_color=ACCENT, space_after=4,
        line_spacing=1.03, indent_in=0.22)
    add_text(slide, rx + 0.22, ry + 2.67, rw - 0.44, 0.24, "Ran 112 tests — OK",
             size=10, color=ACCENT, bold=True, font=MONO_FONT)

    add_text(slide, X0, 6.42, CONTENT_W, 0.34,
             "Précision : aucun jeu de démonstration livré — tools/evaluate.py mesure vos propres vidéos avec vérité terrain (JSON).",
             size=10.5, color=MUTED)
    set_notes(slide, """
La suite de tests compte 112 tests unittest, tous au vert en environ une seconde et
demie : 55 tests existants du moteur de suivi et 57 nouveaux pour la base locale,
la reconnaissance et la vivacité, l'enregistrement et le fil caméra. Les quatre
modèles sont vérifiés par empreinte SHA-256. Un test de fumée a aussi validé la
navigation dans les quatre espaces et l'effacement des données sur inconnu. Nous
ne revendiquons pas de benchmark de précision sur données réelles : l'outil
evaluate.py est fourni pour mesurer vos propres vidéos annotées.
""")


# -- Diapositive 8 : démonstration / captures ----------------------------------
def add_screenshot_frame(slide, x: float, y: float, w: float, h: float, label: str,
                         image_path: Path) -> None:
    add_card(slide, x, y, w, h, fill=PANEL, line=BORDER, radius=0.04)
    inner_x, inner_y, inner_w, inner_h = x + 0.14, y + 0.14, w - 0.28, h - 0.28
    add_card(slide, inner_x, inner_y, inner_w, inner_h, fill=VIDEO_BG, line=BORDER, radius=0.035)

    if image_path.exists():
        with Image.open(image_path) as image:
            pixel_w, pixel_h = image.size
        pad = 0.06
        avail_w, avail_h = inner_w - 2 * pad, inner_h - 2 * pad
        scale = min(avail_w / pixel_w, avail_h / pixel_h)
        pic_w, pic_h = pixel_w * scale, pixel_h * scale
        pic_x = inner_x + (inner_w - pic_w) / 2
        pic_y = inner_y + (inner_h - pic_h) / 2
        slide.shapes.add_picture(str(image_path), Inches(pic_x), Inches(pic_y),
                                 Inches(pic_w), Inches(pic_h))
    else:
        add_brackets(slide, inner_x + 0.16, inner_y + 0.16, inner_w - 0.32, inner_h - 0.32,
                     color=ACCENT, length=0.40, thickness=0.034)
        center_x = x + w / 2
        add_card(slide, center_x - 0.48, 2.62, 0.96, 0.64, fill=FIELD, line=ACCENT,
                 line_width=1.0, radius=0.12)
        add_circle(slide, center_x - 0.15, 2.76, 0.30, fill=VIDEO_BG, line=ACCENT, line_width=1.0)
        add_rect(slide, center_x - 0.24, 2.55, 0.48, 0.08, ACCENT)
        add_text(slide, x + 0.4, 3.47, w - 0.8, 0.34, "Capture d'écran à insérer",
                 size=16, color=FG, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.4, 3.88, w - 0.8, 0.28, str(image_path.relative_to(ROOT)).replace("\\", "/"),
                 size=10.5, color=ACCENT, bold=True, font=MONO_FONT, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.4, 4.24, w - 0.8, 0.26,
                 "Déposez le PNG ou insérez l'image dans PowerPoint",
                 size=10, color=MUTED, align=PP_ALIGN.CENTER)

    pill_w = 1.85
    add_card(slide, x + 0.32, y + 0.30, pill_w, 0.32, fill=ACCENT, line=None, radius=0.5)
    add_text(slide, x + 0.32, y + 0.30, pill_w, 0.32, label, size=10, color=BG, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def slide_demo(prs: Presentation) -> None:
    slide = new_slide(prs, "DÉMONSTRATION", "Enregistrement & reconnaissance en action", 8)
    add_screenshot_frame(slide, 0.65, 1.58, 5.9, 4.35, "ENREGISTREMENT",
                         CAPTURES_DIR / "enregistrement.png")
    add_screenshot_frame(slide, 6.78, 1.58, 5.9, 4.35, "RECONNAISSANCE",
                         CAPTURES_DIR / "reconnaissance.png")
    add_text(slide, 0.65, 6.02, 5.9, 0.42,
             "Aperçu caméra + contrôle qualité en direct  •  fiche d'état civil  •  photo + descripteur 128D",
             size=10.3, color=MUTED, line_spacing=1.05)
    add_text(slide, 6.78, 6.02, 5.9, 0.42,
             "Flux annoté + fiche candidat  •  score, vivacité  •  boutons Valider / Refuser",
             size=10.3, color=MUTED, line_spacing=1.05)
    add_text(slide, X0, 6.58, CONTENT_W, 0.28,
             "Gestion des personnes : recherche sans accents, modification, remplacement de photo, suppression — livrables/captures/gestion.png",
             size=10.3, color=MUTED)
    set_notes(slide, """
Cette diapositive est prévue pour les captures réelles de l'application. Déposez
les images dans livrables/captures/ sous les noms enregistrement.png et
reconnaissance.png, puis relancez tools/generate_ppt.py : elles seront insérées
automatiquement. Sinon, utilisez PowerPoint pour remplacer les cadres réservés.
Montrez à gauche la capture du visage et la fiche, à droite le candidat reconnu
avec les boutons Valider et Refuser.
""")


# -- Diapositive 9 : limites, confidentialité & perspectives -------------------
def slide_limits(prs: Presentation) -> None:
    slide = new_slide(prs, "LIMITES & PERSPECTIVES", "Limites, confidentialité & perspectives", 9)
    columns = (
        ("LIMITES CONNUES", WARN, "Ce que le système ne couvre pas", [
            "Vivacité heuristique : une vidéo rejouée sur écran peut la tromper",
            "Pas de chiffrement applicatif au repos : droits du système de fichiers",
            "Matching linéaire O(N) : adapté à quelques centaines de profils",
            "Seuils par défaut sans calibration sur un jeu de données réel",
            "Desktop mono-utilisateur : ni rôles, ni exécutable signé",
        ]),
        ("CONFIDENTIALITÉ", SUCCESS, "Privacy-first par conception", [
            "Aucun appel réseau à l'exécution",
            "Base vide au premier lancement : aucune donnée fictive",
            "« Personne inconnue » n'affiche aucun détail personnel",
            "Suppression en cascade : fiche, photo, validations",
            "data/ et output/ exclus du dépôt Git ; suppression manuelle possible",
        ]),
        ("PERSPECTIVES", ACCENT, "Renforcer et passer à l'échelle", [
            "Modèle anti-usurpation dédié (MiniFASNet / PAD)",
            "Chiffrement SQLCipher & journal d'audit consultable",
            "Index vectoriel FAISS et gestion multi-caméras",
            "Export/import sécurisé, rôles administrateur, exe signé",
            "Évaluation de précision sur jeu consenti (tools/evaluate.py)",
        ]),
    )
    col_w, gap, col_y, col_h = 3.87, 0.21, 1.58, 4.65
    for index, (label, accent, heading, bullets) in enumerate(columns):
        col_x = X0 + index * (col_w + gap)
        add_card(slide, col_x, col_y, col_w, col_h, fill=PANEL, line=BORDER, radius=0.04)
        add_rect(slide, col_x + 0.25, col_y + 0.22, 0.42, 0.04, accent)
        add_text(slide, col_x + 0.25, col_y + 0.36, col_w - 0.45, 0.24, label, size=9.8,
                 color=accent, bold=True)
        add_text(slide, col_x + 0.25, col_y + 0.64, col_w - 0.45, 0.62, heading, size=15.5,
                 color=FG, bold=True, font=TITLE_FONT, line_spacing=1.0)
        add_bullets(slide, col_x + 0.25, col_y + 1.40, col_w - 0.45, 3.08, bullets, size=10.7,
                    color=FG, bullet_color=accent, space_after=8, line_spacing=1.08,
                    indent_in=0.22)

    add_card(slide, 0.65, 6.42, CONTENT_W, 0.42, fill=PANEL, line=BORDER, radius=0.1)
    add_rect(slide, 0.65, 6.42, 0.07, 0.42, ACCENT)
    add_text(slide, 0.65, 6.49, CONTENT_W, 0.3,
             "Principe directeur : le système propose un candidat, l'humain décide.",
             size=13, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)
    set_notes(slide, """
Nous assumons plusieurs limites. La vivacité est géométrique et heuristique : elle
arrête une photo plane, mais pas une vidéo d'un vrai visage rejouée sur un écran ;
un modèle PAD dédié serait la prochaine étape. La base n'est pas chiffrée au niveau
applicatif et le matching reste linéaire. Côté confidentialité, tout reste sur la
machine : aucun appel réseau, base vide au départ, effacement immédiat des détails
sur inconnu et suppression en cascade. Les perspectives couvrent la sécurité, le
passage à l'échelle et l'évaluation sur un jeu de données consenti.
""")


# -- Diapositive 10 : conclusion & merci ---------------------------------------
def slide_thanks(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_card(slide, 0.45, 0.42, 12.43, 6.45, fill=None, line=BORDER, line_width=0.8, radius=0.03)
    # Rappel visuel discret des coins.
    add_rect(slide, 0.45, 0.42, 0.07, 0.95, ACCENT)
    add_rect(slide, 0.45, 0.42, 0.95, 0.07, ACCENT)

    add_text(slide, 1.0, 1.08, 11.33, 0.28, "CONCLUSION & ÉCHANGES", size=11.5, color=ACCENT,
             bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, 1.0, 1.45, 11.33, 1.25, "Merci.", size=60, color=FG, bold=True,
             font=TITLE_FONT, align=PP_ALIGN.CENTER)
    add_text(slide, 1.0, 2.68, 11.33, 0.52, "Questions & échanges", size=26, color=ACCENT,
             bold=True, font=TITLE_FONT, align=PP_ALIGN.CENTER)
    add_rect(slide, (SLIDE_W - 2.2) / 2, 3.36, 2.2, 0.025, ACCENT)
    add_text(slide, 1.0, 3.55, 11.33, 0.34, "Un système souverain, transparent et vérifiable.",
             size=16, color=MUTED, align=PP_ALIGN.CENTER)

    chips = ("100 % local", "4 espaces", "112 tests OK", "Validation humaine")
    chip_w, chip_gap, chip_y, chip_h = 2.5, 0.2, 4.24, 0.72
    total_w = len(chips) * chip_w + (len(chips) - 1) * chip_gap
    start_x = (SLIDE_W - total_w) / 2
    for index, chip in enumerate(chips):
        chip_x = start_x + index * (chip_w + chip_gap)
        add_card(slide, chip_x, chip_y, chip_w, chip_h, fill=PANEL, line=BORDER, radius=0.2)
        add_rect(slide, chip_x + chip_w / 2 - 0.22, chip_y + 0.11, 0.44, 0.035, ACCENT)
        add_text(slide, chip_x, chip_y + 0.30, chip_w, 0.3, chip, size=12.5, color=FG, bold=True,
                 align=PP_ALIGN.CENTER)

    add_text(slide, 1.0, 5.48, 11.33, 0.3,
             "BOUJRADA Younes  •  EL AZIRHI Oussama  •  MALDANI Moustafa",
             size=14, color=FG, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, 1.0, 5.88, 11.33, 0.28,
             "EMSI Casablanca — 5e année, Filière Data Science & IA",
             size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, 1.0, 6.16, 11.33, 0.26,
             "Année universitaire 2026–2027  •  Décembre 2026  •  version 3.0.0",
             size=11, color=MUTED, align=PP_ALIGN.CENTER)

    add_text(slide, X0, 7.08, 8.0, 0.24, "Reconnaissance faciale locale — v3.0.0",
             size=9.5, color=MUTED)
    add_text(slide, SLIDE_W - X0 - 1.0, 7.08, 1.0, 0.24, "10 / 10", size=9.5, color=MUTED,
             font=MONO_FONT, align=PP_ALIGN.RIGHT)
    set_notes(slide, """
Merci de votre attention. En résumé, le système est entièrement local, organisé en
quatre espaces, validé par 112 tests automatisés et garde une validation humaine
pour chaque identité. Nous sommes prêts à répondre à vos questions et à faire une
démonstration en direct.
""")


def build_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    props = prs.core_properties
    props.title = "Reconnaissance faciale locale et suivi de visages — v3.0.0"
    props.subject = "Système local de reconnaissance faciale et suivi de visages"
    props.author = "BOUJRADA Younes ; EL AZIRHI Oussama ; MALDANI Moustafa"
    props.last_modified_by = "EMSI Casablanca — Data Science & IA"
    props.keywords = "reconnaissance faciale; OpenCV; SFace; YuNet; Tkinter; SQLite; local"
    props.comments = "EMSI Casablanca — 5e année, Filière Data Science & IA — 2026-2027"
    props.category = "Projet académique"
    props.language = "fr-FR"
    slide_title(prs)
    slide_problem(prs)
    slide_spaces(prs)
    slide_pipeline(prs)
    slide_quality(prs)
    slide_architecture(prs)
    slide_tests(prs)
    slide_demo(prs)
    slide_limits(prs)
    slide_thanks(prs)
    return prs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère la présentation PowerPoint du projet de reconnaissance faciale."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Chemin du fichier .pptx (défaut : {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    output = args.output if args.output.is_absolute() else (ROOT / args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs = build_presentation()
    prs.save(str(output))
    print(f"Présentation générée : {output} ({output.stat().st_size / 1024:.0f} Ko, {len(prs.slides)} diapositives)")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())
