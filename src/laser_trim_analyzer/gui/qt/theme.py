"""The look every page shares: the dark palette, IBM Plex, and the handful of drawing helpers.

Pages are PAINTED (QPainter) at a fixed logical size and scaled to the window, so a page looks the
same on a 14-inch laptop and a desk monitor; the long lists are real QTableViews laid over the
painting. Colour is never the only carrier of a meaning: a red figure also says "outside", "failed".
"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

FONT_DIR = Path(__file__).resolve().parent / "fonts"      # the app's one set of fonts (IBM Plex, Marcellus)

BG0, BG1, BG2, BG3 = "#0a0d13", "#111722", "#18202d", "#212b3b"
LINE, TEXT, DIM, FAINT = "#222c3b", "#eaf0f7", "#93a0b4", "#5d6a7e"
ACCENT, GOOD, BAD, WARN = "#5b9dff", "#3ddc97", "#ff6b81", "#ffc24b"
INK = "#06101f"                                                          # text on the accent
LOGICAL_W, LOGICAL_H = 1600, 920           # a page is laid out at least this large, then scaled to fit

QSS = f"""
QWidget {{ color: {TEXT}; font-family: "IBM Plex Sans"; font-size: 13px; }}
QMainWindow, QDialog {{ background: {BG0}; }}
QTableView {{ background: {BG1}; alternate-background-color: #141b27; color: {TEXT}; border: none; outline: 0;
              selection-background-color: {BG3}; selection-color: {TEXT}; font-size: 13px; }}
QTableView::item {{ padding: 0 8px; border: none; }}
QHeaderView {{ background: {BG1}; border: none; }}
QHeaderView::section {{ background: {BG1}; color: {DIM}; border: none; border-bottom: 1px solid {LINE};
                        padding: 9px 8px; font-size: 11.5px; }}
QTableCornerButton::section {{ background: {BG1}; border: none; }}
QScrollBar:vertical {{ background: {BG1}; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: {BG1}; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {BG3}; border-radius: 5px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: {BG1}; }}
QLineEdit {{ background: {BG1}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 17px; padding: 7px 14px;
             font-size: 13px; selection-background-color: {ACCENT}; }}
QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
QListWidget {{ background: {BG1}; border: 1px solid {LINE}; border-radius: 12px; outline: 0; padding: 4px; }}
QListWidget::item {{ padding: 7px 10px; border-radius: 7px; }}
QListWidget::item:selected {{ background: {BG3}; color: {TEXT}; }}
QPushButton {{ background: {BG2}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 17px; padding: 8px 18px;
               font-size: 13px; }}
QPushButton:hover {{ background: {BG3}; }}
QPushButton:disabled {{ color: {FAINT}; }}
QPushButton[primary="true"] {{ background: {ACCENT}; color: {INK}; border: 1px solid {ACCENT}; font-weight: 500; }}
QPushButton[primary="true"]:hover {{ background: #7ab0ff; border-color: #7ab0ff; }}
QPushButton[primary="true"]:disabled {{ background: {BG3}; color: {FAINT}; border-color: {BG3}; }}
QProgressBar {{ background: {BG2}; border: none; border-radius: 5px; height: 10px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QLabel[role="title"] {{ font-size: 24px; font-weight: 500; }}
QLabel[role="eyebrow"] {{ color: {FAINT}; font-size: 10.5px; font-weight: 500; }}
QLabel[role="dim"] {{ color: {DIM}; }}
QLabel[role="bad"] {{ color: {BAD}; }}
QLabel[role="heading"] {{ font-size: 18px; font-weight: 500; }}
QLabel[role="strong"] {{ font-weight: 500; }}
QFrame[role="card"] {{ background: {BG1}; border: 1px solid {LINE}; border-radius: 12px; }}
QScrollArea, QScrollArea > QWidget > QWidget, QStackedWidget {{ background: transparent; border: none; }}
QPlainTextEdit {{ background: {BG1}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 10px; padding: 6px 10px;
    selection-background-color: {BG3}; }}
QPlainTextEdit:focus {{ border: 1px solid {ACCENT}; }}
QComboBox {{ background: {BG1}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 17px; padding: 6px 14px; }}
QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox QAbstractItemView {{ background: {BG2}; color: {TEXT}; border: 1px solid {LINE};
    selection-background-color: {BG3}; outline: 0; }}
QCheckBox, QRadioButton {{ spacing: 9px; padding: 3px 0; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid {FAINT};
    background: {BG1}; }}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}
QToolTip {{ background: {BG3}; color: {TEXT}; border: 1px solid {LINE}; padding: 5px 8px; }}
QMessageBox, QInputDialog, QFileDialog {{ background: {BG1}; }}
"""


def load_fonts() -> int:
    """Register the app's IBM Plex files with Qt; how many loaded (0 = Qt falls back to its own)."""
    n = 0
    if FONT_DIR.is_dir():
        for path in sorted(FONT_DIR.iterdir()):
            if path.suffix.lower() in (".ttf", ".otf") and QtGui.QFontDatabase.addApplicationFont(str(path)) >= 0:
                n += 1
    return n


def C(hexa, alpha: int = 255) -> QtGui.QColor:
    c = QtGui.QColor(hexa)
    c.setAlpha(alpha)
    return c


def FL(*flags) -> int:
    return sum(int(f.value) for f in flags)


def font(px, medium=False, mono=False, track=0.0) -> QtGui.QFont:
    f = QtGui.QFont("IBM Plex Mono" if mono else "IBM Plex Sans")
    f.setPixelSize(int(round(px)))
    f.setWeight(QtGui.QFont.Medium if medium else QtGui.QFont.Normal)
    if track:
        f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, track)
    return f


def T(p, rect, s, px, color, *, medium=False, mono=False, track=0.0,
      align=(Qt.AlignLeft, Qt.AlignVCenter), wrap=False, elide=True) -> float:
    """Draw text in a box; the width it took."""
    f = font(px, medium, mono, track)
    p.setFont(f)
    p.setPen(C(color) if isinstance(color, str) else color)
    fm = QtGui.QFontMetricsF(f)
    s = str(s)
    if not wrap and elide:
        s = fm.elidedText(s, Qt.ElideRight, rect.width())
    p.drawText(rect, FL(*align) | (FL(Qt.TextWordWrap) if wrap else 0), s)
    return fm.horizontalAdvance(s)


def width(s, px, medium=False, mono=False, track=0.0) -> float:
    return QtGui.QFontMetricsF(font(px, medium, mono, track)).horizontalAdvance(str(s))


def card(p, r, fill=BG1, radius=16, border=LINE, shadow=True) -> None:
    if shadow:                                                   # a soft drop under the card
        p.setPen(Qt.NoPen)
        for k, a in ((10, 10), (6, 16), (3, 22)):
            p.setBrush(C("#000000", a))
            p.drawRoundedRect(r.adjusted(-k / 2, k / 3, k / 2, k), radius + k / 2, radius + k / 2)
    g = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft())       # lit from above, very slightly
    g.setColorAt(0, C(fill).lighter(108))
    g.setColorAt(1, C(fill))
    p.setBrush(g)
    p.setPen(QtGui.QPen(C(border), 1))
    p.drawRoundedRect(r, radius, radius)


def pill(p, x, y, s, fg, *, px=11, h=20, fill_alpha=34) -> float:
    w = width(s, px, medium=True) + 18
    r = QRectF(x, y, w, h)
    p.setPen(Qt.NoPen)
    p.setBrush(C(fg, fill_alpha))
    p.drawRoundedRect(r, h / 2, h / 2)
    T(p, r, s, px, fg, medium=True, align=(Qt.AlignHCenter, Qt.AlignVCenter), elide=False)
    return w


def segments(p, names, current, hits, kind, *, right=None, left=None, y=0.0, strong=True, h=38) -> QRectF:
    """A segmented control: one of `names` is chosen. Give its `right` edge or its `left` one. Every
    segment is added to `hits` as (rect, kind, index). `strong` fills the chosen one in the accent
    (the page's main switch); otherwise it is the quieter raised grey."""
    seg_w = [width(n, 12.5, medium=True) + 28 for n in names]
    total = sum(seg_w) + 8
    x0 = (right - total) if right is not None else left
    r = QRectF(x0, y, total, h)
    p.setPen(QtGui.QPen(C(LINE), 1))
    p.setBrush(C(BG1))
    p.drawRoundedRect(r, h / 2, h / 2)
    sx = r.left() + 4
    for i, n in enumerate(names):
        sr = QRectF(sx, r.top() + 4, seg_w[i], h - 8)
        on = i == current
        if on:
            p.setPen(Qt.NoPen)
            p.setBrush(C(ACCENT if strong else BG3))
            p.drawRoundedRect(sr, (h - 8) / 2, (h - 8) / 2)
        T(p, sr, n, 12.5, (INK if strong else TEXT) if on else DIM, medium=True,
          align=(Qt.AlignHCenter, Qt.AlignVCenter))
        hits.append((sr, kind, i))
        sx += seg_w[i]
    return r


def button(p, r, text, hits, kind, *, primary=True, arg=0) -> None:
    if primary:
        p.setPen(Qt.NoPen)
        p.setBrush(C(ACCENT))
    else:
        p.setPen(QtGui.QPen(C(LINE), 1))
        p.setBrush(C(BG2))
    p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
    T(p, r, text, 13, INK if primary else TEXT, medium=True, align=(Qt.AlignHCenter, Qt.AlignVCenter))
    hits.append((r, kind, arg))


def chip(p, x, y, text, hits, kind, *, arg=0, h=26) -> float:
    """A small outlined, clickable label in the accent ("See the 412 readings  ›")."""
    w = width(text, 12, medium=True) + 24
    r = QRectF(x, y, w, h)
    p.setPen(QtGui.QPen(C(ACCENT, 150), 1))
    p.setBrush(C(ACCENT, 28))
    p.drawRoundedRect(r, h / 2, h / 2)
    T(p, r, text, 12, ACCENT, medium=True, align=(Qt.AlignHCenter, Qt.AlignVCenter), elide=False)
    hits.append((r, kind, arg))
    return w


def nice_ticks(lo, hi, n=4):
    span = (hi - lo) or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    t, out = math.ceil(lo / step - 1e-9) * step, []
    while t <= hi + step * 1e-6:
        out.append(t)
        t += step
    return out


def tick_texts(ticks, f) -> list:
    """Each tick's label as the chart writes numbers (`f`) -- with the decimals the ticks' spacing
    needs when that format would give two ticks the same label. A scale finer than the
    measurement's rounding read "2,700 / 2,700 / 2,700" on a model's lot chart (2026-12-17)."""
    texts = [f(t) for t in ticks]
    if len(ticks) < 2 or len(set(texts)) == len(texts):
        return texts
    step = abs(ticks[1] - ticks[0])
    mag = math.floor(math.log10(step))
    lead = round(step / 10 ** mag, 6)
    d = max(0, -mag + (0 if lead in (1, 2, 5, 10) else 1))
    return [f"{t:,.{d}f}" for t in ticks]


def backdrop(p, W, H) -> None:
    """The page's ground: near-black, with a little light behind the header."""
    whole = QRectF(0, 0, W, H)
    p.fillRect(whole, C(BG0))
    glow = QtGui.QRadialGradient(QPointF(W * 0.18, -80), W * 0.7)
    glow.setColorAt(0, C(ACCENT, 34))
    glow.setColorAt(1, C(ACCENT, 0))
    p.fillRect(whole, glow)


class Painted(QtWidgets.QWidget):
    """A page drawn at LOGICAL_W x LOGICAL_H (or larger) and scaled down to fit a smaller window.
    A subclass draws in `paint(p, W, H)` and fills `self.hits` with (rect, kind, arg) for whatever
    can be clicked; `clicked(kind, arg)` gets the click."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hits = []
        self.setMouseTracking(True)

    def zoom(self) -> float:
        return min(1.0, self.width() / LOGICAL_W, self.height() / LOGICAL_H) or 1.0

    def logical(self):
        k = self.zoom()
        return self.width() / k, self.height() / k

    def box(self, x, y, w, h):
        """A logical rectangle in window pixels -- where a child widget goes."""
        from PySide6.QtCore import QRect
        k = self.zoom()
        return QRect(int(x * k), int(y * k), int(w * k), int(h * k))

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        k = self.zoom()
        p.scale(k, k)
        W, H = self.logical()
        backdrop(p, W, H)
        self.hits = []
        self.paint(p, W, H)
        p.end()

    def paint(self, p, W, H) -> None:            # pragma: no cover - every page overrides it
        pass

    def clicked(self, kind, arg) -> None:        # pragma: no cover
        pass

    def hit_at(self, pos):
        for rect, kind, arg in reversed(self.hits):
            if rect.contains(pos):
                return kind, arg
        return None

    def mousePressEvent(self, e):
        hit = self.hit_at(e.position() / self.zoom())
        if hit:
            self.clicked(*hit)

    def mouseMoveEvent(self, e):
        self.setCursor(Qt.PointingHandCursor if self.hit_at(e.position() / self.zoom()) else Qt.ArrowCursor)
