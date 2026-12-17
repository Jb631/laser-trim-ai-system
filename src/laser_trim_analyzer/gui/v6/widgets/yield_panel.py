"""Company trends — YieldPanel: headline pass-rate %, Pass/Warn/Fail counts, total, trend."""
from typing import Optional

import customtkinter as ctk

from laser_trim_analyzer.core.yield_stats import left_out_note
from laser_trim_analyzer.gui.v6.theme import ThemeManager
from laser_trim_analyzer.gui.v6.widgets.mini_trend_chart import MiniTrendChart


class YieldPanel(ctk.CTkFrame):
    def __init__(self, master, theme: ThemeManager, title: str, **kwargs):
        super().__init__(master, fg_color=theme.CARD, corner_radius=theme.RADIUS_MD, **kwargs)
        self.theme = theme
        t = theme
        ctk.CTkLabel(self, text=title, font=t.font(t.SIZE_HEADING, "bold"),
                     text_color=t.TEXT_PRIMARY, anchor="w")\
            .pack(side="top", fill="x", padx=t.SPACE_MD, pady=(t.SPACE_MD, 0))
        self._rate = ctk.CTkLabel(self, text="—", font=t.mono(t.SIZE_DISPLAY, "bold"),
                                  text_color=t.TEXT_PRIMARY, anchor="w")
        self._rate.pack(side="top", fill="x", padx=t.SPACE_MD)
        self._counts = ctk.CTkLabel(self, text="", font=t.font(t.SIZE_BODY),
                                    text_color=t.TEXT_SECONDARY, anchor="w")
        self._counts.pack(side="top", fill="x", padx=t.SPACE_MD)
        self._total = ctk.CTkLabel(self, text="", font=t.font(t.SIZE_CAPTION),
                                   text_color=t.TEXT_SECONDARY, anchor="w",
                                   justify="left", wraplength=440)
        self._total.pack(side="top", fill="x", padx=t.SPACE_MD)
        self._unit_line = ctk.CTkLabel(self, text="", font=t.font(t.SIZE_CAPTION),
                                       text_color=t.TEXT_PRIMARY, anchor="w",
                                       justify="left", wraplength=440)
        self._unit_line.pack(side="top", fill="x", padx=t.SPACE_MD)
        self._trend = MiniTrendChart(self, theme=t)
        self._trend.pack(side="top", fill="x", padx=t.SPACE_MD, pady=(t.SPACE_SM, t.SPACE_MD))

    def set_unit_yield(self, u: Optional[dict]) -> None:
        """UNIT-basis line (QA audit 2026-07-13): first-pass vs final yield
        and the rework between them — the numbers attempt-basis hides."""
        if not u or not u.get("gradeable_units"):
            self._unit_line.configure(text="")
            return
        fpy, fin = u.get("first_pass_yield"), u.get("final_yield")
        aps = u.get("attempts_per_section")
        # Files the unit rule leaves out are said, never dropped silently (core/yield_stats).
        left = left_out_note(u)
        self._unit_line.configure(text=(
            f"Units: first-pass {fpy:.0f}% → final {fin:.0f}% · "
            f"{aps:.2f} trims/section · {u.get('rework_units', 0)} reworked "
            f"of {u['gradeable_units']:,}{' · ' + left if left else ''}  (unit = shop # + day; "
            f"sections = 1P/1R, TA/TB…)"))

    def set_yield(self, stats: Optional[dict], total_label: str) -> None:
        if stats is None:
            # The loader itself failed -- the page's banner names it (CLAUDE.md:
            # "a failure must never look like a result"). Stay at the same blank
            # "—" this panel starts at, never a fabricated 0%/0-count that would
            # read as a genuinely empty (but healthy) window.
            self._rate.configure(text="—")
            self._counts.configure(text="")
            self._total.configure(text=total_label)
            self._unit_line.configure(text="")
            self._trend.set_points([])
            return
        # HEADLINE = linearity yield (the CUSTOMER basis). Linearity is the
        # zero-tolerance requirement; WARNING units passed linearity — sigma is
        # an internal drift-watch flag, not a disposition. The old headline
        # counted only clean passes, presenting 59.8% "pass" when customer-
        # acceptable yield was 94% — a process-watch number dressed as yield.
        rate = stats.get("linearity_yield")
        if rate is None:
            rate = stats.get("pass_rate")
        self._rate.configure(text=f"{rate:.1f}% linearity yield" if rate is not None else "—")
        # Breakdown reconciles with the headline: Pass and Watch are both
        # accepted; Watch = sigma flagged (drift signal), Fail = linearity.
        # Basis labeled explicitly (QA audit 2026-07-13): these counts are
        # per TRIM ATTEMPT; the unit-basis line below separates first-pass/
        # final/rework so attempts can't masquerade as units.
        parts = [f"Pass {stats.get('passed', 0)}",
                 f"Watch {stats.get('warnings', 0)}",
                 f"Fail {stats.get('failed', 0)}"]
        if stats.get("untrimmed", 0):
            parts.append(f"Untrimmed {stats['untrimmed']}")
        if stats.get("errors", 0):
            parts.append(f"Err {stats['errors']}")
        self._counts.configure(text=" · ".join(parts) + "   (per trim attempt)")
        if stats.get("future_dated"):
            # A record dated in the FUTURE is a mislabeled file, not production
            # — name it so it gets fixed instead of silently skewing trends.
            total_label += (f"   ⚠ {stats['future_dated']} future-dated record"
                            f"{'s' if stats['future_dated'] != 1 else ''} excluded "
                            f"(check filename dates)")
        self._total.configure(text=total_label)
        # Sparkline follows the headline basis ("rate" = linearity_yield; falls
        # back to pass_rate for callers that predate the field).
        self._trend.set_points([(p["date"], p.get("rate", p.get("pass_rate")))
                                for p in stats.get("trend", [])])
