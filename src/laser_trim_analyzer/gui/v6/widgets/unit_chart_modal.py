"""Spec 3c — UnitChartModal: per-unit pre/post-trim chart (kept V5 drill-down). Q1: show every point."""
from typing import List, Optional

import customtkinter as ctk

from laser_trim_analyzer.gui.v6.theme import ThemeManager
from laser_trim_analyzer.gui.v6.widgets import blocks


from laser_trim_analyzer.core.unit_track import (  # noqa: F401  (moved 2026-12-17)
    compute_offset_feasibility,
    _FEAS_EPS,
    _offset_verdict_note,
    ft_reconciled_verdict,
    compute_fail_points,
    document_fail_points,
    unmeasured_points,
    ft_best_fit_offset,
    load_unit_track,
    _day_or_none,
    _window_title,
    unit_document_meta,
    ft_document_meta,
    unit_chart_file_name,
    load_ft_track)


class UnitChartModal(ctk.CTkToplevel):
    def __init__(self, master, theme: ThemeManager, db, unit: dict):
        super().__init__(master)
        self.theme = theme
        self._unit = unit
        status = str(unit.get("overall_status", "") or "").strip()
        # Day-granularity data: '2026-05-27 00:00:00' is noise -- the day, in the app's words
        # ("27 May 2026"); status in the title answers 'is this unit good?' without reading the
        # chart.
        self.title(_window_title(f"Unit {unit.get('serial', '')}", unit.get("file_date"), status))
        self.geometry("900x600")
        self.configure(fg_color=theme.SURFACE)
        self.transient(master)
        from laser_trim_analyzer.gui.widgets.chart import ChartWidget, ChartStyle
        self._chart = chart = ChartWidget(self, style=ChartStyle(figure_size=(9, 5)))
        chart.pack(side="top", fill="both", expand=True, padx=theme.SPACE_MD, pady=theme.SPACE_MD)
        # Action bar: restore the single-unit chart export that V5 had (ChartWidget
        # still exposes save_figure; the V6 modal just never surfaced a button for it).
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="bottom", fill="x", padx=theme.SPACE_MD, pady=(0, theme.SPACE_MD))
        # A secondary button: the one blue button is the top bar's (finish pass, 2026-10-04).
        self._save_btn = blocks.secondary_button(bar, theme, "Save chart…", self._save_chart,
                                                 icon="export")
        self._save_btn.pack(side="right")
        # Track selector (packed only when the unit has multiple tracks).
        self._track_menu = blocks.dropdown(bar, theme, ["Track"], command=self._on_track_change,
                                           width=140)
        # Trim / Trim + FT. The overlay was V5 Compare's alone until now; it is
        # OFF by default so the unit chart still opens as the trim chart it is.
        self._show_ft = False
        self._ft_overlay = None
        # progress_color (the ON track) is SEGMENT_SELECTED, not ACCENT: the knob has to clear
        # 3:1 against BOTH the on and off track, and a light knob against ACCENT measured 1.27:1
        # -- ACCENT and the un-themed OFF track are only 4.7:1 apart, too close for anything to
        # sit 3:1 from both (review finding, final review 2026-09-24). button_color/
        # button_hover_color give the knob itself TEXT_PRIMARY, the same light colour every other
        # knob-shaped control in the app uses.
        self._ft_toggle = ctk.CTkSwitch(
            bar, text="Final test overlay", command=self._on_ft_toggle,
            progress_color=theme.SEGMENT_SELECTED, button_color=theme.TEXT_PRIMARY,
            button_hover_color=theme.TEXT_PRIMARY, text_color=theme.TEXT_PRIMARY,
            font=theme.font(theme.SIZE_CAPTION))
        self._ft_toggle.deselect()
        self._ft_toggle.configure(state="disabled")   # until a link is found
        self._ft_toggle.pack(side="left", padx=(0, theme.SPACE_SM))
        # Why the overlay is unavailable, or what it is showing — a plain
        # sentence beats a toggle that does nothing for no stated reason.
        self._note_lbl = ctk.CTkLabel(self, text="", font=theme.font(theme.SIZE_CAPTION),
                                      text_color=theme.TEXT_SECONDARY, anchor="w",
                                      justify="left", wraplength=840)
        self._note_lbl.pack(side="bottom", fill="x",
                            padx=theme.SPACE_MD, pady=(0, theme.SPACE_XS))
        self._db = db

        # Resolve the app's UiDispatcher now (main thread); master may be nested.
        from laser_trim_analyzer.gui.v6.ui_dispatch import resolve_dispatcher
        self._ui = resolve_dispatcher(master)

        # Fetch on a worker: this DB read used to run HERE on the main thread,
        # so opening a unit chart during a batch save / training froze the UI
        # until the DB lock was released.
        chart.show_placeholder("Loading unit data…")
        self._save_btn.configure(state="disabled")

        def work():
            data, overlay = self._load()
            self._post(lambda: self._render(data, overlay))

        import threading
        threading.Thread(target=work, daemon=True).start()

    def _load(self, track_id: Optional[str] = None):
        """(track data, FT overlay) — the whole DB read, off the UI thread."""
        try:
            data = load_unit_track(self._db, self._unit.get("analysis_id"),
                                   track_id=track_id)
        except Exception:
            return None, None
        overlay = None
        if data:
            try:
                from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
                overlay = load_ft_overlay(
                    self._db, self._unit.get("analysis_id"),
                    trim_track_id=data.get("track_id"),
                    trim_positions=data.get("position_data"))
            except Exception:
                import logging
                logging.getLogger(__name__).exception("FT overlay lookup failed")
                overlay = {"available": False,
                           "reason": "Could not read the linked final test "
                                     "(see the log)."}
        return data, overlay

    def _render_sync(self, track_id: Optional[str] = None) -> None:
        """Load and render on the CALLING thread. For tests and for callers
        that already run off the UI thread — the worker path above stays the
        one the modal itself uses."""
        data, overlay = self._load(track_id)
        self._render(data, overlay)

    def _on_ft_toggle(self) -> None:
        self._show_ft = bool(self._ft_toggle.get())
        data = getattr(self, "_track_data", None)
        if data:
            self._render(data, self._ft_overlay)

    def _post(self, fn) -> None:
        def guarded():
            try:
                if self.winfo_exists():
                    fn()
            except Exception:
                pass
        if self._ui is not None:
            self._ui.post(guarded)
        else:
            guarded()  # tests: main-thread, no dispatcher

    def _on_track_change(self, choice: str) -> None:
        """Reload the modal for the selected track (worker, like initial load)."""
        data = getattr(self, "_track_data", None)
        if not data or choice == data.get("track_id"):
            return
        self._chart.show_placeholder(f"Loading {choice}…")

        def work():
            # Re-resolved per track: on a multi-track unit the FT sweep must be
            # the one paired to THIS track, not whichever came first.
            data, overlay = self._load(track_id=choice)
            self._post(lambda: self._render(data, overlay))

        import threading
        threading.Thread(target=work, daemon=True).start()

    def _render(self, data: Optional[dict],
                ft_overlay: Optional[dict] = None) -> None:
        self._track_data = data  # kept for the print-ready export
        self._ft_overlay = ft_overlay
        unit = self._unit
        # The toggle only offers what exists; when it doesn't, the reason is
        # stated rather than left as a dead control or an empty chart.
        if ft_overlay and ft_overlay.get("available"):
            self._ft_toggle.configure(state="normal")
            # Both verdicts, in the ONE sentence core.ft_overlay writes, so
            # this line and the print export cannot word them differently —
            # and so a station/app disagreement is visible on screen instead
            # of only in the document.
            legend = ft_overlay.get("legend") or ""
            self._note_lbl.configure(
                text=(f"Final test linked: {ft_overlay.get('label', '')} · "
                      f"match {float(ft_overlay.get('confidence') or 0):.2f}"
                      + (f"\n{legend}" if legend else "")
                      if self._show_ft else
                      "A linked final test is available — switch to Trim + FT."))
        else:
            self._show_ft = False
            self._ft_toggle.deselect()
            self._ft_toggle.configure(state="disabled")
            self._note_lbl.configure(
                text=(ft_overlay or {}).get("reason")
                     or "No final test is linked to this unit.")
        # Multi-track: surface the selector with the real track ids.
        if data and data.get("n_tracks", 1) > 1 and data.get("track_ids"):
            self._track_menu.configure(values=data["track_ids"])
            self._track_menu.set(data.get("track_id"))
            self._track_menu.pack(side="left")
        if not data or not data["position_data"]:
            self._chart.show_placeholder(
                "No linearity sweep stored for this unit.\n\n"
                "It has other measurements (e.g. resistance) but no point-by-point error "
                "trace — so it was never fully linearity-evaluated, which is why it reads "
                "as Warning rather than Pass/Fail. Re-process the source file to capture "
                "the sweep.")
            self._save_btn.configure(state="disabled")
            return
        # Grade on the analyzer's full adjustment (offset AND theory rotation).
        _k = data.get("optimal_slope") or 0.0
        _theory = data.get("theory_data")
        fp = compute_fail_points(data["error_data"], data["upper_limits"], data["lower_limits"],
                                 offset=data.get("optimal_offset") or 0.0,
                                 k=_k, theory=_theory)
        unmeasured = unmeasured_points(
            data["error_data"], data["upper_limits"], data["lower_limits"],
            offset=data.get("optimal_offset") or 0.0, k=_k, theory=_theory)
        note, binding = _offset_verdict_note(
            fp, data["error_data"], data["upper_limits"], data["lower_limits"],
            k=_k, theory=_theory)
        title = f"Unit {unit.get('serial', '')}"
        if data["n_tracks"] > 1:
            title += f" — {data['track_id']} of {data['n_tracks']} tracks"
        self._chart.plot_error_vs_position(
            positions=data["position_data"], trimmed_errors=data["error_data"],
            upper_limits=data["upper_limits"] or None, lower_limits=data["lower_limits"] or None,
            untrimmed_positions=data["untrimmed_positions"] or None,
            untrimmed_errors=data["untrimmed_errors"] or None,
            offset=data.get("optimal_offset") or 0.0,
            k=_k, theory_data=_theory,
            trim_improvement_percent=data.get("trim_improvement_percent"),
            trim_date=_day_or_none(unit.get("file_date")),
            fail_points=fp, unmeasured_points=unmeasured,
            ft_overlay=ft_overlay if self._show_ft else None,
            title=title, serial_number=str(unit.get("serial", "")),
            verdict_note=note, binding_points=binding)
        self._save_btn.configure(state="normal")

    def _save_chart(self) -> None:
        """Export the print-ready 4-panel unit document (v5 parity).

        The on-screen dark figure is for working; the SAVED chart is what gets
        handed to the team — light background, unit info, metrics, and status
        panels (export/unit_chart.py), like V5's Export Chart produced.
        """
        from tkinter import filedialog
        # The file's name keeps the ISO day (it sorts); the document inside says the app's.
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".png", initialfile=unit_chart_file_name(self._unit),
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if not path:
            return
        data = getattr(self, "_track_data", None)
        if not data:
            self._chart.save_figure(path)  # nothing loaded — fall back
            return
        try:
            from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
            fp = document_fail_points(data)
            # The saved document shows what the screen shows, overlay included.
            fig = build_unit_export_figure(
                unit_document_meta(self._unit, data), data, fp,
                ft_overlay=self._ft_overlay if self._show_ft else None)
            fig.savefig(path, facecolor="white", bbox_inches="tight")
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Print-ready export failed; "
                                                  "saving on-screen figure instead")
            self._chart.save_figure(path)


class FtUnitChartModal(ctk.CTkToplevel):
    """Final-test sweep viewer — the FT counterpart of UnitChartModal."""

    def __init__(self, master, theme: ThemeManager, db, ft_unit: dict):
        super().__init__(master)
        self.theme = theme
        self._db = db
        self._ft = ft_unit
        result = str(ft_unit.get("result", "") or "").strip()
        self.title(_window_title(f"Final test — {ft_unit.get('serial', '')}",
                                 ft_unit.get("file_date"), result))
        self.geometry("900x600")
        self.configure(fg_color=theme.SURFACE)
        self.transient(master)
        from laser_trim_analyzer.gui.widgets.chart import ChartWidget, ChartStyle
        self._chart = ChartWidget(self, style=ChartStyle(figure_size=(9, 5)))
        self._chart.pack(side="top", fill="both", expand=True,
                         padx=theme.SPACE_MD, pady=theme.SPACE_MD)
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="bottom", fill="x", padx=theme.SPACE_MD, pady=(0, theme.SPACE_MD))
        self._save_btn = blocks.secondary_button(bar, theme, "Save chart…", self._save,
                                                 icon="export")
        self._save_btn.configure(state="disabled")
        self._save_btn.pack(side="right")
        self._track_menu = blocks.dropdown(bar, theme, ["Track"], command=self._on_track_change,
                                           width=140)
        # Reconciliation banner: when the applied offset clears a sweep the FT
        # station recorded as FAIL, the note keeps that stored disposition visible
        # instead of the chart reading as a silent clean PASS (packs above the bar).
        self._note_lbl = ctk.CTkLabel(self, text="", font=theme.font(theme.SIZE_CAPTION),
                                      text_color=theme.TIER_WARNING, anchor="w",
                                      justify="left", wraplength=840)
        self._note_lbl.pack(side="bottom", fill="x",
                            padx=theme.SPACE_MD, pady=(0, theme.SPACE_XS))

        from laser_trim_analyzer.gui.v6.ui_dispatch import resolve_dispatcher
        self._ui = resolve_dispatcher(master)
        self._chart.show_placeholder("Loading final-test data…")

        def work():
            try:
                data = load_ft_track(db, ft_unit.get("id"))
            except Exception:
                data = None
            self._post(lambda: self._render(data))

        import threading
        threading.Thread(target=work, daemon=True).start()

    def _post(self, fn) -> None:
        def guarded():
            try:
                if self.winfo_exists():
                    fn()
            except Exception:
                pass
        if self._ui is not None:
            self._ui.post(guarded)
        else:
            guarded()

    def _on_track_change(self, choice: str) -> None:
        data = getattr(self, "_track_data", None)
        if not data or choice == data.get("track_id"):
            return
        self._chart.show_placeholder(f"Loading {choice}…")

        def work():
            try:
                new = load_ft_track(self._db, self._ft.get("id"), track_id=choice)
            except Exception:
                new = None
            self._post(lambda: self._render(new))

        import threading
        threading.Thread(target=work, daemon=True).start()

    def _render(self, data: Optional[dict]) -> None:
        self._track_data = data
        if data and data.get("n_tracks", 1) > 1 and data.get("track_ids"):
            self._track_menu.configure(values=data["track_ids"])
            self._track_menu.set(data.get("track_id"))
            self._track_menu.pack(side="left")
        if not data or not data["position_data"]:
            self._chart.show_placeholder(
                "No sweep stored for this final-test record.\n\n"
                "The file carried pass/fail results but no point-by-point "
                "error trace.")
            self._save_btn.configure(state="disabled")
            return
        fp, _pass, note, binding = ft_reconciled_verdict(data)
        # Surface the station-disagreement / offset-can't-fix note on screen (the
        # chart itself deliberately doesn't draw verdict_note — it would clip).
        self._note_lbl.configure(text=note or "")
        title = f"Final test — {data.get('serial', '')}"
        if data["n_tracks"] > 1:
            title += f" — {data['track_id']} of {data['n_tracks']} tracks"
        self._chart.plot_error_vs_position(
            positions=data["position_data"], trimmed_errors=data["error_data"],
            upper_limits=data["upper_limits"] or None,
            lower_limits=data["lower_limits"] or None,
            offset=data.get("optimal_offset") or 0.0,
            trim_date=_day_or_none(data.get("date")), date_label="Test Date",
            fail_points=fp, title=title,
            serial_number=str(data.get("serial", "")),
            measured_label="Final test (as measured)",
            verdict_note=note, binding_points=binding)
        self._save_btn.configure(state="normal")

    def _save(self) -> None:
        """Export the print-ready final-test document as a PDF — same 4-panel
        layout as the trim unit export (James 2026-07-14: FT had no print
        export, and exports should be PDF not image)."""
        from tkinter import filedialog
        serial = str(self._ft.get("serial", "ft_unit"))
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".pdf",
            initialfile=f"final_test_{serial}.pdf",
            filetypes=[("PDF", "*.pdf"), ("PNG image", "*.png"), ("SVG", "*.svg")])
        if not path:
            return
        data = getattr(self, "_track_data", None)
        if not data:
            self._chart.save_figure(path)  # nothing loaded — fall back
            return
        try:
            from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
            fp, _pass, _note, _binding = ft_reconciled_verdict(data)
            fig = build_unit_export_figure(ft_document_meta(self._ft, data), data, fp, kind="ft")
            fig.savefig(path, facecolor="white", bbox_inches="tight")
        except Exception:
            import logging
            logging.getLogger(__name__).exception("FT print export failed; "
                                                  "saving on-screen figure instead")
            self._chart.save_figure(path)
