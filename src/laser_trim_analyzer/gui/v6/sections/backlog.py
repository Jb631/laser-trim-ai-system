"""Settings — Backlog: one open-order upload sets both the active-models list and
each model's current price (James, 2026-09-20). Replaces the old separate
"Active Models (MPS)" and "Pricing" sections — see core/backlog.py for the parser
and docs/decisions/2026-09-ledger-decisions.md (the E1 brief) for the full design.

`mps_models` stays the ONE list every other screen reads (dashboard cost
priorities, trends, compare, analyze, database cleanup...). This section
only maintains it, as sorted(backlog_models | pinned_models), through
rebuild_active_list() below — called from both the upload path and the pin-save
path so the two can never drift apart.

An upload REPLACES backlog_models/backlog_open_qty (this week's list) but MERGES
model_prices (a model with no open orders this week keeps its last known price —
it's still useful for cost analytics).
"""
import threading
from pathlib import Path

import customtkinter as ctk

from laser_trim_analyzer.core.backlog import (BacklogFormatError, apply_backlog, apply_parsed_backlog,  # noqa: F401
                                              full_summary, migrate_hand_pinned_list, parse_backlog,
                                              rebuild_active_list, source_on_screen, summary_from_config)
from laser_trim_analyzer.gui.v6.theme import ThemeManager
from laser_trim_analyzer.gui.v6.ui_dispatch import post_ui
from laser_trim_analyzer.gui.v6.widgets import blocks


# The upload's logic is core/backlog's (one body with the new screens' Settings, 2026-12-17);
# these names stay so this section and its tests read as they did.
_source_on_screen = source_on_screen
_apply_parsed_backlog = apply_parsed_backlog
_full_summary = full_summary
_summary_from_config = summary_from_config
_migrate_hand_pinned_list = migrate_hand_pinned_list


def build_backlog_section(parent, theme: ThemeManager, app) -> None:
    t = theme
    cfg = app.config.active_models
    _migrate_hand_pinned_list(cfg)
    _unmatched = {"items": []}   # populated after each upload this session; not persisted

    ctk.CTkLabel(parent, justify="left", wraplength=640, anchor="w", font=t.font(t.SIZE_BODY),
                 text_color=t.TEXT_SECONDARY,
                 text=("Upload your current open-order backlog to set the active-models list "
                       "and each model's price in one step. Active = a known model with an open "
                       "balance on this backlog; price = the unit price on its most recent order. "
                       "Each upload REPLACES the backlog-derived part of the active-models list "
                       "(pinned models below are unaffected); prices MERGE, so a model with no "
                       "open orders this week keeps its last known price."))\
        .pack(side="top", fill="x", anchor="w", pady=(0, t.SPACE_MD))

    summary = ctk.CTkLabel(parent, text=_summary_from_config(cfg), font=t.font(t.SIZE_CAPTION),
                           text_color=t.TEXT_SECONDARY, anchor="w", justify="left", wraplength=640)
    summary.pack(side="top", fill="x", pady=(0, t.SPACE_XS))

    status = ctk.CTkLabel(parent, text="", font=t.font(t.SIZE_CAPTION),
                          text_color=t.TEXT_SECONDARY, anchor="w")

    unmatched_box = ctk.CTkTextbox(parent, height=90, font=t.font(t.SIZE_CAPTION))

    def _render_unmatched():
        unmatched_box.configure(state="normal")
        unmatched_box.delete("1.0", "end")
        items = _unmatched["items"]
        unmatched_box.insert(
            "1.0", "\n".join(items) if items
            else "(none yet this session — shown here again after each upload)")
        unmatched_box.configure(state="disabled")

    def _toggle_unmatched():
        if unmatched_box.winfo_ismapped():
            unmatched_box.pack_forget()
            toggle_btn.configure(text="Show unrecognised items")
        else:
            _render_unmatched()
            unmatched_box.pack(side="top", fill="x", pady=(0, t.SPACE_SM))
            toggle_btn.configure(text="Hide unrecognised items")

    def _upload():
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Select current backlog export",
            filetypes=[("Excel/CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        status.configure(text="Reading backlog…")

        def work():
            try:
                import pandas as pd
                p = Path(path)
                df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
                known = app.db.get_known_models()
                backlog = parse_backlog(df, known)
                summary_text = _apply_parsed_backlog(app, backlog, p.name)
                unmatched_items = list(backlog.unmatched)
                msg = "Backlog applied."
                failed = False
            except BacklogFormatError as exc:
                msg, summary_text, unmatched_items, failed = str(exc), None, None, True
            except Exception as exc:
                msg = f"Backlog import failed: {exc}"
                summary_text, unmatched_items, failed = None, None, True

            def apply_ui():
                if status.winfo_exists():
                    status.configure(text=msg)
                if not failed:
                    if summary.winfo_exists():
                        summary.configure(text=summary_text)
                    _unmatched["items"] = unmatched_items or []
                    if unmatched_box.winfo_exists() and unmatched_box.winfo_ismapped():
                        _render_unmatched()
            post_ui(app, apply_ui)
        threading.Thread(target=work, daemon=True).start()

    upload_btn = blocks.secondary_button(parent, t, "Upload current backlog…", _upload, icon="open")
    upload_btn.pack(side="top", anchor="w", pady=(0, t.SPACE_XS))

    toggle_btn = blocks.link_button(parent, t, "Show unrecognised items", _toggle_unmatched)
    toggle_btn.pack(side="top", anchor="w", pady=(0, t.SPACE_SM))

    status.pack(side="top", fill="x", pady=(0, t.SPACE_SM))

    ctk.CTkLabel(parent, text="Pinned models — active even with no open orders, one per line:",
                font=t.font(t.SIZE_BODY), text_color=t.TEXT_PRIMARY, anchor="w")\
        .pack(side="top", fill="x", pady=(t.SPACE_SM, t.SPACE_XS))
    pinned_box = ctk.CTkTextbox(parent, height=100, font=t.font(t.SIZE_BODY))
    pinned_box.pack(side="top", fill="x")
    if cfg.pinned_models:
        pinned_box.insert("1.0", "\n".join(cfg.pinned_models))

    def _entry_row(label, value):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(side="top", fill="x", pady=t.SPACE_XS)
        ctk.CTkLabel(frame, text=label, width=180, anchor="w", font=t.font(t.SIZE_BODY),
                     text_color=t.TEXT_SECONDARY).pack(side="left")
        entry = ctk.CTkEntry(frame, width=120, fg_color=t.SURFACE, border_color=t.BORDER,
                             text_color=t.TEXT_PRIMARY)
        entry.insert(0, str(value))
        entry.pack(side="left")
        return entry

    # No "Recent days" box any more: it set the window of Triage's "Active" scope, and nothing
    # has read it since Triage was retired (2026-10-02). The setting stays in config.yaml.
    cost_ratio_entry = _entry_row("Cost ratio (0.01–1.0)", cfg.cost_ratio)

    save_status = ctk.CTkLabel(parent, text="", font=t.font(t.SIZE_CAPTION),
                               text_color=t.TEXT_SECONDARY, anchor="w")

    def _pinned_from_box():
        seen, out = set(), []
        for line in pinned_box.get("1.0", "end").splitlines():
            m = line.strip()
            if m and m not in seen:
                seen.add(m)
                out.append(m)
        return out

    def _save():
        cfg.pinned_models = _pinned_from_box()
        try:
            cfg.cost_ratio = max(0.01, min(1.0, float(cost_ratio_entry.get())))
        except (ValueError, TypeError):
            pass
        rebuild_active_list(cfg)
        try:
            app.config.save()
            save_status.configure(text="Saved.")
        except Exception as exc:
            save_status.configure(text=f"Save failed: {exc}")
        summary.configure(text=_summary_from_config(cfg))

    blocks.secondary_button(parent, t, "Save", _save)\
        .pack(side="top", anchor="w", pady=(t.SPACE_SM, 0))
    save_status.pack(side="top", fill="x")

    ctk.CTkLabel(parent, justify="left", wraplength=640, anchor="w", font=t.font(t.SIZE_CAPTION),
                 text_color=t.TEXT_DISABLED,
                 text=("Database Cleanup's “non-MPS” option treats every model not on "
                       "this list as removable. With the list now coming from the current "
                       "backlog, that means any model with no open orders this week — do not "
                       "use it to tidy up."))\
        .pack(side="top", fill="x", anchor="w", pady=(t.SPACE_MD, 0))
