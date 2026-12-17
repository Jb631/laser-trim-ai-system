"""scripts/repair_trim_ft_links.py ends by saying how to check its work -- and that advice must be
runnable. It used to print "verify with: python scripts/app_qa_sweep.py data\\analysis.db", but the
sweep REFUSES the database itself (scripts/_db_guard: it opens its target read-write), so the line
James was told to run at work (2026-12-17) could only ever print a refusal. It now names a COPY,
made with scripts/snapshot_db.py, and the sweep on that copy.

A scratch database only: the repair runs on an empty one in a temporary folder.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


def _run_repair(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    db_path = tmp_path / "analysis.db"            # named as at work: the name the sweep refuses
    DatabaseManager(db_path).close()
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "repair_trim_ft_links.py"),
                        str(db_path), "--yes"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return db_path, r.stdout


def test_the_check_it_suggests_runs_on_a_copy_the_sweep_accepts(tmp_path):
    from _db_guard import is_production_db
    db_path, out = _run_repair(tmp_path)
    tail = out[out.index("done in"):]
    sweep = [ln.split("app_qa_sweep.py", 1)[1].strip() for ln in tail.splitlines() if "app_qa_sweep.py" in ln]
    snap = [ln.split("snapshot_db.py", 1)[1].split() for ln in tail.splitlines() if "snapshot_db.py" in ln]
    assert len(sweep) == 1 and len(snap) == 1, tail
    source, copy = snap[0]
    assert Path(source) == db_path                                   # the copy is made of the database repaired
    assert Path(sweep[0]) == Path(copy) != db_path                   # and the sweep is pointed at the copy
    assert not is_production_db(Path(copy), REPO), copy              # which the sweep's guard lets through
    assert is_production_db(db_path, REPO)                           # (the database itself it refuses)
