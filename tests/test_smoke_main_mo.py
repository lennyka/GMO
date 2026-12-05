"""Headless 2-generation smoke run of main_mo.py (from-scratch NSGA-II)."""
import os
import pickle
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_main_mo_two_generations_headless(tmp_path):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main_mo.py"),
         "--pop", "6", "--gen", "2", "--tracks", "oval"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "EVOLUTION COMPLETE" in proc.stdout

    run_dirs = list((tmp_path / "results").glob("nsga2_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    history = (run_dir / "nsga2_history.csv").read_text().strip().splitlines()
    assert len(history) == 1 + 3  # header + generations 0, 1, 2

    with open(run_dir / "pareto_front.pkl", "rb") as f:
        front = pickle.load(f)
    assert front
    for a in front:
        assert len(a.objectives) == 3
        assert not any(b.dominates(a) for b in front)
