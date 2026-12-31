"""Every test file that names the engine package, in parallel, then the serial ones."""
import subprocess
import sys
from pathlib import Path

files = sorted(str(p) for p in Path("tests").glob("test_*.py")
               if "chess_anti_engine.uci" in p.read_text() or "test_uci" in p.name)
print(len(files), "files", flush=True)
code = 0
for mark, extra in (("not serial", ["-n", "4"]), ("serial", [])):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", mark, "--durations=8", *extra, *files], check=False)
    code = code or (0 if r.returncode == 5 else r.returncode)
sys.exit(code)
