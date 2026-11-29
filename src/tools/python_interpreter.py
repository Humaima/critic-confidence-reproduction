"""Python execution tool for CRITIC (Phase 3, Member 1).

The original repo runs model code with exec() inside the main process
(src/tools/interpreter_api.py). We run it in a separate, isolated Python
subprocess with a timeout instead, so a bad program cannot crash or hang
the notebook. The return format is the same as the original:
    (answer, report)  where report is "Done" or repr(exception).
"""
import json
import os
import subprocess
import sys
import tempfile

TIMEOUT_SECONDS = 3  # same as the original func_timeout(3, ...)
MARKER = "<<<CRITIC_RESULT>>>"

# Runs inside the child process: exec the program, then print `answer` as JSON.
_RUNNER = r'''
import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))  # 1 GB RAM cap
except Exception:
    pass

def _to_jsonable(o):
    if hasattr(o, "item"):          # numpy scalars
        try:
            return o.item()
        except Exception:
            pass
    return str(o)                   # sympy, fractions, anything else

code = open(sys.argv[1], encoding="utf-8").read()
scope = {}
try:
    exec(code, scope)
    answer, report = scope.get("answer", None), "Done"
except BaseException as e:
    answer, report = None, repr(e)
try:
    payload = json.dumps({"answer": answer, "report": report}, default=_to_jsonable)
except Exception:
    payload = json.dumps({"answer": str(answer), "report": report})
print("MARKER" + payload)
'''.replace("MARKER", MARKER)


def safe_execute(code: str, timeout: int = TIMEOUT_SECONDS):
    """Execute model-generated code in a subprocess. Returns (answer, report)."""
    with tempfile.TemporaryDirectory() as tmp:
        prog_path = os.path.join(tmp, "program.py")
        runner_path = os.path.join(tmp, "runner.py")
        with open(prog_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_RUNNER)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", runner_path, prog_path],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return None, "TimeoutError: execution timeout"  # same text as the original

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(MARKER):
            result = json.loads(line[len(MARKER):])
            return result["answer"], result["report"]
    # The child died before printing (e.g. memory limit, segfault)
    err = proc.stderr.strip().splitlines()
    return None, err[-1] if err else "RuntimeError: program crashed"


if __name__ == "__main__":
    print(safe_execute("a = 2\nb = 3\nanswer = a * b"))          # (6, 'Done')
    print(safe_execute("answer = x + 1"))                         # NameError
    print(safe_execute("while True:\n    pass"))                  # timeout
    print(safe_execute("import numpy as np\nanswer = np.float64(2.5)"))
