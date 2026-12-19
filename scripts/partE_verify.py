import subprocess,sys,time,urllib.request
from pathlib import Path
commands=["tests/api_checks.py","mlops/pipeline_gates.py","mlops/pipeline_gates.py --fail","scripts/partE_load.py"]
lines=[]
for cmd in commands:
    run=subprocess.run([sys.executable,*cmd.split()],capture_output=True,text=True)
    print(cmd,run.returncode,run.stdout[:180],run.stderr[-300:],flush=True)
    assert run.returncode==int("--fail" in cmd)
    lines.extend(["python "+cmd,run.stdout.strip(),f"exit {run.returncode}"])
cmd="-m uvicorn app.main:app --host 127.0.0.1 --port 8000"
server=subprocess.Popen([sys.executable,*cmd.split()])
try:
    for _ in range(40):
        time.sleep(.5)
        assert server.poll() is None
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=2) as r:
                lines.extend(["python "+cmd,"GET /health",str(r.status)+" "+r.read().decode()])
                break
        except OSError:
            continue
    else:
        raise RuntimeError("startup timeout")
finally:
    server.terminate()
    server.wait()
Path("logs/verification.txt").write_text("\n".join(lines))
print(lines[-1])
