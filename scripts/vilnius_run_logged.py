"""Run a command, show its output in this window as before and keep a copy in a log file (run_vilnius.bat).

    python vilnius_run_logged.py <log folder> <command> [args ...]

The world server writes its log to the console only, so after a drive there was nothing to read back (which tiles were
late, which process was replaced). This copies every line (the server's and its worker processes') to
<log folder>\\server_<date-time>.log, keeps the newest KEEP files, and ends with the command's own exit code (85 = the
bat's "restart"). If the log file cannot be opened the command runs all the same.
"""
import glob
import os
import subprocess
import sys
import time

KEEP = 12


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    folder, cmd = sys.argv[1], sys.argv[2:]
    out = None
    try:
        os.makedirs(folder, exist_ok=True)
        for old in sorted(glob.glob(os.path.join(folder, "server_*.log")))[:-(KEEP - 1)]:
            try:
                os.remove(old)
            except OSError:
                pass
        out = open(os.path.join(folder, time.strftime("server_%Y%m%d-%H%M%S.log")), "ab", buffering=0)
    except OSError as e:
        print(f"(no server log file: {e})", flush=True)
    if out is None:
        return subprocess.call(cmd)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    con = getattr(sys.stdout, "buffer", None)
    try:
        for line in iter(p.stdout.readline, b""):
            try:
                out.write(line)
            except OSError:
                pass
            if con is not None:
                try:
                    con.write(line)
                    con.flush()
                except (OSError, ValueError):
                    con = None
    except KeyboardInterrupt:
        pass
    finally:
        try:
            code = p.wait()
        except KeyboardInterrupt:
            code = p.wait()
        out.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
