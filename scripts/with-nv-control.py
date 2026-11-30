"""Run a command with clocks available from a temporary, local NVIDIA X display."""
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time

from bench_telemetry import NvControl


def main(command):
    if not command:
        raise SystemExit("provide a command and its arguments")
    if os.environ.get("OLDCARD_BENCH_MODE", "diagnostic") != "diagnostic":
        raise SystemExit("the temporary telemetry display is for diagnostic runs only")
    config = Path("/usr/local/share/oldcard/telemetry-xorg.conf")
    if not config.is_file():
        raise SystemExit(f"administrator X configuration missing: {config}")
    if any(Path(p).exists() for p in ("/tmp/.X11-unix/X88", "/tmp/.X88-lock")):
        raise SystemExit("display :88 in use")
    unit = f"oldcard-nvcontrol-{os.getpid()}"
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory(prefix="oldcard-display-") as private:
        auth = Path(private) / "authority"
        auth.touch(mode=0o600)
        os.environ.update(DISPLAY=":88", XAUTHORITY=str(auth), OLDCARD_BENCH_MODE="diagnostic",
                          OLDCARD_TELEMETRY_DISPLAY="1")
        subprocess.run(["xauth", "-q", "-f", str(auth)], text=True, check=True,
                       input=f"add :88 . {secrets.token_hex(16)}\n")
        subprocess.run(["sudo", "-n", "systemd-run", "--quiet", "--unit=" + unit, "--property=RuntimeMaxSec=3h",
                        "/usr/lib/xorg/Xorg", ":88", "-noreset", "-nolisten", "tcp", "-novtswitch", "-sharevts",
                        "-auth", str(auth), "-config", str(config)], check=True)
        result = 1
        try:
            for _ in range(40):
                if Path("/tmp/.X11-unix/X88").exists():
                    try:
                        query = NvControl()
                    except ValueError:
                        pass
                    else:
                        try:
                            if query.sample()["graphics_mhz"] is not None:
                                break
                        finally:
                            query.close()
                time.sleep(0.25)
            else:
                raise RuntimeError("NVIDIA X server did not report a graphics clock")
            result = subprocess.run(command).returncode
        finally:
            try:
                stopped = subprocess.run(["sudo", "-n", "systemctl", "stop", unit + ".service"], timeout=20)
                clean = stopped.returncode == 0 and not Path("/tmp/.X11-unix/X88").exists()
            except (OSError, subprocess.TimeoutExpired):
                clean = False
            if not clean:
                print(f"Check the temporary display with systemctl status {unit}.service", file=sys.stderr)
                result = result or 1
        return result


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
