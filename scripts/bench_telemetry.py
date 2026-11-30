"""Sample clocks and card health on a single-NVIDIA-GPU benchmark worker."""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes as C
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import tempfile
import time

U = C.c_uint
P = C.c_void_p


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


class NvControl:
    name = "nv_control"

    def __init__(self):
        if not re.fullmatch(r"(?:unix)?:\d+(?:\.\d+)?", os.environ.get("DISPLAY", "")):
            raise ValueError("local X display unavailable")
        self.x = C.CDLL("libX11.so.6")
        self.api = C.CDLL("libXNVCtrl.so.0")
        self.x.XInitThreads()
        self.x.XOpenDisplay.restype = P
        self.display = P(self.x.XOpenDisplay(None))
        if not self.display:
            raise ValueError("display unavailable")
        try:
            n = C.c_int()
            if not self.api.XNVCTRLQueryTargetCount(self.display, 1, C.byref(n)) or n.value != 1:
                raise ValueError("requires one NV-CONTROL GPU")
            pci = [self.integer(a) for a in (306, 239, 240, 241)]
            if None in pci:
                raise ValueError("X GPU PCI identity unavailable")
            domain, bus, device, function = pci
            address = f"{domain:04x}:{bus:02x}:{device:02x}.{function}"
            if list(linux_gpus()) != [address]:
                raise ValueError("display must refer to the single local NVIDIA GPU")
        except Exception:
            self.close()
            raise

    def close(self):
        if self.display:
            self.x.XCloseDisplay(self.display)
            self.display = None

    def integer(self, attr):
        value = C.c_int()
        ok = self.api.XNVCTRLQueryTargetAttribute(self.display, 1, 0, 0, attr, C.byref(value))
        return value.value if ok else None

    def sample(self):
        clocks = self.integer(93)
        data = P()
        utilization = {}
        if self.api.XNVCTRLQueryTargetStringAttribute(self.display, 1, 0, 0, 53, C.byref(data)) and data:
            try:
                utilization = {k: int(v) for k, v in re.findall(r"(graphics|memory|video|PCIe)=(\d+)",
                                                                C.string_at(data).decode("ascii"))}
            finally:
                self.x.XFree(data)
        return {"graphics_mhz": (clocks >> 16) & 65535 if clocks is not None else None,
                "memory_mhz": clocks & 65535 if clocks is not None else None,
                "utilization_percent": utilization or None}


class NvApi:
    name = "nvapi"

    def function(self, ident, *args):
        address = self.lib.nvapi_QueryInterface(ident)
        if not address:
            raise ValueError("NVAPI function unavailable")
        return C.CFUNCTYPE(C.c_int, *args)(address)

    def __init__(self):
        self.lib = C.CDLL("nvapi64.dll" if C.sizeof(P) == 8 else "nvapi.dll", winmode=0x800)
        self.lib.nvapi_QueryInterface.restype = P
        self.lib.nvapi_QueryInterface.argtypes = [U]
        self.close = self.function(0xd22bdd7e)
        if self.function(0x0150e828)():
            raise ValueError("NVAPI initialization failed")
        try:
            handles = (P * 64)()
            count = U()
            if self.function(0xe5ac921f, P, P)(handles, C.byref(count)) or count.value != 1:
                raise ValueError("requires one NVAPI GPU")
            self.dev = handles[0]
            self.clocks = self.function(0xdcb616c3, P, P)
            self.util = self.function(0x60ded2ed, P, P)
            self.memory = self.function(0x07f9b368, P, P)
            self.thermal = self.function(0xe3640a56, P, U, P)
            self.pstate = self.function(0x927da4f6, P, P)
        except Exception:
            self.close()
            raise

    def sample(self):
        # NV_GPU_CLOCK_FREQUENCIES_V2 has 32 (present, frequency_kHz) pairs.
        clocks = (U * 66)()
        clocks[0] = C.sizeof(clocks) | (2 << 16)
        rc = self.clocks(self.dev, clocks)
        def mhz(domain):
            i = 2 + domain * 2
            return clocks[i + 1] / 1000 if rc == 0 and clocks[i] & 1 else None
        util = (U * 18)()  # NV_GPU_DYNAMIC_PSTATES_INFO_EX
        util[0] = C.sizeof(util) | (1 << 16)
        busy = self.util(self.dev, util) == 0 and util[2] & 1
        mem = (U * 6)()  # NV_DISPLAY_DRIVER_MEMORY_INFO_V2, KiB
        mem[0] = C.sizeof(mem) | (2 << 16)
        free = mem[5] * 1024 if self.memory(self.dev, mem) == 0 else None
        thermal = (U * 17)()  # NV_GPU_THERMAL_SETTINGS_V2, first sensor
        thermal[0] = C.sizeof(thermal) | (2 << 16)
        temp = thermal[5] if self.thermal(self.dev, 0, thermal) == 0 and thermal[1] and thermal[6] == 1 else None
        state = U()
        pstate = state.value if self.pstate(self.dev, C.byref(state)) == 0 else None
        return {"temperature_c": temp, "pstate": pstate, "graphics_mhz": mhz(0), "memory_mhz": mhz(4),
                "gpu_busy_percent": util[3] if busy else None, "available_dedicated_bytes": free}


class Nvml:
    name = "nvml"

    def __init__(self):
        self.lib = (C.CDLL("nvml.dll", winmode=0x800) if os.name == "nt" else C.CDLL("libnvidia-ml.so.1"))
        if self.lib.nvmlInit_v2():
            raise ValueError("initialization failed")
        count = U()
        self.dev = P()
        try:
            if self.lib.nvmlDeviceGetCount_v2(C.byref(count)) or count.value != 1:
                raise ValueError("requires one visible NVIDIA GPU")
            if self.lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.dev)):
                raise ValueError("GPU handle unavailable")
        except Exception:
            self.close()
            raise

    def close(self):
        self.lib.nvmlShutdown()

    def sample(self):
        result = {}
        for field, fn, args in [
            ("temperature_c", "nvmlDeviceGetTemperature", [0]),
            ("fan_percent", "nvmlDeviceGetFanSpeed", []),
            ("pstate", "nvmlDeviceGetPerformanceState", []),
            ("graphics_mhz", "nvmlDeviceGetClockInfo", [0]),
            ("memory_mhz", "nvmlDeviceGetClockInfo", [2]),
            ("power_mw", "nvmlDeviceGetPowerUsage", []),
            ("power_limit_mw", "nvmlDeviceGetPowerManagementLimit", []),
            ("pcie_gen", "nvmlDeviceGetCurrPcieLinkGeneration", []),
            ("pcie_width", "nvmlDeviceGetCurrPcieLinkWidth", []),
        ]:
            value = U()
            rc = getattr(self.lib, fn)(self.dev, *args, C.byref(value))
            result[field] = value.value if rc == 0 else None
        mem = (C.c_ulonglong * 3)()  # total, free, used bytes
        rc = self.lib.nvmlDeviceGetMemoryInfo(self.dev, C.byref(mem))
        result["free_bytes"] = mem[1] if rc == 0 else None
        util = (U * 2)()
        rc = self.lib.nvmlDeviceGetUtilizationRates(self.dev, C.byref(util))
        result["gpu_busy_percent"] = util[0] if rc == 0 else None
        reasons = C.c_ulonglong()
        rc = self.lib.nvmlDeviceGetCurrentClocksThrottleReasons(self.dev, C.byref(reasons))
        result["throttle_reason_mask"] = reasons.value if rc == 0 else None
        return result


def linux_gpus():
    return {p.name: p for p in Path("/sys/bus/pci/devices").glob("*")
            if read(p/"vendor") == "0x10de" and (read(p/"class") or "").startswith("0x03")}


def link_state(device):
    state = {name: read(device / name) for name in ("current_link_speed", "current_link_width")}
    state["pci_address"] = device.name
    state["link_control"] = None
    try:
        value = subprocess.check_output(["setpci", "-s", device.name, "CAP_EXP+10.w"],
                                        text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        if re.fullmatch("[0-9a-fA-F]{4}", value) and value.lower() != "ffff":
            state["link_control"] = value
            bits = int(value, 16)
            state.update(l0s_enabled=bool(bits & 1), l1_enabled=bool(bits & 2))
    except (OSError, subprocess.SubprocessError):
        pass
    return state


def hardware():
    info = {"os": platform.system(), "kernel": platform.release(), "os_version": platform.version()}
    if os.name == "nt":
        command = ("$ErrorActionPreference='Stop';$b=Get-CimInstance Win32_BIOS;$m=Get-CimInstance Win32_BaseBoard;"
                   "[pscustomobject]@{bios=$b.SMBIOSBIOSVersion;board=$m.Product;"
                   "vendor=$m.Manufacturer;cpu=(Get-CimInstance Win32_Processor).Name;"
                   "pcie_plan=(powercfg /q SCHEME_CURRENT SUB_PCIEXPRESS ASPM | Out-String).Trim()}"
                   "|ConvertTo-Json -Compress")
        try:
            raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command],
                                          text=True, errors="replace", timeout=15, stderr=subprocess.DEVNULL)
            board = json.loads(raw)
            plan = re.findall(r"(?i)0x[0-9a-f]{8}", board.pop("pcie_plan", ""))
            info.update(board, pcie_plan_ac_dc=[int(v, 16) for v in plan[-2:]] if len(plan) >= 2 else None)
        except (OSError, ValueError, subprocess.SubprocessError):
            info["firmware_query"] = "unavailable"
    else:
        for name in ("board_name", "board_vendor", "bios_version", "bios_date"):
            info[name] = read(Path("/sys/class/dmi/id") / name)
        info["intel_no_turbo"] = read("/sys/devices/system/cpu/intel_pstate/no_turbo")
        info["idle_driver"] = read("/sys/devices/system/cpu/cpuidle/current_driver")
        info["cpu_governor"] = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        for addr, dev in linux_gpus().items():
            info[addr] = {k: read(dev/k) for k in ("device", "max_link_speed", "max_link_width",
                                                   "link/l0s_aspm", "link/l1_aspm")}
            endpoint = dev.resolve()
            info[addr]["endpoint"] = link_state(endpoint)
            if re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", endpoint.parent.name):
                info[addr]["upstream_port"] = link_state(endpoint.parent)
    try:
        info["gpu_driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,pci.bus_id,driver_version",
                                                      "--format=csv,noheader"], text=True, timeout=6).strip()
    except (OSError, subprocess.SubprocessError):
        info["gpu_driver"] = None
    return info


def benchmark_meta():
    mode = os.environ.get("OLDCARD_BENCH_MODE", "benchmark")
    if mode not in ("benchmark", "diagnostic"):
        raise ValueError("OLDCARD_BENCH_MODE must be benchmark or diagnostic")
    managed = os.environ.get("OLDCARD_TELEMETRY_DISPLAY") == "1"
    if os.name != "nt":
        # The helper can be running under another shell, or its caller may have died.
        pid = read("/tmp/.X88-lock")
        if pid and pid.isdecimal():
            args = read(Path("/proc") / pid / "cmdline") or ""
            managed |= "/usr/local/share/oldcard/telemetry-xorg.conf" in args.split("\x00")
    if mode == "benchmark" and managed:
        raise ValueError("end the temporary telemetry display session before benchmarking")
    return dict(schema=2, run_mode=mode, sampling_enabled=mode == "diagnostic",
                managed_telemetry_display=managed)


def emit(stream, kind, **fields):
    row = dict(event=kind, utc=datetime.now(timezone.utc).isoformat(), **fields)
    print(json.dumps(row), file=stream, flush=True)


def collect(ready, interval):
    # All driver handles belong to this process, which can be stopped independently.
    with ExitStack() as cleanup:
        sensors, unavailable = [], {}
        for cls in (Nvml, NvApi if os.name == "nt" else NvControl):
            try:
                sensor = cls()
            except (OSError, ValueError, AttributeError) as exc:
                unavailable[cls.name] = str(exc)
            else:
                sensors.append(sensor)
                cleanup.callback(sensor.close)
        emit(sys.stdout, "start", **benchmark_meta(), hardware=hardware(), interval_s=interval,
             sources=[s.name for s in sensors], unavailable=unavailable)
        link = linux_gpus() if os.name != "nt" else {}
        def sample(phase):
            row = {}
            if link:
                row["pcie"] = {addr: {key: read(dev/key) for key in ("current_link_speed", "current_link_width",
                                                                      "link/l0s_aspm", "link/l1_aspm")}
                               for addr, dev in link.items()}
            for sensor in sensors:
                try:
                    row[sensor.name] = sensor.sample()
                except (OSError, ValueError, AttributeError) as exc:
                    row[sensor.name] = {"error": str(exc)}
            emit(sys.stdout, "sample", phase=phase, **row)
        stop = threading.Event()
        def wait_for_parent():
            sys.stdin.buffer.read(1)
            stop.set()
        threading.Thread(target=wait_for_parent, daemon=True).start()
        sample("before")
        ready.touch()
        while not stop.wait(interval):
            sample("during")
        sample("after")


@contextmanager
def record(path, interval=1.0):
    meta = benchmark_meta()
    with Path(path).open("x", encoding="utf-8") as out:
        if not meta["sampling_enabled"]:
            emit(out, "start", **meta, hardware=hardware(),
                 sampling_note="GPU sampling disabled to preserve benchmark VRAM and timing.")
            yield
            return
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            proc = subprocess.Popen([sys.executable, __file__, "--collect", str(ready), str(interval)],
                                    stdin=subprocess.PIPE, stdout=out)
            try:
                deadline = time.monotonic() + 30
                while not ready.exists():
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("diagnostic sampler did not become ready")
                    time.sleep(0.05)
                yield
            finally:
                proc.stdin.close()
                try:
                    status = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        status = proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        status = "driver wait"
                if status != 0:
                    emit(out, "telemetry_error", status=status)
                    print("Diagnostic telemetry incomplete", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a benchmark command after --")
    with record(args.out):
        return subprocess.run(command).returncode


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]), float(sys.argv[3]))
    else:
        sys.exit(main())
