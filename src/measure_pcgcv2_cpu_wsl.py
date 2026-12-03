"""Measure PCGCv2 CPU r1 in WSL using a Windows HWiNFO power log.

Check the Windows log, capture timed CPU windows in WSL, then combine them.
Use HWiNFO CSV logging with RFC 3339 timestamps and a 500 ms poll.
A 100 ms poll can help short, RAM-limited pruning batches; check the actual CSV interval.
Energies are estimates from host CPU package power, in joules per call.
"""
import argparse
from bisect import bisect_left, bisect_right
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime
import gc
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import select
import statistics
import subprocess
import sys
import tempfile
import threading
import time


MIN_COMPLETE_INTERVALS = 4
METHOD = "Windows HWiNFO CPU package power integrated over WSL benchmark windows"
KAGGLE_MISSING_MODULES = (
    "enc.11_sort", "enc.12_entropy_enc", "enc.13_coords_tmc3",
    "dec.01_tmc3_decode+sort", "dec.02_entropy_dec", "dec.03_build_sparse",
    "dec.08_pruning0", "dec.13_pruning1", "dec.18_pruning2",
)


@dataclass(frozen=True)
class SparseInput:
    F: object
    C: object
    tensor_stride: tuple
    device: object

    def __len__(self):
        return len(self.F)


@dataclass(frozen=True)
class CallPlan:
    target_calls: int
    bytes_per_call: int
    shared_input: bool = False


@dataclass(frozen=True)
class PowerSegment:
    times: list
    watts: list
    period: float


@dataclass(frozen=True)
class PowerLog:
    segments: list
    column: str
    duplicate_rows: int
    break_rows: list


def timestamp(value):
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    # Python 3.8 accepts fractional seconds with three or six digits.
    value = re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), value, count=1)
    value = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("missing UTC offset")
    return dt.timestamp()


def read_power_log(path):
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    lines = data.decode(encoding, errors="replace").splitlines()
    line_offset = 0
    if lines and lines[0].casefold().startswith("sep="):
        lines = lines[1:]
        line_offset = 1
    if not lines:
        raise ValueError("The HWiNFO CSV is empty. Start logging and wait a few seconds.")
    delimiter = max((",", ";", "\t"), key=lambda d: len(next(csv.reader([lines[0]], delimiter=d))))
    rows = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    header = [name.strip() for name in next(rows)]
    candidates = [i for i, name in enumerate(header) if re.fullmatch(
        r"cpu package(?: power)?\s*\[w\]", name.split("|")[-1].strip(), re.IGNORECASE
    )]
    if len(candidates) > 1:
        raise ValueError("More than one package power column matched. Log just one package sensor.")
    if len(candidates) != 1:
        raise ValueError(
            "The CSV needs one CPU Package Power [W] column. "
            "Use English sensor names and enable logging for that sensor in HWiNFO."
        )

    power_index = candidates[0]
    split_clock = len(header) > 1 and header[0].casefold() == "date" and header[1].casefold() == "time"
    times, watts = [], []
    segments, break_rows = [], []
    duplicates = 0
    for row in rows:
        # HWiNFO can append sensor descriptions at the end of the log.
        if not row or not re.match(r"^\s*\d", row[0]):
            continue
        if len(row) < len(header):
            continue
        if len(row) > len(header) and any(row[len(header):]):
            raise ValueError("CSV data columns do not match the header. Use the original HWiNFO export.")
        clock = row[0].strip()
        if split_clock and "T" not in clock and " " not in clock:
            clock += "T" + row[1].strip()
        try:
            moment = timestamp(clock)
        except ValueError as error:
            raise ValueError(
                "Use RFC 3339 in HWiNFO's Date/Time Format setting and start a fresh CSV. "
                "Unrecognized timestamp: {!r}".format(clock)
            ) from error
        try:
            power = float(row[power_index].strip().replace(",", "."))
        except ValueError:
            continue
        if not math.isfinite(power) or power < 0:
            continue
        if times and moment <= times[-1]:
            if moment == times[-1] and power == watts[-1]:
                duplicates += 1
                continue
            break_rows.append(rows.line_num + line_offset)
            if moment == times[-1]:
                # The two powers conflict. Exclude the interval ending here.
                times.pop()
                watts.pop()
            if times:
                segments.append((times, watts))
            times, watts = [], []
        times.append(moment)
        watts.append(power)

    if times:
        segments.append((times, watts))
    if not any(any(values) for _, values in segments):
        raise ValueError("Log a few seconds of numeric CPU package power readings and try again.")
    return PowerLog([
        PowerSegment(ts, values, statistics.median(b - a for a, b in zip(ts, ts[1:]))
                     if len(ts) > 1 else 0.0)
        for ts, values in segments
    ], header[power_index], duplicates, break_rows)


def windows_clock_anchor():
    """Match WSL's monotonic clock to Windows UTC using a local pipe."""
    command = (
        "[Console]::WriteLine('ready'); [Console]::Out.Flush(); "
        "while ($null -ne [Console]::ReadLine()) { "
        "[Console]::WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
        "[Console]::Out.Flush() }"
    )
    try:
        process = subprocess.Popen(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
        )
    except OSError as error:
        raise ValueError("Run the benchmark in WSL with Windows powershell.exe available.") from error

    def receive(timeout):
        if not select.select([process.stdout], [], [], timeout)[0]:
            raise ValueError("Windows clock check timed out. Verify WSL Windows interoperability.")
        return process.stdout.readline().strip()

    samples = []
    try:
        if receive(15) != b"ready":
            raise ValueError("The Windows clock check did not start.")
        for _ in range(7):
            before = time.perf_counter()
            process.stdin.write(b"time\n")
            milliseconds = int(receive(3))
            after = time.perf_counter()
            samples.append((after - before, (before + after) / 2, milliseconds / 1000))
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

    round_trip, monotonic, utc = min(samples)
    # Include an allowance for Windows clock timestamp granularity.
    error = round_trip / 2 + 0.02
    if error > 0.12:
        raise ValueError("Clock alignment was too slow. Close background workloads and retry.")
    return {"wsl_perf_s": monotonic, "windows_utc_s": utc, "uncertainty_s": error}


def integrate_window(times, watts, period, start, end, margin):
    """Integrate interval-average power over the overlapping time spans."""
    if start < times[0] or end > times[-1]:
        return None, 0, "log does not cover window"
    first = bisect_right(times, start)
    last = bisect_left(times, end)
    joules = 0.0
    complete = 0
    for i in range(first, last + 1):
        left, right = times[i - 1], times[i]
        if right - left > 1.8 * period:
            return None, complete, "power log gap"
        if left >= start + margin and right <= end - margin:
            complete += 1
        overlap = min(end, right) - max(start, left)
        joules += watts[i] * overlap
    if complete < MIN_COMPLETE_INTERVALS:
        return None, complete, "window too short for the power sampling interval"
    return joules, complete, "estimated from measured package power"


def integrate_logged_window(power_log, start, end, margin):
    overlapping = [segment for segment in power_log.segments
                   if start < segment.times[-1] and end > segment.times[0]]
    if len(overlapping) > 1:
        return None, 0, "window crosses a timestamp break or overlaps two log sections"
    if not overlapping:
        return None, 0, "log does not cover window"
    segment = overlapping[0]
    return integrate_window(segment.times, segment.watts, segment.period, start, end, margin)


def fresh(t):
    """Copie 'neuve' d'un SparseTensor (nouveau cache de cartes de voisinage) : coût 'à froid'."""
    return ME.SparseTensor(features=t.F.clone(), coordinates=t.C.clone(),
                           tensor_stride=t.tensor_stride, device=t.device)


def release_coordinate_maps(state):
    # Only coordinates, features, and stride are needed to prepare cold inputs.
    # Keeping a SparseTensor would also retain its shared CoordinateManager.
    for key, value in state.items():
        if isinstance(value, ME.SparseTensor):
            state[key] = SparseInput(value.F, value.C, tuple(value.tensor_stride), value.device)


def pruning_pair(source, source_scores):
    """Independent maps, sharing immutable CPU features when row order permits."""
    manager = ME.CoordinateManager(D=source.C.shape[1] - 1,
                                  num_threads=torch.get_num_threads(),
                                  coordinate_map_type=ME.CoordinateMapType.CPU)
    key, (indices, _) = manager.insert_and_map(source.C, list(source.tensor_stride))
    if len(indices) != len(source):
        raise ValueError("Pruning input coordinates must be unique.")
    indices = indices.long()
    identity = torch.arange(len(source), dtype=indices.dtype, device=indices.device)
    if torch.equal(indices, identity):
        features, scores = source.F, source_scores
    else:
        # Never assume an engine/version preserves insertion order.
        features, scores = source.F[indices], source_scores[indices]
    data = ME.SparseTensor(features=features, coordinate_map_key=key,
                           coordinate_manager=manager)
    classified = ME.SparseTensor(features=scores, coordinate_map_key=key,
                                 coordinate_manager=manager)
    return data, classified


def retain_module_inputs(state, modules):
    """Release snapshots unused by a targeted run; constant inputs are in closures."""
    required = {key for module in modules for key in module["state_keys"]}
    for key in list(state):
        if key not in required:
            del state[key]


def pairs27(t):
    """Nb de paires (entrée, sortie, offset) actives d'une conv 3x3x3 stride 1 sur les coordonnées de t."""
    C = t.C.long(); s = int(t.tensor_stride[0])
    xyz = C[:, 1:] // s
    xyz = xyz - xyz.min(0).values + 1
    M = int(xyz.max()) + 3
    key = ((C[:, 0] * M + xyz[:, 0]) * M + xyz[:, 1]) * M + xyz[:, 2]
    skey, _ = torch.sort(key)
    total = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k2 = key + (dx * M + dy) * M + dz
                pos = torch.searchsorted(skey, k2).clamp_(max=len(skey) - 1)
                total += int((skey[pos] == k2).sum())
    return total

def conv_macs(mods, t, cache, ckey):
    """MACs = (nb de paires de la carte de voisinage) x Cin x Cout, sommés sur les convolutions éparses de `mods`.
    nan si aucune convolution (entropie, tmc3, tri, pruning, cat/add : pas de MAC de convolution)."""
    seen, total, found = set(), 0.0, False
    n_in = len(t)
    for m in mods:
        for L in m.modules():
            kern = getattr(L, "kernel", None)
            if id(L) in seen or not isinstance(kern, torch.nn.Parameter) or kern.dim() != 3:
                continue
            seen.add(id(L)); found = True
            K, cin, cout = kern.shape
            tr = bool(getattr(L, "is_transpose", False)) or "Transpose" in type(L).__name__
            if K == 1:      pairs = n_in
            elif tr:        pairs = K * n_in           # up (génératif) : chaque entrée produit K sorties
            elif K == 8:    pairs = n_in               # down 2x2x2 stride 2 : 1 sortie par entrée
            elif K == 27:
                if ckey not in cache: cache[ckey] = pairs27(t)
                pairs = cache[ckey]
            else:           pairs = float("nan")
            total += pairs * cin * cout
    return total if found else float("nan")

def dec_coords(coder):                       # = début de Coder.decode (tmc3 + lecture + tri)
    y_C = coder.coordinate_coder.decode()
    y_C = torch.cat((torch.zeros((len(y_C), 1)).int(), torch.tensor(y_C).int()), dim=-1)
    idx = np.argsort(array2vector(y_C, y_C.max() + 1))
    return y_C[idx]

def build_state(model, coder, x):
    E, D = model.encoder, model.decoder
    S = {"x": x}
    cur = x
    for k, (cv, dn, blk) in enumerate([(E.conv0, E.down0, E.block0), (E.conv1, E.down1, E.block1), (E.conv2, E.down2, E.block2)]):
        S[f"h{k}"] = E.relu(cv(cur))
        S[f"a{k}"] = E.relu(dn(S[f"h{k}"]))
        S[f"b{k}"] = blk(S[f"a{k}"])
        cur = S[f"b{k}"]
    S["y"]  = E.conv3(S["b2"])
    S["y_sorted"] = coder.encode(x)               # écrit aussi les .bin nécessaires au décodage
    S["num_points"] = [len(S["b1"]), len(S["b0"]), len(x)]
    S["nums"] = [[n] for n in S["num_points"]]    # rho = 1
    S["yC"] = dec_coords(coder)
    S["yF"] = coder.feature_coder.decode()
    S["y_dec"] = ME.SparseTensor(features=S["yF"].to(device), coordinates=S["yC"] * 8, tensor_stride=8, device=device)
    inp = S["y_dec"]
    for k, (up, cv, blk, cls) in enumerate([(D.up0, D.conv0, D.block0, D.conv0_cls),
                                             (D.up1, D.conv1, D.block1, D.conv1_cls),
                                             (D.up2, D.conv2, D.block2, D.conv2_cls)]):
        S[f"v{k}"] = D.relu(up(inp))
        S[f"u{k}"] = D.relu(cv(S[f"v{k}"]))
        S[f"d{k}"] = blk(S[f"u{k}"])
        S[f"c{k}"] = cls(S[f"d{k}"])
        S[f"p{k}"] = D.prune_voxel(S[f"d{k}"], S[f"c{k}"], S["nums"][k], None, False)
        inp = S[f"p{k}"]
    return S

def make_modules(model, coder, S, selected_modules=None):
    E, D = model.encoder, model.decoder
    rE, rD = E.relu, D.relu
    M, cache = [], {}
    known_names = set()
    def add(name, side, group, kind, setup, run, mods=(), inkey=None, shared_input=False,
            state_keys=(), memory_bytes=None):
        known_names.add(name)
        if selected_modules is not None and name not in selected_modules:
            return
        macs = float("nan")
        if inkey is not None:
            macs = conv_macs(mods, S[inkey], cache, inkey)
        M.append(dict(name=name, side=side, group=group, kind=kind, setup=setup, run=run,
                      macs=macs, shared_input=shared_input,
                      state_keys=tuple(state_keys) + ((inkey,) if inkey is not None else ()),
                      memory_bytes=memory_bytes))
    fr   = lambda key: (lambda n: [fresh(S[key]) for _ in range(n)])
    none = lambda n: [None] * n
    const = lambda obj: (lambda n: [obj] * n)

    # ---------------- ENCODEUR ----------------
    enc = [(E.conv0, E.down0, E.block0, "x"), (E.conv1, E.down1, E.block1, "b0"), (E.conv2, E.down2, E.block2, "b1")]
    DOWNLAT = "Encodeur down + latent (regroupé)"      # regroupement : fenêtres courtes (< 0,5 s) à bas débit
    for k, (cv, dn, blk, src) in enumerate(enc):
        add(f"enc.{3*k+1:02d}_conv{k}",  "enc", "Encodeur conv", "gpu", fr(src), (lambda cv: lambda i: rE(cv(i)))(cv), [cv], inkey=src)
        add(f"enc.{3*k+2:02d}_down{k}",  "enc", DOWNLAT, "gpu", fr(f"h{k}"), (lambda dn: lambda i: rE(dn(i)))(dn), [dn], inkey=f"h{k}")
        add(f"enc.{3*k+3:02d}_block{k}_IRN", "enc", "Encodeur IRN (bloc = 3 unités)", "gpu", fr(f"a{k}"), (lambda blk: lambda i: blk(i))(blk), [blk], inkey=f"a{k}")
    add("enc.10_conv3_latent", "enc", DOWNLAT, "gpu", fr("b2"), lambda i: E.conv3(i), [E.conv3], inkey="b2")
    add("enc.11_sort",         "enc", "Tri des points", "mixed", const(S["y"]), lambda i: sort_spare_tensor(i), shared_input=True)
    add("enc.12_entropy_enc",  "enc", "Codage entropique (torchac, CPU)", "cpu", const(S["y_sorted"]),
        lambda i: coder.feature_coder.encode(i.F), [model.entropy_bottleneck], shared_input=True)
    add("enc.13_coords_tmc3",  "enc", "Coordonnées G-PCC tmc3 (CPU)", "cpu", const(S["y_sorted"]),
        lambda i: coder.coordinate_coder.encode((i.C // i.tensor_stride[0]).detach().cpu()[:, 1:]), shared_input=True)
    # ---------------- DÉCODEUR ----------------
    add("dec.01_tmc3_decode+sort", "dec", "Coordonnées G-PCC tmc3 (CPU)", "cpu", none, lambda _: dec_coords(coder), shared_input=True)
    add("dec.02_entropy_dec",      "dec", "Codage entropique (torchac, CPU)", "cpu", none, lambda _: coder.feature_coder.decode(), [model.entropy_bottleneck], shared_input=True)
    add("dec.03_build_sparse",     "dec", "Construction SparseTensor", "mixed", const((S["yC"], S["yF"])),
        lambda p: ME.SparseTensor(features=p[1].to(device), coordinates=p[0] * 8, tensor_stride=8, device=device), shared_input=True)
    blocks = [(D.up0, D.conv0, D.block0, D.conv0_cls), (D.up1, D.conv1, D.block1, D.conv1_cls), (D.up2, D.conv2, D.block2, D.conv2_cls)]
    for k, (up, cv, blk, cls) in enumerate(blocks):
        src = "y_dec" if k == 0 else f"p{k-1}"
        n0 = 4 + 5 * k
        add(f"dec.{n0:02d}_up{k}",   "dec", "Décodeur up",   "gpu", fr(src), (lambda up: lambda i: rD(up(i)))(up), [up], inkey=src)
        add(f"dec.{n0+1:02d}_conv{k}", "dec", "Décodeur conv", "gpu", fr(f"v{k}"), (lambda cv: lambda i: rD(cv(i)))(cv), [cv], inkey=f"v{k}")
        add(f"dec.{n0+2:02d}_block{k}_IRN", "dec", "Décodeur IRN (bloc = 3 unités)", "gpu", fr(f"u{k}"), (lambda blk: lambda i: blk(i))(blk), [blk], inkey=f"u{k}")
        add(f"dec.{n0+3:02d}_classif{k}", "dec", "Décodeur classification", "gpu", fr(f"d{k}"), (lambda cls: lambda i: cls(i))(cls), [cls], inkey=f"d{k}")
        def setup_prune(n, k=k):
            return [pruning_pair(S[f"d{k}"], S[f"prune_scores{k}"]) for _ in range(n)]
        def pruning_private_bytes(pair, k=k):
            # Features shared with the saved input are already in baseline RSS.
            # Account for coordinate storage, any fallback copies, and use the
            # measured RSS peak for map/workspace memory in calibrate().
            source, scores = S[f"d{k}"], S[f"prune_scores{k}"]
            size = 2 * tensor_bytes(source.C)
            for value, reference in ((pair[0].F, source.F), (pair[1].F, scores)):
                if value.data_ptr() != reference.data_ptr():
                    size += tensor_bytes(value)
            return size
        add(f"dec.{n0+4:02d}_pruning{k}", "dec", "Décodeur pruning (top-k, passe par le CPU)", "mixed", setup_prune,
            (lambda k: lambda p: D.prune_voxel(p[0], p[1], S["nums"][k], None, False))(k),
            state_keys=(f"d{k}", f"prune_scores{k}", "nums"), memory_bytes=pruning_private_bytes)
    # ---------------- TOTAUX ----------------
    add("enc.TOTAL", "enc", "TOTAL", "mixed", fr("x"), lambda i: coder.encode(i), state_keys=("x",))
    add("dec.TOTAL", "dec", "TOTAL", "mixed", none, lambda _: coder.decode(rho=1.0), shared_input=True)
    if selected_modules is not None:
        unknown = selected_modules - known_names
        if unknown:
            raise ValueError("Unknown module name(s): " + ", ".join(sorted(unknown)))
    return M

def rss():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE")


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def batch_count(plan, memory_budget):
    available = available_memory()
    if available < plan.bytes_per_call:
        raise ValueError(
            "WSL has {:.2f} GiB available; one call was estimated to need {:.2f} GiB."
            .format(available / 2 ** 30, plan.bytes_per_call / 2 ** 30)
        )
    if plan.shared_input:
        return plan.target_calls
    budget = min(memory_budget, available // 2)
    return max(1, min(plan.target_calls, budget // plan.bytes_per_call))


try:
    trim_heap = ctypes.CDLL(None).malloc_trim
    trim_heap.argtypes = [ctypes.c_size_t]
    trim_heap.restype = ctypes.c_int
except (AttributeError, OSError):
    trim_heap = None


def release_memory():
    gc.collect()
    if trim_heap is not None:
        trim_heap(0)


def run_calls(module, count):
    if module.get("shared_input", False):
        inputs = itertools.repeat(module["setup"](1)[0], count)
    else:
        inputs = module["setup"](count)
    start = time.perf_counter()
    for value in inputs:
        module["run"](value)
    end = time.perf_counter()
    return start, end


def run_shared_window(module, target_seconds):
    value = module["setup"](1)[0]
    calls = 0
    start = time.perf_counter()
    while True:
        module["run"](value)
        calls += 1
        end = time.perf_counter()
        if end - start >= target_seconds:
            return start, end, calls


def tensor_bytes(value):
    if isinstance(value, ME.SparseTensor):
        return tensor_bytes(value.F) + tensor_bytes(value.C)
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def calibrate(module, target_seconds):
    run_calls(module, 1)
    release_memory()
    baseline = rss()
    stop = threading.Event()
    samples = [baseline]

    def watch_memory():
        while not stop.wait(0.01):
            samples.append(rss())

    watcher = threading.Thread(target=watch_memory, daemon=True)
    watcher.start()
    try:
        inputs = module["setup"](1)
        samples.append(rss())
        memory_size = module.get("memory_bytes") or tensor_bytes
        input_bytes = memory_size(inputs[0])
        start = time.perf_counter()
        module["run"](inputs[0])
        duration = time.perf_counter() - start
    finally:
        stop.set()
        watcher.join()
        samples.append(rss())
    del inputs
    release_memory()
    shared = module.get("shared_input", False)
    maximum_calls = 100000 if shared else 400
    return CallPlan(
        min(maximum_calls, max(1, math.ceil(target_seconds / max(duration, 0.0001)))),
        max(input_bytes, max(samples) - baseline, 1), shared,
    )


def verify_pruning_window(module, plan, target_seconds, memory_budget, period, margin):
    """Check a real bounded batch before collecting unusable pruning repeats."""
    count = batch_count(plan, memory_budget)
    start, end = run_calls(module, count)
    elapsed = end - start
    release_memory()
    if elapsed <= 0:
        raise ValueError("Pruning calibration did not produce a positive duration.")
    requested = min(400, max(plan.target_calls, math.ceil(target_seconds * count / elapsed)))
    candidate = CallPlan(requested, plan.bytes_per_call, False)
    final_count = batch_count(candidate, memory_budget)
    if final_count != count:
        start, end = run_calls(module, final_count)
        elapsed = end - start
        release_memory()
    minimum = (MIN_COMPLETE_INTERVALS + 2) * period + 2 * margin
    print("Pruning preflight: {}: {} calls, {:.3f} s; need about {:.3f} s at {:.3f} s/power sample."
          .format(module["name"], final_count, elapsed, minimum, period), flush=True)
    if elapsed < minimum:
        maximum_period = max(0.0, (elapsed - 2 * margin) / (MIN_COMPLETE_INTERVALS + 2))
        raise ValueError(
            "{} cannot form a usable energy window within the current RAM budget. "
            "Measured {} calls in {:.3f} s. The actual CSV interval would need to be below "
            "about {:.0f} ms, or the batch needs more available RAM. "
            "No measurement repeats were started. Increasing --repeats or --window-seconds "
            "alone does not remove the RAM limit."
            .format(module["name"], final_count, elapsed, 1000 * maximum_period)
        )
    return candidate


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def benchmark(args, power_log, target):
    global torch, np, ME, device, load_sparse_tensor, sort_spare_tensor, array2vector
    repo = Path.cwd()
    ply = args.ply.expanduser().resolve()
    if not re.fullmatch(r"[\w./-]+", str(repo)):
        raise ValueError("Use a simple repository path such as ~/PCGCv2 for tmc3.")
    if not ply.is_file() or ply.suffix.lower() != ".ply":
        raise ValueError("--ply must name an existing .ply point cloud.")
    if not all((repo / name).is_file() for name in ("pcc_model.py", "coder.py", "data_utils.py")):
        raise ValueError("Run the benchmark from the root of your PCGCv2 repository.")
    checkpoints = sorted(path for path in (repo / "ckpts").glob(args.rate + "_*.pth") if path.is_file())
    if len(checkpoints) != 1:
        raise ValueError("Expected one {}_*.pth checkpoint in ckpts.".format(args.rate))
    checkpoint = checkpoints[0]
    if not (repo / "tmc3").is_file() or not os.access(str(repo / "tmc3"), os.X_OK):
        raise ValueError("The PCGCv2 codec needs an executable ./tmc3.")

    current = power_log.segments[-1]
    first = windows_clock_anchor()
    age = first["windows_utc_s"] - current.times[-1]
    if age < -2 or age > 15:
        raise ValueError("Start a fresh, active HWiNFO CSV on the remote Windows PC and try again.")
    out = (args.output or repo / "results_cpu_{}_wsl".format(args.rate) /
          datetime.now().strftime("%Y%m%d_%H%M%S_%f")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Run directory:", out, flush=True)
    print("CPU, {}, {} threads, {} repeats, target {:.2f} s/window".format(
        args.rate, args.threads, args.repeats, target), flush=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    sys.path.insert(0, str(repo))
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    from pcc_model import PCCModel
    from coder import Coder
    from data_utils import load_sparse_tensor, sort_spare_tensor, array2vector

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    device = torch.device("cpu")
    if torch.cuda.is_available():
        raise RuntimeError("CPU mode could not be enforced.")
    model = PCCModel().to(device).eval()
    model.load_state_dict(torch.load(str(checkpoint), map_location=device)["model"])
    cloud = load_sparse_tensor(str(ply), device)
    point_count = len(cloud)
    memory_budget = int(args.memory_gib * 2 ** 30)
    rng = random.Random(0)
    output_path = out / "r1_windows.csv"

    with tempfile.TemporaryDirectory(prefix=".pcgcv2_wsl_", dir=repo) as scratch:
        prefix = os.path.relpath(os.path.join(scratch, "sample"), repo)
        coder = Coder(model=model, filename=prefix)
        print("Preparing the actual encoder and decoder inputs.", flush=True)
        state = build_state(model, coder, cloud)
        for stage in range(3):
            data = state["d{}".format(stage)]
            classified = state.pop("c{}".format(stage))
            if (data.coordinate_manager is not classified.coordinate_manager or
                    data.coordinate_map_key.get_key() != classified.coordinate_map_key.get_key()):
                raise ValueError("Classifier coordinates differ from the pruning input.")
            state["prune_scores{}".format(stage)] = classified.F.detach()
        del data, classified
        state.pop("p2", None)
        release_coordinate_maps(state)
        del cloud
        release_memory()
        print("Prepared inputs; WSL memory available: {:.2f} GiB".format(
            available_memory() / 2 ** 30), flush=True)
        selected = set(KAGGLE_MISSING_MODULES) if args.missing_kaggle else None
        if args.modules is not None:
            selected = {name.strip() for name in args.modules.split(",") if name.strip()}
            if not selected:
                raise ValueError("--modules needs at least one module name.")
        modules = make_modules(model, coder, state, selected)
        retain_module_inputs(state, modules)
        release_memory()
        plans = {}
        for module in modules:
            plan = calibrate(module, target)
            if "_pruning" in module["name"]:
                plan = verify_pruning_window(module, plan, target, memory_budget,
                                             current.period, first["uncertainty_s"])
            plans[module["name"]] = plan
            count = batch_count(plan, memory_budget)
            print("Calibrated", module["name"], "calls/window =", count, flush=True)

        fields = ["module", "side", "group", "kind", "order", "gmacs", "repeat", "input_mode",
                  "calls", "start_perf_s", "end_perf_s"]
        with output_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for repeat in range(1, args.repeats + 1):
                order = list(range(len(modules)))
                rng.shuffle(order)
                for index in order:
                    module = modules[index]
                    name = module["name"]
                    plan = plans[name]
                    count = batch_count(plan, memory_budget)
                    while True:
                        window = (">= {:.2f} seconds".format(target) if plan.shared_input
                                  else "{} call(s)".format(count))
                        print("Repeat {}/{}: {} ({})".format(
                            repeat, args.repeats, name, window), flush=True)
                        try:
                            if plan.shared_input:
                                start, end, count = run_shared_window(module, target)
                            else:
                                start, end = run_calls(module, count)
                            break
                        except (RuntimeError, MemoryError) as error:
                            memory_error = isinstance(error, MemoryError) or any(
                                word in str(error).lower() for word in ("out of memory", "allocat")
                            )
                            if plan.shared_input or count <= 1 or not memory_error:
                                raise
                        count = max(1, count // 2)
                        plans[name] = CallPlan(count, plan.bytes_per_call, plan.shared_input)
                        release_memory()
                    release_memory()
                    print("Measured {} calls in {:.3f} seconds".format(count, end - start), flush=True)
                    writer.writerow({
                        "module": name, "side": module["side"], "group": module["group"],
                        "kind": module["kind"], "order": index, "gmacs": module["macs"] / 1e9,
                        "input_mode": "shared" if module["shared_input"] else "independent",
                        "repeat": repeat, "calls": count, "start_perf_s": start, "end_perf_s": end,
                    })
                    stream.flush()
                print("Completed repeat {}/{}".format(repeat, args.repeats), flush=True)

    last = windows_clock_anchor()
    context = {
        "rate": args.rate, "device": "cpu", "method": METHOD,
        "cpu": next((line.split(":", 1)[1].strip() for line in
                     Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), None),
        "linux_kernel": platform.release(), "torch": torch.__version__, "minkowski": ME.__version__,
        "threads": torch.get_num_threads(), "repeats": args.repeats, "rho": 1.0,
        "points": point_count, "ply": str(ply), "ply_sha256": sha256(ply),
        "checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint),
        "log": str(args.hwinfo_log.resolve()), "power_column": power_log.column,
        "log_period_at_start_s": current.period, "target_window_s": target,
        "batch_memory_budget_gib": args.memory_gib,
        "shared_input_windows": "run until target duration, then record actual call count",
        "module_subset": selected is not None,
        "measured_modules": [module["name"] for module in modules],
        "reference_types": "cpu/mixed/gpu describe the original GPU pipeline; all calls here execute on CPU",
        "pruning_inputs": "independent coordinate managers; read-only features and classifier scores shared if row order matches; setup excluded",
        "pruning_window_preflight": "a real memory-bounded batch must span at least six log intervals plus clock margin before repeats start",
        "first_clock_anchor": first, "last_clock_anchor": last,
    }
    (out / "experiment.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    print("Captured windows:", output_path)
    print("Stop the HWiNFO log, then run --report with this run directory and the same CSV.")


def presentation_table(table, subset_run):
    """Readable per-call estimates; keep numeric values in a separate CSV."""
    def number(value, digits=4):
        return "—" if not math.isfinite(value) else "{:.{}f}".format(value, digits)

    def interval(mean, half_width):
        if not math.isfinite(mean):
            return "—"
        return number(mean) + " ± " + number(half_width)

    scope = "sélection" if subset_run else "tous"
    energy_column = ("cpu_energy_share_selected_phase_pct" if subset_run
                     else "cpu_energy_share_phase_pct")
    time_column = "time_share_selected_phase_pct" if subset_run else "time_share_phase_pct"
    formatted = table[["type"]].copy()
    formatted["GMACs"] = table["GMACs"].map(lambda value: number(value, 3))
    formatted["temps (s) ± IC95"] = [interval(row.time_s, row.time_ci95_s)
                                       for row in table.itertuples()]
    formatted["énergie CPU estimée (J) ± IC95"] = [
        interval(row.energy_j_estimated, row.energy_ci95_j) for row in table.itertuples()]
    formatted["% énergie CPU ({})".format(scope)] = table[energy_column].map(lambda value: number(value, 1))
    formatted["% temps ({})".format(scope)] = table[time_column].map(lambda value: number(value, 1))
    formatted["fenêtre moyenne (s)"] = table["mean_window_s"].map(lambda value: number(value, 3))
    formatted["appels/mesure"] = [
        str(int(row.calls_min)) if row.calls_min == row.calls_max
        else "{}–{}".format(int(row.calls_min), int(row.calls_max)) for row in table.itertuples()]
    return formatted


def add_shares(table, subset_run):
    """Derive shares from complete module estimates, never from missing energy."""
    for label in ("cpu_energy_share_phase_pct", "cpu_energy_share_network_pct", "time_share_phase_pct",
                  "cpu_energy_share_selected_phase_pct", "time_share_selected_phase_pct"):
        table[label] = float("nan")
    for phase in ("enc", "dec"):
        mask = table["phase"].eq(phase) & table["group"].ne("TOTAL")
        parts = table.loc[mask]
        total_time = parts["time_s"].sum()
        if total_time > 0:
            table.loc[mask, "time_share_selected_phase_pct"] = 100 * parts["time_s"] / total_time
        total_energy = parts["energy_j_estimated"].sum()
        if len(parts) and parts["energy_windows"].eq(parts["windows"]).all() and total_energy > 0:
            table.loc[mask, "cpu_energy_share_selected_phase_pct"] = 100 * parts["energy_j_estimated"] / total_energy
        if subset_run:
            continue
        table.loc[mask, "time_share_phase_pct"] = table.loc[mask, "time_share_selected_phase_pct"]
        for subset, label in ((mask, "cpu_energy_share_phase_pct"),
                              (mask & table["type"].eq("gpu"), "cpu_energy_share_network_pct")):
            selected = table.loc[subset]
            total = selected["energy_j_estimated"].sum()
            if len(selected) and selected["energy_windows"].eq(selected["windows"]).all() and total > 0:
                table.loc[subset, label] = 100 * selected["energy_j_estimated"] / total


def merge_reports(directory, previous_directory):
    """Replace retried module rows, retaining the earlier successful modules."""
    import pandas as pd

    directory, previous_directory = directory.resolve(), previous_directory.resolve()
    if directory == previous_directory:
        raise ValueError("--merge-with must name an earlier, different run directory.")
    current_context = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    old_context = json.loads((previous_directory / "experiment.json").read_text(encoding="utf-8"))
    matching = ("rate", "device", "cpu", "threads", "rho", "points", "ply_sha256",
                "checkpoint_sha256", "torch", "minkowski", "repeats", "power_column")
    mismatch = [key for key in matching if key not in current_context or key not in old_context
                or current_context[key] != old_context[key]]
    if mismatch:
        raise ValueError("Cannot combine runs with different/missing settings: " + ", ".join(mismatch))
    current = pd.read_csv(directory / "cpu_r1_table.csv", index_col="module")
    old = pd.read_csv(previous_directory / "cpu_r1_table.csv", index_col="module")
    if current.index.has_duplicates or old.index.has_duplicates:
        raise ValueError("A source table contains duplicate module rows.")
    current["source_run"] = str(directory)
    old["source_run"] = str(previous_directory)
    replaced = sorted(set(old.index) & set(current.index))
    combined = pd.concat([old.loc[~old.index.isin(current.index)], current])
    names = sorted(combined.index, key=lambda name: (0 if name.startswith("enc.") else 1, name))
    combined = combined.loc[names].copy()
    combined["order"] = range(len(combined))
    add_shares(combined, True)
    formatted = presentation_table(combined, True)
    combined.to_csv(directory / "cpu_r1_merged_table.csv")
    formatted.to_csv(directory / "cpu_r1_merged_table_formatted.csv", encoding="utf-8-sig")
    provenance = {"source_runs": [str(previous_directory), str(directory)],
                  "replaced_modules": replaced, "matching_settings": list(matching),
                  "method": "retain individual module means and CIs; newer run replaces retried rows; shares recomputed",
                  "scope": "CPU package estimates from separate sessions on the same CPU, point cloud and checkpoint",
                  "limitations": "background activity and temperature may differ between sessions; phase shares use summed isolated module means"}
    (directory / "merged_report_sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Combined table (earlier successful modules + retried modules):")
    print(formatted.to_string())
    print(combined[["energy_windows", "windows"]].to_string())
    print("Combined percentages are per encoder/decoder selection, across the two sessions.")
    print("Combined readable table:", directory / "cpu_r1_merged_table_formatted.csv")


def report(directory, power_log):
    import pandas as pd
    from scipy import stats

    context = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    if power_log.column != context["power_column"]:
        raise ValueError("Use the same HWiNFO power log as the benchmark.")
    first = context["first_clock_anchor"]
    last = context["last_clock_anchor"]
    monotonic_span = last["wsl_perf_s"] - first["wsl_perf_s"]
    utc_span = last["windows_utc_s"] - first["windows_utc_s"]
    margin = max(first["uncertainty_s"], last["uncertainty_s"])
    if monotonic_span <= 0 or abs(utc_span - monotonic_span) > max(0.12, 2 * margin):
        raise ValueError("Windows and WSL clocks changed relative to each other during this run.")

    def windows_utc(value):
        return first["windows_utc_s"] + (value - first["wsl_perf_s"]) * utc_span / monotonic_span

    raw = pd.read_csv(directory / "r1_windows.csv")
    expected_repeats = set(range(1, context["repeats"] + 1))
    if (raw.empty or raw.duplicated(["module", "repeat"]).any() or
            any(set(group["repeat"]) != expected_repeats for _, group in raw.groupby("module")) or
            (context.get("measured_modules") and set(raw["module"]) != set(context["measured_modules"]))):
        raise ValueError("The benchmark capture is incomplete.")
    raw["window_s"] = raw["end_perf_s"] - raw["start_perf_s"]
    raw["seconds_per_call"] = raw["window_s"] / raw["calls"]
    raw["start_utc_s"] = raw["start_perf_s"].map(windows_utc)
    raw["end_utc_s"] = raw["end_perf_s"].map(windows_utc)
    results = [integrate_logged_window(power_log, row.start_utc_s, row.end_utc_s, margin)
               for row in raw.itertuples()]
    raw["joules_per_call_estimated"] = [
        float("nan") if result[0] is None else result[0] / calls
        for result, calls in zip(results, raw["calls"])
    ]
    raw["complete_power_intervals"] = [result[1] for result in results]
    raw["energy_status"] = [result[2] for result in results]

    def ci95(series):
        values = series.dropna()
        n = len(values)
        return stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")

    grouped = raw.groupby("module", sort=False)
    table = grouped.agg(
        phase=("side", "first"), group=("group", "first"), type=("kind", "first"),
        order=("order", "first"), GMACs=("gmacs", "first"),
        time_s=("seconds_per_call", "mean"), time_ci95_s=("seconds_per_call", ci95),
        energy_j_estimated=("joules_per_call_estimated", "mean"),
        energy_ci95_j=("joules_per_call_estimated", ci95),
        energy_windows=("joules_per_call_estimated", "count"), windows=("repeat", "count"),
        mean_window_s=("window_s", "mean"), calls_min=("calls", "min"), calls_max=("calls", "max"),
    ).sort_values("order")
    table["execution_device"] = "cpu"
    add_shares(table, context.get("module_subset", False))

    raw.to_csv(directory / "r1_energy_windows.csv", index=False)
    table.to_csv(directory / "cpu_r1_table.csv")
    formatted = presentation_table(table, context.get("module_subset", False))
    formatted.to_csv(directory / "cpu_r1_table_formatted.csv", encoding="utf-8-sig")
    intervals = [b - a for segment in power_log.segments
                 for a, b in zip(segment.times, segment.times[1:])]
    report_info = {"method": METHOD, "sensor": power_log.column,
                   "median_log_interval_s": statistics.median(intervals) if intervals else None,
                   "duplicate_power_rows_ignored": power_log.duplicate_rows,
                   "timestamp_break_rows": power_log.break_rows,
                   "minimum_complete_intervals": MIN_COMPLETE_INTERVALS,
                   "clock_alignment_margin_s": margin, "scope": "Windows host CPU package",
                   "execution_device": "cpu", "baseline_subtracted": False,
                   "type_column": "original GPU pipeline labels; every module in this experiment runs on CPU",
                   "gmacs": "estimated convolution MACs only; dash means not evaluated for this operation",
                   "percentages": "per encoder or decoder, excluding TOTAL; selection headings use measured blocks only; energy shares require all windows valid",
                   "confidence_intervals": "Student t 95% intervals across repeat means; sensor accuracy and background-load bias are not included",
                   "window_and_calls": "window is mean elapsed batch duration; calls is actual min-max across repeats; exact values in r1_energy_windows.csv"}
    (directory / "energy_method.json").write_text(json.dumps(report_info, indent=2), encoding="utf-8")
    print(formatted.to_string())
    print("All modules execute on CPU. Type = original GPU-pipeline category (cpu/mixed/gpu).")
    print("Percentages are per encoder/decoder, excluding TOTAL.")
    if context.get("module_subset", False):
        print("Selection percentages cover only the selected blocks, not the full model.")
    print("GMACs: — = not evaluated for non-convolution operations, not zero work.")
    print("Usable energy windows / captured windows:")
    print(table[["energy_windows", "windows"]].to_string())
    print("Readable CPU r1 table:", directory / "cpu_r1_table_formatted.csv")
    print("Numeric CPU r1 table:", directory / "cpu_r1_table.csv")
    missing = raw["joules_per_call_estimated"].isna()
    if missing.any():
        print("Windows without an energy estimate:", int(missing.sum()))
        print(raw.loc[missing, "energy_status"].value_counts().to_string())
    if missing.all():
        raise ValueError("No window had usable power coverage. Check the CSV and window length.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwinfo-log", required=True, type=Path, help="HWiNFO CSV path in WSL.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-log", action="store_true", help="Check the CSV without importing PCGCv2.")
    mode.add_argument("--ply", type=Path, help="Record r1 windows for this point cloud.")
    mode.add_argument("--report", type=Path, help="Combine a completed run directory with the CSV.")
    parser.add_argument("--output", type=Path, help="New directory for a benchmark run.")
    parser.add_argument("--merge-with", type=Path,
                        help="With --report, also combine this run with an earlier compatible CPU report.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rate", default="r1", choices=["r1","r2","r3","r4","r5","r6","r7"],
                    help="PCGCv2 checkpoint to measure.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--modules", help="Comma-separated module names for a targeted run.")
    selection.add_argument("--missing-kaggle", action="store_true",
                           help="Measure the nine CPU/mixed blocks missing CPU energy in the GPU run.")
    parser.add_argument("--memory-gib", type=float, default=0.5,
                        help="Upper budget for extra batch memory, also limited by WSL's available RAM.")
    parser.add_argument("--allow-slow-log", action="store_true",
                        help="Allow samples over 1 second apart and use longer windows.")
    args = parser.parse_args()
    if args.merge_with and not args.report:
        parser.error("--merge-with is used together with --report.")
    if args.threads < 1 or args.repeats < 2:
        parser.error("Use at least one thread and two repeats.")
    if not 0 < args.window_seconds < float("inf") or not 0 < args.memory_gib < float("inf"):
        parser.error("Use finite positive window and memory settings.")
    power_log = read_power_log(args.hwinfo_log.expanduser())
    print("Power sensor:", power_log.column)
    if power_log.duplicate_rows:
        print("Ignored {} repeated timestamps with identical power.".format(power_log.duplicate_rows))
    if power_log.break_rows:
        print("Found {} timestamp break(s), first at CSV row {}.".format(
            len(power_log.break_rows), power_log.break_rows[0]))
    if args.report:
        directory = args.report.expanduser()
        report(directory, power_log)
        if args.merge_with:
            merge_reports(directory, args.merge_with.expanduser())
        return

    current = power_log.segments[-1]
    if len(current.times) < 6 or not any(current.watts):
        raise ValueError(
            "The latest uninterrupted log section has {} usable sample(s). "
            "Keep HWiNFO logging for a few more seconds and retry. "
            "If timestamps keep breaking, start a fresh CSV with RFC 3339 timestamps."
            .format(len(current.times))
        )
    period = current.period
    print("Latest uninterrupted section: {} samples. Median interval: {:.3f} s.".format(
        len(current.times), period))
    target = max(args.window_seconds, 6 * period)
    if period > 1.0:
        if not args.allow_slow_log:
            raise ValueError(
                "Set HWiNFO's polling period to about 500 ms and start a fresh CSV, "
                "or add --allow-slow-log to target {:.2f} s per window.".format(target)
            )
        print("Using the slower power log. Target: {:.2f} s per window.".format(target))
    if args.check_log:
        print("The Windows power log is ready for the r1 benchmark.")
    else:
        benchmark(args, power_log, target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
