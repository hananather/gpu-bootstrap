#!/usr/bin/env python3
"""Static CUDA ptxas + nvdisasm SASS auditor wired into the cross-GPU Roofline simulator.

Modes:
  1. Live CUDA audit (when nvcc + nvdisasm are installed):
     Compiles src/cuda/{rao_wu,iid,implicit_gemm}.cu with
     `nvcc -O3 -std=c++17 --ptxas-options=-v -arch=<arch> -cubin` and disassembles
     with `nvdisasm -c`. Fails with non-zero exit code if ANY kernel reports
     spill_store_bytes > 0 or spill_load_bytes > 0 (or SASS LDL/STL spills).
  2. Offline saved-SASS audit (works with $0 / no nvcc installed):
     `python3 tools/sass_audit.py --parse-saved benchmarks/results/v4-sass-sm90.txt`
     Parses real nvdisasm -c output, counts steady-state loop instructions by opcode
     class, and pipes metrics into tools/roofline_sim.py for H100/H200/A100/L4 latency.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Allow running either as `python3 tools/sass_audit.py` or importing as a module.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import roofline_sim  # noqa: E402


_PHILOX_CONSTANTS = ("2daee0ad", "326172a9", "d2511f53", "cd9e8d57")

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_FUNC_PROPS = re.compile(r"Function properties for (\S+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes smem")
_RE_CMEM = re.compile(r"(\d+)\s+bytes cmem\[0\]")

_RE_GLOBAL = re.compile(r"^\s*\.global\s+(\S+)")
_RE_SECTION = re.compile(r"^\s*\.section\s+\.text\.(\S+)")
_RE_LABEL = re.compile(r"^\s*(\.[A-Za-z0-9_$.]+):")
_RE_INS = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:(@!?U?P\d+)\s+)?([A-Z][A-Z0-9_.]+)(.*?);\s*$"
)
_RE_BRA_TARGET = re.compile(r"`\((\.[A-Za-z0-9_$.]+)\)")


@dataclass
class PtxasMetrics:
    kernel: str
    arch: str = "sm_90"
    registers: int = 0
    static_smem_bytes: int = 0
    cmem0_bytes: int = 0
    stack_bytes: int = 0
    spill_store_bytes: int = 0
    spill_load_bytes: int = 0

    @property
    def has_spills(self) -> bool:
        return self.spill_store_bytes > 0 or self.spill_load_bytes > 0


@dataclass
class SassLoopSummary:
    kernel: str
    total_function_ins: int
    loop_head_pc: str
    loop_back_pc: str
    loop_span_ins: int
    steady_state_ins: int
    draws_per_trip: int
    ins_per_draw: float
    opcode_classes: dict[str, int] = field(default_factory=dict)
    has_sass_spills: bool = False


def parse_ptxas_output(stderr_text: str, default_arch: str = "sm_90") -> dict[str, PtxasMetrics]:
    """Parse `nvcc --ptxas-options=-v` stderr into per-kernel resource & spill metrics."""
    metrics: dict[str, PtxasMetrics] = {}
    current_entry: str | None = None
    current_props: str | None = None

    for line in stderr_text.splitlines():
        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            name, arch = m_entry.group(1), m_entry.group(2)
            current_entry = name
            current_props = name
            metrics.setdefault(name, PtxasMetrics(kernel=name, arch=arch))
            continue

        m_props = _RE_FUNC_PROPS.search(line)
        if m_props:
            current_props = m_props.group(1)
            continue

        m_sp = _RE_SPILLS.search(line)
        if m_sp:
            target = current_entry or current_props
            if target:
                rec = metrics.setdefault(target, PtxasMetrics(kernel=target, arch=default_arch))
                # Accumulate helper function spills into the enclosing entry kernel as well.
                rec.stack_bytes = max(rec.stack_bytes, int(m_sp.group(1)))
                rec.spill_store_bytes += int(m_sp.group(2))
                rec.spill_load_bytes += int(m_sp.group(3))
            continue

        if current_entry and "Used" in line and "registers" in line:
            rec = metrics[current_entry]
            m_r = _RE_REGS.search(line)
            if m_r:
                rec.registers = int(m_r.group(1))
            m_s = _RE_SMEM.search(line)
            if m_s:
                rec.static_smem_bytes = int(m_s.group(1))
            m_c = _RE_CMEM.search(line)
            if m_c:
                rec.cmem0_bytes = int(m_c.group(1))

    return metrics


def _classify_opcode(op: str) -> str:
    base = op.split(".", 1)[0]
    if base in ("IMAD", "UIMAD", "XMAD"):
        return "IMAD"
    if base in ("LDG", "LDS", "LDGSTS", "LDSM"):
        return "LDG_LDS"
    if base in ("HMMA", "HGMMA", "DMMA", "IMMA"):
        return "HMMA"
    if base in ("BRA", "BSSY", "BSYNC", "EXIT", "RET", "CALL", "WARPSYNC"):
        return "BRA_BSSY"
    if base in ("LOP3", "ULOP3", "LOP"):
        return "LOP3"
    if base in ("IADD3", "VIADD", "UIADD3", "LEA", "IADD"):
        return "IADD3"
    if base in ("ISETP", "UISETP", "FSETP", "DSETP"):
        return "ISETP"
    if base in ("FADD", "FFMA", "FMUL", "DADD", "DFMA", "HFMA2"):
        return "FADD_FFMA"
    if base in ("LDL", "STL"):
        return "SPILL_LDL_STL"
    return "OTHER"


def _infer_draws_per_trip(kernel_name: str, ins_list: list[tuple[str, str | None, str, str]], classes: dict[str, int]) -> int:
    if "implicit_gemm" in kernel_name or classes.get("HMMA", 0) > 0:
        return 64
    if "poisson" in kernel_name:
        # 8-rep Poisson16 computes 8*g via shift-by-3 (0x3) in prologue; 4-rep uses shift-by-2 (0x2).
        for _pc, _pred, op, ops in ins_list[:24]:
            if op.startswith("SHF.L") and "0x3" in ops:
                return 8
        return 4
    return 4


def _analyze_function_sass(name: str, lines: list[str]) -> SassLoopSummary:
    ins_list: list[tuple[str, str | None, str, str]] = []
    labels: dict[str, int] = {}

    for line in lines:
        m_lab = _RE_LABEL.match(line)
        if m_lab:
            labels[m_lab.group(1)] = len(ins_list)
            continue
        m_ins = _RE_INS.match(line)
        if m_ins:
            pc, pred, op, operands = m_ins.groups()
            ins_list.append((pc, pred, op, operands.strip()))

    if not ins_list:
        return SassLoopSummary(name, 0, "0x0", "0x0", 0, 0, 4, 0.0, {}, False)

    # Identify all non-trivial backward-branch loops (span > 1).
    raw_loops: list[tuple[int, int]] = []  # (head, back)
    for idx, (_pc, _pred, op, operands) in enumerate(ins_list):
        if not op.startswith("BRA"):
            continue
        m_t = _RE_BRA_TARGET.search(operands)
        if not m_t or m_t.group(1) not in labels:
            continue
        head = labels[m_t.group(1)]
        if head < idx:
            raw_loops.append((head, idx))

    # Score each loop by Philox/HMMA instructions OUTSIDE its strictly nested sub-loops.
    def is_philox_ins(ops: str) -> bool:
        low = ops.lower()
        return any(c in low for c in _PHILOX_CONSTANTS)

    scored_loops: list[tuple[int, int, int, int]] = []
    for head, back in raw_loops:
        nested = [(sh, sb) for sh, sb in raw_loops if sh >= head and sb <= back and (sh, sb) != (head, back)]
        own_philox = 0
        own_hmma = 0
        for i in range(head, back + 1):
            if any(sh <= i <= sb for sh, sb in nested):
                continue
            if is_philox_ins(ins_list[i][3]):
                own_philox += 1
            if _classify_opcode(ins_list[i][2]) == "HMMA":
                own_hmma += 1
        score = own_philox + 8 * own_hmma
        scored_loops.append((score, back - head + 1, head, back))

    if scored_loops:
        # Select loop with highest own Philox/HMMA score (tie-break: larger steady loop first if tie).
        scored_loops.sort(key=lambda t: (-t[0], t[1]))
        _, span, head, back = scored_loops[0]
        loop_ins = ins_list[head : back + 1]
        head_pc = f"0x{ins_list[head][0]}"
        back_pc = f"0x{ins_list[back][0]}"
    else:
        head, back = 0, len(ins_list) - 1
        span = len(ins_list)
        loop_ins = ins_list
        head_pc = f"0x{ins_list[0][0]}"
        back_pc = f"0x{ins_list[-1][0]}"

    cold_mask = [False] * len(loop_ins)

    # 1. Mask strictly nested Lemire retry loops (high Philox hits, 0 LDG/LDS) and record-only
    #    word loops (contain STG) inside the selected main loop.
    nested_in_main = [
        (sh, sb) for sh, sb in raw_loops if head < sh and sb < back
    ]
    word_loops: list[tuple[int, int]] = []
    for sh, sb in nested_in_main:
        sub_body = ins_list[sh : sb + 1]
        sub_ph = sum(1 for _, _, _, ops in sub_body if is_philox_ins(ops))
        sub_ld = sum(1 for _, _, o, _ in sub_body if _classify_opcode(o) == "LDG_LDS")
        sub_stg = sum(1 for _, _, o, _ in sub_body if o.startswith("STG"))
        if sub_ph >= 12 and sub_ld == 0:
            # Cold inline Lemire retry loop.
            for k in range(sh - head, sb - head + 1):
                cold_mask[k] = True
        elif sub_stg > 0:
            # Record-mode duplicate word loop (not executed in production/timing path).
            for k in range(sh - head, sb - head + 1):
                cold_mask[k] = True
        elif sub_ld >= 1:
            word_loops.append((sh, sb))

    # 2. Mask short cold call-sites (out-of-line __noinline__ retry / poisson_tail).
    for rel_i, (_pc, _pred, op, operands) in enumerate(loop_ins):
        if cold_mask[rel_i] or not op.startswith("BRA") or rel_i == len(loop_ins) - 1:
            continue
        m_t = _RE_BRA_TARGET.search(operands)
        if not m_t or m_t.group(1) not in labels:
            continue
        t_abs = labels[m_t.group(1)]
        cur_abs = head + rel_i
        if cur_abs < t_abs <= back and (t_abs - cur_abs) <= 24:
            skipped = ins_list[cur_abs + 1 : t_abs]
            if any(o.startswith("CALL") for _, _, o, _ in skipped):
                for k in range(rel_i + 1, t_abs - head):
                    cold_mask[k] = True

    hot_ins = [ins for ins, is_cold in zip(loop_ins, cold_mask) if not is_cold]
    classes: dict[str, int] = {
        "IMAD": 0,
        "LDG_LDS": 0,
        "HMMA": 0,
        "BRA_BSSY": 0,
        "LOP3": 0,
        "IADD3": 0,
        "ISETP": 0,
        "FADD_FFMA": 0,
        "SPILL_LDL_STL": 0,
        "OTHER": 0,
    }
    for _pc, _pred, op, _ops in hot_ins:
        classes[_classify_opcode(op)] += 1

    # Check the entire function for LDL/STL spill instructions.
    has_sass_spills = any(_classify_opcode(op) == "SPILL_LDL_STL" for _, _, op, _ in ins_list)

    # If the compiler kept the 4-word loop rolled (1 LDG/LDS inside a nested word loop),
    # multiply its hot body by 4 (adding 3 more iterations to both total and per-class counts).
    steady_count = len(hot_ins)
    if word_loops and "poisson" not in name and "implicit_gemm" not in name:
        # Pick the tightest non-record word loop with 1 hot LDG/LDS.
        word_loops.sort(key=lambda t: t[1] - t[0])
        for sh, sb in word_loops:
            sub_hot = [
                loop_ins[k] for k in range(sh - head, sb - head + 1) if not cold_mask[k]
            ]
            sub_ld = sum(1 for _, _, o, _ in sub_hot if _classify_opcode(o) == "LDG_LDS")
            if sub_ld == 1:
                steady_count += 3 * len(sub_hot)
                for _pc, _pred, op, _ops in sub_hot:
                    classes[_classify_opcode(op)] += 3
                break

    draws_per_trip = _infer_draws_per_trip(name, ins_list, classes)
    ins_per_draw = steady_count / max(1, draws_per_trip)

    return SassLoopSummary(
        kernel=name,
        total_function_ins=len(ins_list),
        loop_head_pc=head_pc,
        loop_back_pc=back_pc,
        loop_span_ins=span,
        steady_state_ins=steady_count,
        draws_per_trip=draws_per_trip,
        ins_per_draw=ins_per_draw,
        opcode_classes=classes,
        has_sass_spills=has_sass_spills,
    )


def parse_nvdisasm_text(text: str) -> dict[str, SassLoopSummary]:
    """Parse `nvdisasm -c` output containing one or more CUDA kernels."""
    sections: dict[str, list[str]] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []

    for line in text.splitlines():
        m_sec = _RE_SECTION.match(line)
        if m_sec:
            if cur_name and cur_lines:
                sections[cur_name] = cur_lines
            cur_name = m_sec.group(1).split(",")[0].strip()
            cur_lines = []
            continue
        m_glob = _RE_GLOBAL.match(line)
        if m_glob and cur_name is None:
            cur_name = m_glob.group(1).strip()
            cur_lines = []
            continue
        if cur_name is not None:
            cur_lines.append(line)

    if cur_name and cur_lines:
        sections[cur_name] = cur_lines

    return {name: _analyze_function_sass(name, lines) for name, lines in sections.items()}


def _predict_cross_gpu(
    kernel_name: str, sass: SassLoopSummary, ptx: PtxasMetrics | None
) -> dict[str, float]:
    """Pipe parsed SASS & ptxas metrics into tools/roofline_sim.py for H100/H200/A100/L4."""
    n, B = 10_000, 100_000
    regs = ptx.registers if ptx and ptx.registers > 0 else 48
    out_ms: dict[str, float] = {}

    for gpu_key in ("h100", "h200", "a100", "l4"):
        if "implicit_gemm" in kernel_name or sass.opcode_classes.get("HMMA", 0) > 0:
            scheme = "rademacher" if "RADEMACHER" in kernel_name or "1," in kernel_name else "poisson"
            pred = roofline_sim.predict_implicit_gemm(
                gpu_key, n, B, K=64, scheme=scheme, bits=16, rounds=10, kb_per_cta=128
            )
        elif "poisson" in kernel_name:
            C = 2 if "pairs" in kernel_name else 1
            reps = sass.draws_per_trip
            block_size = 256
            blocks = (B + reps * (block_size // 32) - 1) // (reps * (block_size // 32))
            pred = roofline_sim.predict_from_sass_metrics(
                gpu_key,
                kernel_name,
                n=n,
                B=B,
                ins_per_draw=sass.ins_per_draw,
                regs_per_thread=regs,
                smem_bytes=0,
                block_size=block_size,
                blocks=blocks,
                draws=n * B,
                elem_bytes=C * 4,
                random_gather=False,
                uses_shared_table=False,
            )
        elif "rao_wu" in kernel_name:
            is_block = kernel_name.startswith("rao_wu_philox") and "warp" not in kernel_name
            is_shared = "shared" in kernel_name
            smem = n * 4 if is_shared else (128 if is_block else 0)
            block_size = 128 if is_block else (512 if smem > 49152 else 256)
            blocks = B if is_block else (B + (block_size // 32) - 1) // (block_size // 32)
            pred = roofline_sim.predict_from_sass_metrics(
                gpu_key,
                kernel_name,
                n=n,
                B=B,
                H=4,
                ins_per_draw=sass.ins_per_draw,
                regs_per_thread=regs,
                smem_bytes=smem,
                block_size=block_size,
                blocks=blocks,
                draws=B * (n - 4),
                elem_bytes=4,
                random_gather=True,
                uses_shared_table=is_shared,
                overhead_ins_per_stratum=18.0,
            )
        else:
            C = 2 if "pairs" in kernel_name else 1
            is_shared = "shared" in kernel_name
            smem = (n * C * 4) if is_shared else 0
            block_size = 512 if smem > 49152 else 256
            blocks = (B + (block_size // 32) - 1) // (block_size // 32)
            pred = roofline_sim.predict_from_sass_metrics(
                gpu_key,
                kernel_name,
                n=n,
                B=B,
                ins_per_draw=sass.ins_per_draw,
                regs_per_thread=regs,
                smem_bytes=smem,
                block_size=block_size,
                blocks=blocks,
                draws=n * B,
                elem_bytes=C * 4,
                random_gather=True,
                uses_shared_table=is_shared,
            )
        out_ms[gpu_key] = pred.time_s * 1e3

    return out_ms


def _load_companion_ptxas(sass_path: Path) -> dict[str, PtxasMetrics]:
    """Load audited ptxas metrics from sibling JSON when auditing saved SASS dumps."""
    candidates = [
        sass_path.with_name("v4-sass-h100.json"),
        sass_path.with_name("sass-h100.json"),
    ]
    out: dict[str, PtxasMetrics] = {}
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text())
        except Exception:
            continue
        ptx = data.get("ptxas", {})
        for kname, info in ptx.items():
            out[kname] = PtxasMetrics(
                kernel=kname,
                arch="sm_90",
                registers=int(info.get("registers", 0)),
                static_smem_bytes=int(info.get("static_shared_bytes", 0)),
                stack_bytes=int(info.get("stack_bytes", 0)),
                spill_store_bytes=int(info.get("spill_store_bytes", 0)),
                spill_load_bytes=int(info.get("spill_load_bytes", 0)),
            )
    return out


def audit_live_cuda(
    repo_root: Path, arches: list[str], sources: list[str]
) -> tuple[list[dict[str, Any]], bool]:
    """Compile CUDA sources with nvcc --ptxas-options=-v and disassemble with nvdisasm -c."""
    nvcc = shutil.which("nvcc")
    nvdisasm = shutil.which("nvdisasm")
    if not nvcc:
        raise FileNotFoundError("nvcc not found in PATH")

    include_dir = repo_root / "include"
    records: list[dict[str, Any]] = []
    any_spill = False

    with tempfile.TemporaryDirectory(prefix="gb-sass-audit-") as tmpdir:
        tmp = Path(tmpdir)
        for arch in arches:
            for rel_src in sources:
                src_path = repo_root / rel_src
                cubin_path = tmp / f"{src_path.stem}_{arch}.cubin"
                cmd = [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "-cubin",
                    f"-arch={arch}",
                    f"-I{include_dir}",
                    "--ptxas-options=-v",
                    str(src_path),
                    "-o",
                    str(cubin_path),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"nvcc failed on {rel_src} ({arch}):\n{res.stderr}"
                    )
                ptx_map = parse_ptxas_output(res.stderr, default_arch=arch)

                sass_map: dict[str, SassLoopSummary] = {}
                if nvdisasm and cubin_path.is_file():
                    dis = subprocess.run(
                        [nvdisasm, "-c", str(cubin_path)], capture_output=True, text=True
                    )
                    if dis.returncode == 0:
                        sass_map = parse_nvdisasm_text(dis.stdout)

                all_kernels = sorted(set(ptx_map.keys()) | set(sass_map.keys()))
                for kname in all_kernels:
                    ptx = ptx_map.get(kname, PtxasMetrics(kernel=kname, arch=arch))
                    sass = sass_map.get(kname)
                    spilled = ptx.has_spills or (sass is not None and sass.has_sass_spills)
                    if spilled:
                        any_spill = True
                    preds = _predict_cross_gpu(kname, sass, ptx) if sass else {}
                    records.append({
                        "source": rel_src,
                        "arch": arch,
                        "kernel": kname,
                        "ptxas": asdict(ptx),
                        "sass": asdict(sass) if sass else None,
                        "pred_ms_n10k_B100k": preds,
                        "spilled": spilled,
                    })

    return records, any_spill


def audit_saved_sass(paths: list[Path]) -> tuple[list[dict[str, Any]], bool]:
    """Audit saved nvdisasm -c listings without requiring nvcc."""
    records: list[dict[str, Any]] = []
    any_spill = False

    for path in paths:
        ptx_map = _load_companion_ptxas(path)
        sass_map = parse_nvdisasm_text(path.read_text())
        for kname, sass in sass_map.items():
            ptx = ptx_map.get(kname)
            spilled = sass.has_sass_spills or (ptx is not None and ptx.has_spills)
            if spilled:
                any_spill = True
            preds = _predict_cross_gpu(kname, sass, ptx)
            records.append({
                "source": str(path.name),
                "arch": ptx.arch if ptx else "sm_90",
                "kernel": kname,
                "ptxas": asdict(ptx) if ptx else None,
                "sass": asdict(sass),
                "pred_ms_n10k_B100k": preds,
                "spilled": spilled,
            })

    return records, any_spill


def print_audit_table(records: list[dict[str, Any]]) -> None:
    print("Static CUDA SASS + ptxas Audit -> Cross-GPU Roofline Predictions (n=10k, B=100k)")
    print("=" * 124)
    print(
        f"{'Arch':6s} {'Kernel':34s} {'Regs':>4s} {'Spill':>5s} {'Ins/d':>6s} "
        f"{'IMAD':>4s} {'LD':>3s} {'HMMA':>4s} {'BRA':>4s} | "
        f"{'H100ms':>7s} {'H200ms':>7s} {'A100ms':>7s} {'L4ms':>7s}"
    )
    print("-" * 124)
    for rec in records:
        ptx = rec["ptxas"] or {}
        sass = rec["sass"] or {}
        cls = sass.get("opcode_classes", {})
        preds = rec.get("pred_ms_n10k_B100k", {})
        regs = ptx.get("registers", 0)
        spills = int(ptx.get("spill_store_bytes", 0)) + int(ptx.get("spill_load_bytes", 0))
        ins_d = sass.get("ins_per_draw", 0.0)
        kshort = rec["kernel"][:34]
        print(
            f"{rec['arch']:6s} {kshort:34s} {regs:4d} {spills:5d} {ins_d:6.2f} "
            f"{cls.get('IMAD', 0):4d} {cls.get('LDG_LDS', 0):3d} "
            f"{cls.get('HMMA', 0):4d} {cls.get('BRA_BSSY', 0):4d} | "
            f"{preds.get('h100', 0.0):7.3f} {preds.get('h200', 0.0):7.3f} "
            f"{preds.get('a100', 0.0):7.3f} {preds.get('l4', 0.0):7.3f}"
        )
    print("=" * 124)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Static nvcc ptxas + nvdisasm SASS auditor with spill gate and Roofline hook."
    )
    parser.add_argument(
        "--arch",
        default="sm_90,sm_80",
        help="Comma-separated CUDA architectures for live nvcc audit (default: sm_90,sm_80).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["src/cuda/rao_wu.cu", "src/cuda/iid.cu", "src/cuda/implicit_gemm.cu"],
        help="Relative paths to CUDA source files.",
    )
    parser.add_argument(
        "--parse-saved",
        nargs="+",
        type=Path,
        default=None,
        help="Audit saved nvdisasm -c text files instead of invoking nvcc.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.parse_saved:
        records, any_spill = audit_saved_sass(args.parse_saved)
    elif shutil.which("nvcc"):
        arches = [a.strip() for a in args.arch.split(",") if a.strip()]
        records, any_spill = audit_live_cuda(repo_root, arches, args.sources)
    else:
        saved_defaults = [
            p
            for p in (
                repo_root / "benchmarks" / "results" / "sass-block-sm90.txt",
                repo_root / "benchmarks" / "results" / "v4-sass-sm90.txt",
            )
            if p.is_file()
        ]
        print(
            "nvcc not found in PATH; falling back to saved SM90 SASS listings "
            f"({', '.join(p.name for p in saved_defaults)})."
        )
        records, any_spill = audit_saved_sass(saved_defaults)

    print_audit_table(records)

    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps({"spilled": any_spill, "kernels": records}, indent=2) + "\n"
        )

    if any_spill:
        print("SPILL GATE FAILED: one or more kernels have non-zero spill stores/loads.", file=sys.stderr)
        return 1

    print(f"SPILL GATE PASSED: {len(records)} kernel(s) audited with 0 register spills.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
