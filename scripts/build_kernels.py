"""Build the optional rolling-kernel wheel, prove parity and write build.json."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "kernels" / "rolling"
RECORD = CRATE / "build.json"
SOURCE_FILES = ("Cargo.toml", "Cargo.lock", "pyproject.toml", "src/lib.rs")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256() -> str:
    digest = hashlib.sha256()
    for relative in SOURCE_FILES:
        path = CRATE / relative
        if not path.is_file():
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _maturin_command() -> list[str]:
    executable = shutil.which("maturin")
    if executable:
        return [executable]
    uvx = shutil.which("uvx")
    if uvx:
        return [uvx, "maturin"]
    raise RuntimeError("maturin not found; install maturin or run through CI")


def _compiler_version() -> str:
    rustc = shutil.which("rustc")
    if rustc:
        completed = subprocess.run(
            [rustc, "--version"],
            cwd=CRATE,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.stdout.strip():
            return completed.stdout.strip()
    cargo = shutil.which("cargo")
    if cargo:
        completed = subprocess.run(
            [cargo, "--version"],
            cwd=CRATE,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.stdout.strip():
            return completed.stdout.strip()
    return "unknown"


def _build_wheel(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *_maturin_command(),
        "build",
        "--release",
        "--manifest-path",
        str(CRATE / "Cargo.toml"),
        "--out",
        str(out_dir),
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"maturin build failed with exit code {completed.returncode}")
    wheels = sorted(out_dir.glob("upwell_kernels-*.whl"), key=lambda path: path.stat().st_mtime)
    if not wheels:
        raise RuntimeError(f"maturin did not produce a wheel in {out_dir}")
    return wheels[-1]


def _parity_report(wheel: Path, source_hash: str) -> tuple[dict[str, Any], str]:
    import numpy

    from upwell.domain.core.artifact import ArtifactStore, Provenance
    from upwell.domain.quant.kernels import numpy_impl, ref

    with tempfile.TemporaryDirectory(
        prefix="upwell-kernel-wheel-", ignore_cleanup_errors=True
    ) as extracted:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(extracted)
        sys.path.insert(0, extracted)
        try:
            importlib.invalidate_caches()
            module = importlib.import_module("upwell_kernels")
            index = numpy.arange(4096, dtype=numpy.float64)
            values = numpy.ascontiguousarray(100.0 + 10.0 * numpy.sin(index * 0.01))
            values[17] = numpy.nan
            values[2500] = numpy.inf
            ref_mean, ref_std = ref.rolling_mean_std(values.tolist(), 20)
            np_mean, np_std = numpy_impl.rolling_mean_std(values, 20)
            rust_mean, rust_std = module.rolling_mean_std(values, 20)
            arrays = {
                "ref_mean": numpy.asarray(ref_mean, dtype=numpy.float64),
                "np_mean": numpy.asarray(np_mean, dtype=numpy.float64),
                "rust_mean": numpy.asarray(rust_mean, dtype=numpy.float64),
                "ref_std": numpy.asarray(ref_std, dtype=numpy.float64),
                "np_std": numpy.asarray(np_std, dtype=numpy.float64),
                "rust_std": numpy.asarray(rust_std, dtype=numpy.float64),
            }
            masks_match = bool(
                numpy.array_equal(numpy.isnan(arrays["ref_mean"]), numpy.isnan(arrays["rust_mean"]))
                and numpy.array_equal(
                    numpy.isnan(arrays["ref_std"]), numpy.isnan(arrays["rust_std"])
                )
                and numpy.array_equal(
                    numpy.isnan(arrays["np_mean"]), numpy.isnan(arrays["rust_mean"])
                )
            )
            close = bool(
                numpy.allclose(
                    arrays["ref_mean"], arrays["rust_mean"], rtol=1e-12, atol=0.0, equal_nan=True
                )
                and numpy.allclose(
                    arrays["np_mean"], arrays["rust_mean"], rtol=1e-12, atol=0.0, equal_nan=True
                )
                and numpy.allclose(
                    arrays["ref_std"], arrays["rust_std"], rtol=1e-12, atol=0.0, equal_nan=True
                )
                and numpy.allclose(
                    arrays["np_std"], arrays["rust_std"], rtol=1e-12, atol=0.0, equal_nan=True
                )
            )
            finite_mask = numpy.isfinite(arrays["np_mean"]) & numpy.isfinite(arrays["rust_mean"])
            max_abs_error = (
                float(
                    numpy.max(
                        numpy.abs(arrays["np_mean"][finite_mask] - arrays["rust_mean"][finite_mask])
                    )
                )
                if bool(numpy.any(finite_mask))
                else 0.0
            )
            report = {
                "kind": "parity_report",
                "kernel": "rolling_mean_std",
                "samples": int(values.size),
                "window": 20,
                "rtol": 1e-12,
                "masks_match": masks_match,
                "passed": masks_match and close,
                "max_abs_error": max_abs_error,
                "rust_version": str(getattr(module, "__version__", "unknown")),
                "source_sha256": source_hash,
            }
            if not report["passed"]:
                raise RuntimeError("compiled kernel failed parity check")
            with tempfile.TemporaryDirectory(prefix="upwell-kernel-report-") as report_root:
                store = ArtifactStore("kernel_parity_build", root=report_root)
                artifact = store.write_json(
                    report,
                    kind="report",
                    name="parity_report",
                    provenance=Provenance(
                        tool="kernel-parity",
                        args={"kernel": "rolling_mean_std", "rtol": 1e-12},
                    ),
                )
                report["artifact_id"] = artifact.id
            return report, artifact.id
        finally:
            sys.path.remove(extracted)
            sys.modules.pop("upwell_kernels", None)


def build(out_dir: Path, record: Path) -> dict[str, Any]:
    source_hash = source_sha256()
    wheel = _build_wheel(out_dir)
    report, artifact_id = _parity_report(wheel, source_hash)
    from upwell.domain.core.clock import SystemClock

    payload = {
        "compiler": _compiler_version(),
        "flags": "--release",
        "source_sha256": source_hash,
        "built_at": SystemClock().iso(),
        "wheel_filename": wheel.name,
        "wheel_sha256": _sha256(wheel),
        "parity_report_artifact_id": artifact_id,
        "parity_report_artifact": artifact_id,
        "parity_report": report,
    }
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the optional Upwell rolling kernel.")
    parser.add_argument("--out", default=str(ROOT / "dist" / "kernels"))
    parser.add_argument("--record", default=str(RECORD))
    args = parser.parse_args()
    payload = build(Path(args.out), Path(args.record))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
