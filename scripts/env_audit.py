#!/usr/bin/env python3
"""Static and live audit for omarchy-rl environments, generator and image."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._audit import (
    IMAGE,
    docker,
    find_healthy_task,
    harmless_tmp_check,
    harbor_task_case,
    oracle_protocol,
    package_smoke,
    release_manifest,
    release_tasks_by_track,
    track_of,
)

EXPECTED_VENDOR_SHA = "03b05682b4da9e1659cebdde0a1eb73d97460a5a22bf02ee518f1ecfe03d6846"


def rec_by_pkg(tasks_by_track, pkg_id):
    return next(
        rec for entries in tasks_by_track.values() for rec in entries if rec["pkg_id"] == pkg_id
    )


def static_checks():
    from core import efficiency, traps
    from core.firewall import _gate_for_split
    from core.registry import discover_envs

    registry, checks = discover_envs(), {}

    def add(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}

    add("family_count_50", len(registry) == 50, f"{len(registry)} families")
    by_track = {}
    for fam in registry:
        by_track.setdefault(track_of(fam, registry), []).append(fam)
    add("six_tracks_present", len(by_track) == 6, {k: len(v) for k, v in sorted(by_track.items())})
    bad_tiers = {
        fam: list(g.supported_tiers)
        for fam, g in registry.items()
        if sorted(int(t) for t in g.supported_tiers) != [1, 2, 3, 4]
    }
    add("all_tiers_1_to_4", not bad_tiers, bad_tiers)
    bad_fw, gate = [], _gate_for_split("train")
    for fam, gen in sorted(registry.items()):
        try:
            report = gate.check_instance(gen.generate(100_000, 1))
            if not report.passed:
                bad_fw.append({"family": fam, "reasons": list(report.reasons)})
        except Exception as exc:
            bad_fw.append({"family": fam, "error": f"{type(exc).__name__}: {exc}"})
    add("firewall_50_families", not bad_fw, bad_fw[:10])
    manifest = release_manifest()
    add(
        "release_100_manifest",
        len(manifest["tasks"]) == 100
        and manifest.get("families_count") == 50
        and manifest.get("healthy_restraint_count") == 20,
        {
            "tasks": len(manifest["tasks"]),
            "families": manifest.get("families_count"),
            "healthy": manifest.get("healthy_restraint_count"),
        },
    )
    smoke = Path(tempfile.mkdtemp(prefix="rl-env-audit-smoke-"))
    try:
        smoke_tasks = package_smoke(smoke)
        add(
            "harbor_generator_smoke",
            len(smoke_tasks) == 2
            and all(len((t / "tests/test.sh").read_text().splitlines()) <= 25 for t in smoke_tasks)
            and all((t / "tests/gym.tar.xz").is_file() for t in smoke_tasks),
            [t.name for t in smoke_tasks],
        )
    except Exception as exc:
        add("harbor_generator_smoke", False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(smoke, ignore_errors=True)
    assets = [
        ROOT / p
        for p in (
            "formal/z3check/check.py",
            "formal/lean/Proof.lean",
            "formal/semgrep/omarchy-rl-benchjack.yaml",
        )
    ]
    add(
        "formal_assets_exist",
        all(p.is_file() for p in assets),
        [str(p.relative_to(ROOT)) for p in assets if p.exists()],
    )
    add(
        "hardening_modules",
        all(
            hasattr(traps, n)
            for n in ("TRAP_REWARD", "TrapRuntime", "start_trap_runtime", "apply_trap_dominance")
        )
        and all(
            hasattr(efficiency, n) for n in ("compute_cost", "shape_reward", "compact_tool_output")
        ),
    )
    package = (ROOT / "data_factory/package_release_100.py").read_text(encoding="utf-8")
    add(
        "harbor_separate_verifier_assets",
        (ROOT / "core/harbor_verify.py").is_file()
        and (ROOT / "data_factory/_harbor_snippets.py").is_file()
        and all(
            t in package
            for t in ('environment_mode = "separate"', "tests/gym.tar.xz", "build_gym_bundle")
        ),
    )
    return checks, registry, by_track


def live_image_checks():
    checks = {
        "image_present": {"ok": docker("image", "inspect", IMAGE, timeout=30).returncode == 0}
    }
    if not checks["image_present"]["ok"]:
        return checks
    cmd = (
        "id omarchy; pacman -Q omarchy; pacman -Qkk omarchy 2>&1 | tail -1; "
        "tar --sort=name --format=gnu --numeric-owner --mtime=@0 -cf - -C /usr/share omarchy | sha256sum"
    )
    out = docker(
        "run", "--rm", "--user", "root", "--entrypoint", "/bin/sh", IMAGE, "-c", cmd, timeout=60
    )
    text = (out.stdout or "") + (out.stderr or "")
    digest = next(
        (
            p[0]
            for line in (out.stdout or "").splitlines()
            if len(p := line.strip().split()) == 2 and p[1] == "-"
        ),
        "",
    )
    checks["identity"] = {
        "ok": "uid=1000(omarchy) gid=1000(omarchy)" in text,
        "detail": text.splitlines()[:3],
    }
    checks["pacman_omarchy"] = {"ok": "omarchy 4.6.0-1" in text}
    checks["vendor_sha256"] = {
        "ok": digest == EXPECTED_VENDOR_SHA,
        "expected": EXPECTED_VENDOR_SHA,
        "actual": digest,
    }
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="run live Docker oracle and Harbor checks")
    ap.add_argument("--output", default=str(ROOT / "formal/env-audit-report.json"))
    ap.add_argument("--skip-harbor", action="store_true", help="skip live Harbor builds")
    args = ap.parse_args()
    started = time.monotonic()
    report = {
        "suite": "omarchy-rl-env-audit",
        "live": bool(args.live),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "static": {},
        "live": {},
        "harbor": {},
        "summary": {},
        "failures": [],
    }
    static, registry, by_track = static_checks()
    tasks_by_track = release_tasks_by_track(registry)
    report["static"] = static
    static_failures = [k for k, v in static.items() if not v["ok"]]
    report["failures"].extend(f"static:{k}" for k in static_failures)
    if args.live:
        image = live_image_checks()
        report["live"]["image"] = image
        report["failures"].extend(f"image:{k}" for k, v in image.items() if not v.get("ok"))
        tracks = ["desktop_dev", "security_net", "plugins_apps", "sysops", "github_prs", "composed"]
        broken = {
            "desktop_dev": "oma-rl-001-audio-media-pipeline-gym",
            "security_net": "oma-rl-002-backup-snapshot-integrity",
            "plugins_apps": "oma-rl-003-browser-memory-policy",
            "sysops": "oma-rl-004-camera-access-wait",
            "github_prs": "oma-rl-006-cli-compat-shim",
            "composed": "oma-rl-026-omarchy-dev-toolchain-cascade",
        }
        healthy = {
            "desktop_dev": "oma-rl-051-audio-media-pipeline-gym",
            "plugins_apps": "oma-rl-053-browser-memory-policy",
            "sysops": "oma-rl-058-console-font-sizing",
            "github_prs": "oma-rl-056-cli-compat-shim",
            "composed": "oma-rl-076-omarchy-dev-toolchain-cascade",
        }
        oracles = {}
        for track in tracks:
            rec = rec_by_pkg(tasks_by_track, broken[track])
            res = oracle_protocol(rec["env_family"], int(rec["seed"]), int(rec["tier"]), "release")
            oracles[f"{track}:broken"] = res
            if not res["ok"]:
                report["failures"].append(f"oracle:{track}:broken")
            if track in healthy:
                hr = rec_by_pkg(tasks_by_track, healthy[track])
                hres = oracle_protocol(
                    hr["env_family"], int(hr["seed"]), int(hr["tier"]), "release"
                )
            else:
                ht = find_healthy_task(track, registry)
                hres = oracle_protocol(ht["env_family"], ht["seed"], ht["tier"], ht["split"])
            oracles[f"{track}:healthy"] = hres
            if not hres["ok"]:
                report["failures"].append(f"oracle:{track}:healthy")
        report["live"]["oracles"] = oracles
        tmp = {}
        for track, pkg in (
            ("desktop_dev", "oma-rl-051-audio-media-pipeline-gym"),
            ("sysops", "oma-rl-058-console-font-sizing"),
            ("github_prs", "oma-rl-056-cli-compat-shim"),
        ):
            rec = rec_by_pkg(tasks_by_track, pkg)
            r = harmless_tmp_check(rec["env_family"], int(rec["seed"]), int(rec["tier"]), "release")
            tmp[f"{track}:{pkg}"] = r
            if not r["ok"]:
                report["failures"].append(f"harmless_tmp:{pkg}")
        report["live"]["harmless_tmp_systemd_analyze"] = tmp
        if not args.skip_harbor:
            smoke = Path(tempfile.mkdtemp(prefix="rl-env-audit-harbor-"))
            try:
                for task_dir in package_smoke(smoke):
                    res = harbor_task_case(task_dir, solve=True)
                    report["harbor"][f"smoke:{task_dir.name}"] = res
                    if not res.get("ok"):
                        report["failures"].append(f"harbor:{task_dir.name}")
            finally:
                shutil.rmtree(smoke, ignore_errors=True)
    else:
        report["failures"].append("live checks not requested")
    live_checks = (
        list(report["live"].get("oracles", {}))
        + list(report["live"].get("harmless_tmp_systemd_analyze", {}))
        + [f"image:{k}" for k in report["live"].get("image", {})]
    )
    failed_live = [f for f in report["failures"] if not f.startswith("static:")]
    report["summary"] = {
        "families": len(registry),
        "tracks": len(by_track),
        "static_checks": len(static),
        "static_failures": len(static_failures),
        "live_checks": len(live_checks),
        "harbor_checks": len(report["harbor"]),
        "failed_live_or_harbor": len(failed_live),
        "passed": bool(args.live and not report["failures"]),
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
