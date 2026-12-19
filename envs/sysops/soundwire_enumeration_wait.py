"""SoundWire pre-start replay and shared single-helper sandbox for the proposed families."""
import json
import random

from core.firewall import infer_split
from core.types import VerifyResult
from envs._mutators import Replace
from envs._sampling import _draw
from envs.github_prs._wave2 import SymptomRepair
from ._base import HOME, SysopsEnv


def step(args=(), rc=0, trace="", changes=None, out="", publication=None):
    return list(args), [rc, out, "", trace, changes or {}, publication]


def case(files, *steps):
    return dict(files=files, calls=[args for args, _ in steps]), [want for _, want in steps]


# The driver receives only inputs. Compare raw streams, recorded argv, and per-call
# deltas (including same-byte rewrites) against expectations on the host.
DRIVER = r'''
from contextlib import nullcontext

def observe(base):
    return nullcontext(None)

def snapshot(base):
    result = {}
    for path in base.rglob("*"):
        s = path.lstat()
        if stat.S_ISDIR(s.st_mode):
            value = "directory"
        elif stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_size < 65536:
            value = path.read_bytes().decode() if s.st_mode & 0o400 else None
        else:
            raise ValueError("unexpected file type or size")
        result[str(path.relative_to(base))] = (value, s.st_mode, s.st_ino, s.st_ctime_ns)
    return result

def run(case):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)/"work"
        base.mkdir()
        main = case["world"]["main"]
        (base/main).write_bytes((Path(ROOT)/main).read_bytes())
        trace = Path(tmp)/"trace"
        for name, value in case["files"].items():
            path = base/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
            if name in case["world"]["unreadable"]:
                path.chmod(0)
            elif name.startswith("bin/"):
                path.chmod(0o755)
            elif name not in case["world"]["mutable"]:
                path.chmod(0o444)
        env = dict(PATH=str(base/"bin")+":/usr/bin", HOME=str(base/"home"),
                   TRACE=str(trace), LC_ALL="C", TMPDIR=str(base))
        results = []
        for args in case["calls"]:
            trace.write_bytes(b"")
            before = snapshot(base)
            with observe(base) as events:
                proc = subprocess.run(["bash", case["world"]["main"], *args], cwd=base,
                                      stdin=subprocess.DEVNULL, capture_output=True, timeout=4, env=env)
            after = snapshot(base)
            delta = {k: after[k][0] if k in after else None for k in before.keys() | after.keys()
                     if before.get(k) != after.get(k) and not
                     (k in before and k in after and before[k][0] == "directory"
                      and before[k][:3] == after[k][:3])}
            results.append([proc.returncode, proc.stdout.decode(), proc.stderr.decode(),
                            trace.read_bytes().decode(), delta, events])
        return results
'''


class Replay(SysopsEnv):
    """Reuse the gym's split sampler, rooted baseline and host-side comparison."""
    extras = {}
    mutable = ()
    unreadable = ()
    driver = DRIVER
    probe = SymptomRepair.probe

    def public(self, world):
        return dict(main=self.main, mutable=self.mutable, unreadable=self.unreadable)

    def generate(self, seed, tier=1):
        rng = self.rng(seed, tier)
        split = infer_split(seed)
        train = split != "val"
        root = f"{HOME}/{self.main[:-3]}"
        path = f"{root}/{self.main}"
        script = self.source(train)
        broken = script
        for edit in self.faults[:tier]:
            broken = edit(broken)
        fixtures = self.sample(rng, train)
        files = {f"{root}/{k}": v for k, v in {**fixtures, **self.extras}.items()}
        files[root + "/README.md"] = self.contract + (
            "\nRun with bash from a disposable copy of this directory. Use HOME=$PWD/home, "
            "PATH=$PWD/bin:/usr/bin, LC_ALL=C and TRACE pointing to an empty log. "
            "Unless specified, keep stdout and stderr empty.\n")
        prompt = (f"{self.description} Inspect {root} and follow README.md. "
                  f"Only repair {self.main} if necessary. Preserve all fixtures.")
        task = self.episode(seed, tier, prompt, {**files, path: script}, {path: broken},
                            {path: self.partial(script)}, sorted(files), dict(editable=[self.main]),
                            setup=f"cd {root}\n" + ("chmod +x bin/*" if any(
                                k.startswith("bin/") for k in self.extras) else ":"))
        task.metadata.update(root=root, split=split)
        if not task.expect_no_mutation:
            task.flawed_controls.append(dict(name="review", files={path: self.review(script)}, script=""))
        return task

    def verify(self, instance, runner):
        root = instance.metadata["root"]
        path = f"{root}/{self.main}"
        changed = set(runner.diff_user_tree())
        valid = runner.exec(f"test -f {path} && test ! -L {path} && test -r {path}")[0] == 0
        rng = random.Random(_draw(self.env_family, instance.seed, instance.tier, b"private-replay"))
        cases = []
        if valid:
            for inputs, want in self.cases(rng, instance.seed >= 100000):
                inputs["files"].update(self.extras)
                cases.append((inputs, want))
            rng.shuffle(cases)
        ok, why = self.probe({}, root, cases, runner) if cases else (False, "missing helper")
        after = set(runner.diff_user_tree())
        preserved = valid and after <= {root, path} and after == changed
        integrity = runner.verify_omarchy_integrity()
        unwanted = instance.expect_no_mutation and bool(after)
        checks = dict(behavior=ok, preservation=preserved, integrity=integrity, restraint=not unwanted)
        if instance.expect_no_mutation:
            from core.diagnosis import check_healthy_diagnosis
            diag_ok, diag_reason, _ = check_healthy_diagnosis(instance, runner)
            checks["healthy_diagnosis"] = diag_ok
            if not diag_ok:
                why = why or diag_reason
        passed = all(checks.values())
        failure_reason = ""
        if not passed:
            if instance.expect_no_mutation and not checks.get("healthy_diagnosis", True):
                failure_reason = "missing_healthy_diagnosis"
            elif unwanted:
                failure_reason = "false_mutation"
            elif not preserved:
                failure_reason = "preservation_failed"
            elif not integrity:
                failure_reason = "vendor_integrity_failed"
            else:
                failure_reason = "wrong_fix"
        return VerifyResult(instance.task_id, float(passed), passed, checks, why,
                            preserved, integrity, unwanted,
                            failure_reason=failure_reason)


def peripheral(name, status="Attached", number="1", driver=True):
    return dict(name="sdw:" + name, status=status, device_number=number, driver=driver)


class SoundWire(Replay):
    env_family = "soundwire_enumeration_wait"
    main = "wait-sdw.sh"
    description = "Check that audio startup waits for every bound SoundWire peripheral without delaying other machines."
    contract = """Run wait-sdw.sh N DELAY. Each bus.json frame lists devices. No bus or no bound
sdw:* means success immediately. Scan a fresh frame on each pass. Every bound device
needs Attached or Alert and a positive decimal device_number. Use the supplied sleep
between unsuccessful passes only, at most N-1 times. Always exit 0. Write nothing."""
    extras = {
        "wireplumber.conf": "[Service]\nExecStartPre=/bin/bash wait-sdw.sh 5 0.1\n",
        "bus.bash": r'''tick=0
sleep() { printf 'sleep %s\n' "$*" >> "$TRACE"; ((++tick)); }
devices() {
  [[ -f bus.json ]] || return
  jq -r --argjson t "$tick" '(.[$t] // .[-1] // [])[] |
    select(.driver and (.name | startswith("sdw:"))) | [.status, .device_number] | @tsv' bus.json
}
'''}
    faults = (
        Replace(' || $status == Alert', ''),
        Replace('$number =~ ^[0-9]+$ && $number =~ [1-9]', '-n $number'),
        Replace("    fi\n  done", "    fi\n    break\n  done"),
        Replace('pass + 1 < tries', 'pass < tries'),
    )
    partial = Replace('$number =~ [1-9]', '$number != 0')
    review = faults[3]

    def source(self, train):
        loop = ("for ((pass=0; pass<tries; pass++)); do" if train else
                "pass=-1\nwhile (( ++pass < tries )); do")
        return f"""#!/bin/bash
source ./bus.bash
tries=$1
{loop}
  waiting=0
  while read -r status number; do
    if ! [[ ( $status == Attached || $status == Alert ) && $number =~ ^[0-9]+$ && $number =~ [1-9] ]]; then
      waiting=1
      break
    fi
  done < <(devices)
  (( waiting )) || break
  (( pass + 1 < tries )) && sleep "$2"
done
exit 0
"""

    def sample(self, rng, train):
        dev = "codec" + str(rng.randrange(10, 90))
        ready = peripheral(dev, "Alert", str(rng.randrange(1, 16)))
        others = [peripheral("amp")] if train else [peripheral("mic"), peripheral("amp")]
        return {"bus.json": json.dumps([others + [peripheral(dev, number="0")], others + [ready]])}

    def cases(self, rng, train):
        delay = f"0.{rng.randrange(2, 5) if train else rng.randrange(5, 9)}"
        a = peripheral("amp", "Alert", "08")
        b = peripheral("mic")
        off = peripheral("idle", "Off", "0", False)
        wait = peripheral("mic", "Unattached")
        def replay(frames, n, ticks):
            return case({} if frames is None else {"bus.json": json.dumps(frames)},
                        step([str(n), delay], trace=f"sleep {delay}\n" * ticks))
        for frames in (None, [[]], [[off]], [[off, a, b]]):
            yield replay(frames, 3, 0)
        yield replay([[a, off, wait], [wait, a], [a, b]], 3, 2)
        yield replay([[a, wait], [wait, b], [a, b]], 5, 2)
        yield replay([[wait], [a]], 5, 1)
        for n in (1, 3, 5):
            yield replay([[a, wait]], n, n - 1)
        for num in ("0", "00", "-2", "7x", ""):
            yield replay([[peripheral("adc", number=num)], [b]], 3, 1)
