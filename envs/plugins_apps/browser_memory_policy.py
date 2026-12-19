"""Memory policy planner and single-file replay support shared by this wave."""

from core.firewall import infer_split
from envs._sampling import is_healthy, opaque_tag
from ._common import CONFIG, Family, rng

# Family protects home and vendor state. Check private copies after each invocation too.
_REPLAY = r"""
def inventory():
    return {work: work.stat(), **{p: p.lstat() for p in work.rglob("*")}}

def run(*argv, cwd=project, status=0, stdout=b"", stderr=b"", outputs=(), extra=None):
    before = inventory()
    env = dict(os.environ, HOME=str(project), PATH="/usr/bin")
    env.update(extra or {})
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=4)
    assert result.returncode == status, (argv, result.returncode, result.stderr[-400:])
    if stdout is not None:
        assert result.stdout == stdout, (argv, result.stdout, stdout)
    if stderr is not None:
        assert result.stderr == stderr, (argv, result.stderr)
    after = inventory()
    parents = {p.parent for p in outputs}
    for path in (before.keys() | after.keys()) - set(outputs):
        a, b = before[path], after[path]
        assert (a.st_mode, a.st_ino) == (b.st_mode, b.st_ino), path
        assert path in parents or a.st_ctime_ns == b.st_ctime_ns, path
    return result.stdout

def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
"""


class ReplayFamily(Family):
    """Cumulative defects with separate implementations reserved for validation."""

    @property
    def probe(self):
        return _REPLAY + self.cases

    def generate(self, seed, tier=1):
        rand = rng(self.env_family, seed, tier)
        tag = opaque_tag(self.env_family, seed, tier)
        dev = seed < 100000
        split = infer_split(seed)
        healthy = is_healthy(self.env_family, seed, tier)
        good = self.implementation(dev)

        def inject(changes):
            text = good
            for old, new in changes:
                assert old in text, (self.env_family, old)
                text = text.replace(old, new)
            return text

        files = self.fixtures(rand, tag, dev)
        files[self.target] = good if healthy else inject(self.faults(dev)[:tier])
        root = CONFIG + "/" + self.target.split(".")[0]
        task = self.episode(
            seed,
            tier,
            root,
            self.description + " Edit only " + self.target + ". " + self.contract,
            files,
            {self.target: good},
            {self.target: inject([self.partial])},
            {"tag": tag},
            no_write=healthy,
        )
        task.metadata["split"] = split
        if not healthy:
            for name, change in self.negatives.items():
                task.flawed_controls.append(
                    dict(name=name, script="", files={root + "/" + self.target: inject([change])})
                )
        return task


class BrowserMemoryPolicy(ReplayFamily):
    env_family = "browser_memory_policy"
    target = "plan-memory.sh"
    description = (
        "Check provisioning of the managed browser memory preset on installed systems and image builds."
    )
    contract = (
        "Run bash plan-memory.sh here. Print exactly INSTALL or REMOVE with newline, no stderr, exit 0. "
        "Install only when no filesystem entry named image/target exists (neither file, directory, nor "
        "symlink) and the first MemTotal: field in meminfo is a decimal "
        "integer from 1 through 9437184 KiB inclusive. Missing or invalid input means remove. "
        "The provisioner handles managed/omarchy-low-memory.json and mode 0644. Never edit policies directly."
    )

    def fixtures(self, rand, tag, dev):
        total = rand.randrange(9500, 17000) if dev else rand.randrange(3100, 9000)
        files = {
            "meminfo": f"MemTotal: {total * 1024} kB\nMemAvailable: 8192 kB\n",
            "memory-preset.json": '{"HighEfficiencyModeEnabled":true,"MemorySaverModeSavings":1}\n',
            "managed/notes.json": '{"site":"' + tag + '"}\n',
            "managed/omarchy-low-memory.json": "{}\n",
        }
        if dev:
            files["image/target"] = tag
        return files

    def implementation(self, dev):
        read = (
            """while read -r key value rest; do
    if [[ $key == MemTotal: ]]; then total=$value; break; fi
  done < meminfo"""
            if dev
            else """total=$(awk '$1 == "MemTotal:" {print $2; exit}' meminfo)"""
        )
        return (
            """total=
if [[ -f meminfo ]]; then
  """
            + read
            + r"""
fi
if [[ ! -e image/target && ! -L image/target && $total =~ ^0*([0-9]{1,7})$ ]] &&
   (( 10#${BASH_REMATCH[1]} >= 1 && 10#${BASH_REMATCH[1]} <= 9437184 )); then
  echo INSTALL
else
  echo REMOVE
fi
"""
        )

    def faults(self, dev):
        return [
            ("MemTotal:", "MemAvailable:"),
            ("<= 9437184", "< 9437184"),
            (">= 1", ">= 0"),
            (
                "if [[ ! -e image/target && ! -L image/target && ",
                "if [[ -f managed/omarchy-low-memory.json ]]; then echo INSTALL\nelif [[ ",
            ),
        ]

    partial = ("<= 9437184", "< 9437184")
    negatives = {
        "invalid_action": ("echo REMOVE", "echo KEEP"),
        "skip_malformed": (
            "fi\nif [[ ! -e",
            """fi
if [[ -f meminfo ]]; then
  total=$(awk '$1=="MemTotal:" && $2~/^[0-9]+$/ {print $2; exit}' meminfo)
fi
if [[ ! -e""",
        ),
        "ignore_marker": ("! -e image/target && ! -L image/target && ", ""),
        "retain_stale": (
            "echo REMOVE",
            "if [[ -f managed/omarchy-low-memory.json ]]; then echo INSTALL; else echo REMOVE; fi",
        ),
    }

    cases = r"""
info, marker = project/"meminfo", project/"image/target"
policy = project/"managed/omarchy-low-memory.json"
preset = (project/"memory-preset.json").read_bytes()
for total, image, install in [
        ("9437183", False, True), ("9437184", False, True), ("9437185", False, False),
        ("1", False, True), ("0", False, False), ("67108864", False, False),
        ("02048", False, True), ("-2", False, False), ("1.5", False, False),
        ("bad kB\nMemTotal: 1024", False, False), ("512 kB\nMemTotal: 99999999", False, True),
        ("2048", True, False), ("", False, False), (None, False, False)]:
    marker.unlink(missing_ok=True)
    if image:
        put(marker, params["tag"])
    info.unlink(missing_ok=True)
    if total is not None:
        put(info, "MemAvailable: 64 kB\n" + (f"MemTotal: {total} kB\n" if total else ""))
    if total in ("1", "67108864"):
        policy.unlink(missing_ok=True)
    else:
        put(policy, "stale\n")
        policy.chmod(0o600)
    for _ in range(2):
        action = run("bash", "plan-memory.sh", stdout=None)
        assert action in (b"INSTALL\n", b"REMOVE\n"), action
        assert (action == b"INSTALL\n") == install, (total, image, action)
        # run() inventories every file; the script must only print its decision
        # and never write or delete the managed policy itself.
"""
