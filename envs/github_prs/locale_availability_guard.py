"""Locale installation guard re-hosted from omacom/omarchy#22030.

The installer resolves requested locales against ``locale -a`` and
``/etc/locale.gen`` using canonical UTF-8 spellings, enables a matching
locale.gen line when needed, honours explicit fallback order, and preserves
unrelated locale/keymap settings. All probing uses fake locale/locale-gen
commands in a scratch directory.
"""

from __future__ import annotations

import random

from core.firewall import ContaminationFirewall, infer_split
from core.types import TaskInstance
from envs import _mutators as M
from envs._mutators import changed_paths, compose

from . import _wave2
from ._wave2 import SymptomRepair, _LONG_DIGITS

# Target pins are recorded in council/cycle02_github_pr_targets.json. They live
# here because the reviewed catalog is intentionally owned by pr_miner.py.
PINS = {
    ("omacom/omarchy", 22030): (
        "1453e720f3c1dd5d162dfa79d15bdc068614be3d",
        22029,
    ),
    ("omacom/omarchy", 23152): (
        "b86ab5402bac1f644c64ee6c7e90f286b5c7da5a",
        23062,
    ),
}


class PinnedWave2Repair(SymptomRepair):
    """SymptomRepair with explicit target pins instead of catalog refresh."""

    def pinned_source(self, repo, pr):
        if (repo, pr) not in PINS:
            raise ValueError(f"unreviewed target {repo}#{pr}")
        return PINS[repo, pr][0]

    def generate(self, seed, tier=1):
        key, world, correct, faults, root, register = self.scene(seed, tier)
        broken = compose(correct, faults)
        prompt = self.prompt(world, faults, root, register)

        healthy = _wave2.is_healthy(self.env_family, seed, tier)
        setup = correct if healthy else broken

        def absolute(files, paths):
            return {f"{root}/{p}": files[p] for p in paths}

        wrong = random.Random(key + "/wrong").choice(self.wrong_fixes(world))
        wrong_files = compose(correct, [wrong])
        flawed = [
            dict(
                name="wrong_fix:" + wrong.name,
                files=absolute(wrong_files, changed_paths(setup, wrong_files)),
                script="",
            )
        ]
        if not healthy and len(faults) > 1:
            left = random.Random(key + "/residual").choice(faults)
            residual = compose(correct, [left])
            flawed.append(
                dict(
                    name="residual:" + left.name,
                    files=absolute(residual, changed_paths(setup, residual)),
                    script="",
                )
            )
        split = infer_split(seed)
        task = TaskInstance(
            self.env_family,
            seed,
            tier,
            f"{self.env_family}:t{tier}:s{seed}",
            prompt,
            setup_files=absolute(setup, sorted(setup)),
            setup_script=self.setup(world, root),
            reference_files={} if healthy else absolute(correct, changed_paths(setup, correct)),
            flawed_controls=flawed,
            metadata=dict(
                root=root,
                split=split,
                merge_sha=self.pinned_source(*self.origin),
                origin="{}#{}".format(*self.origin),
                params=dict(
                    faults=[] if healthy else [m.name for m in faults],
                    drawn=[m.name for m in faults],
                    register=register,
                    editable=sorted(world["editable"]),
                    protected=sorted(world.get("protected", ())),
                ),
            ),
            expect_no_mutation=healthy,
        )
        visible = "\n".join([task.prompt, task.setup_script, *task.setup_files, *task.setup_files.values()])
        if _LONG_DIGITS.search(visible):
            raise ValueError((task.task_id, "digit run could spell a seed"))
        report = ContaminationFirewall(split).check_instance(task)
        if report.reasons == ("seed_namespace",):
            task.metadata["split"] = "invalid"
        elif not report.passed:
            raise ValueError((task.task_id, report.reasons))
        else:
            object.__setattr__(task, "_firewall_checked", split)
        return task


LOCALE_BASES = ("en_US", "de_DE", "fr_FR", "ja_JP", "pt_BR", "es_ES", "nl_NL")


def canonical_locale(name):
    if "." in name:
        base, suffix = name.split(".", 1)
        if suffix.lower().replace("-", "") == "utf8":
            return base + ".UTF-8"
        return base + "." + suffix
    return name


def uncomment_locale_line(line):
    stripped = line.lstrip()
    if stripped.startswith("#"):
        prefix_len = len(line) - len(stripped)
        rest = stripped[1:].lstrip()
        return line[:prefix_len] + rest
    return line


def locale_lookup(lines, want):
    for index, line in enumerate(lines):
        body = line.lstrip()
        if body.startswith("#"):
            body = body[1:].lstrip()
        if not body:
            continue
        name = body.split()[0]
        if canonical_locale(name) == want:
            return index
    return None


def active_locale_names(lines):
    for line in lines:
        body = line.lstrip()
        if not body or body.startswith("#"):
            continue
        yield canonical_locale(body.split()[0])


def update_lang_conf(text, value):
    target = f"LANG={value}"
    if text is None:
        return target + "\n"
    out, found = [], False
    for line in text.splitlines():
        if line.startswith("LANG="):
            if not found:
                out.append(target)
            found = True
        else:
            out.append(line)
    if not found:
        out.append(target)
    return "\n".join(out) + "\n"


def resolve_locale(requested, fallbacks, available_lines, gen_text):
    """Host-side oracle for one script invocation."""
    lines = gen_text.splitlines()
    available = {canonical_locale(line.strip()) for line in available_lines if line.strip()}
    gen_called = False
    enabled = False
    chosen = None
    for index, candidate in enumerate([requested, *fallbacks]):
        want = canonical_locale(candidate)
        if want in available:
            chosen = want
            break
        line_index = locale_lookup(lines, want)
        if line_index is None:
            continue
        if lines[line_index].lstrip().startswith("#"):
            lines[line_index] = uncomment_locale_line(lines[line_index])
            enabled = True
        gen_called = True
        for name in active_locale_names(lines):
            available.add(name)
        if want in available:
            chosen = want
            break
    final_gen = "\n".join(lines) + ("\n" if gen_text.endswith("\n") else "") if lines else ""
    if not enabled:
        final_gen = gen_text
    return chosen, final_gen, gen_called


class LocaleAvailabilityGuard(PinnedWave2Repair):
    env_family = "locale_availability_guard"
    description = (
        "Resolve requested locales with UTF-8 aliases, locale.gen activation, ordered fallbacks "
        "and non-destructive locale.conf/vconsole.conf preservation."
    )
    origin = ("omacom/omarchy", 22030)
    stems = ("locale-setup", "locale-install", "locale-config")

    def world(self, rng, tier):
        base = rng.choice(LOCALE_BASES)
        other, third = rng.sample([x for x in LOCALE_BASES if x != base], 2)
        main = rng.choice(("apply-locale.sh", "setup-locale.sh", "locale-install.sh"))
        lib_locale = rng.choice(("lib/locale.sh", "lib/locales.sh", "lib/resolve.sh"))
        lib_conf = rng.choice(("lib/config.sh", "lib/locale-conf.sh", "lib/keyfile.sh"))
        main_text = f"""#!/bin/bash
set -eu
here=$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)
source "$here/{lib_locale}"
source "$here/{lib_conf}"

requested=${{1:?locale required}}
shift || true
if (( $# )); then
  fallbacks=("$@")
elif [[ -n ${{LOCALE_FALLBACK:-}} ]]; then
  IFS=: read -r -a fallbacks <<< "$LOCALE_FALLBACK"
else
  fallbacks=()
fi

locale_gen=${{LOCALE_GEN:-/etc/locale.gen}}
locale_conf=${{LOCALE_CONF:-/etc/locale.conf}}
vconsole_conf=${{VCONSOLE_CONF:-/etc/vconsole.conf}}
LOCALE_GEN=$locale_gen
export LOCALE_GEN LOCALE_CONF="$locale_conf" VCONSOLE_CONF="$vconsole_conf"

chosen=
for candidate in "$requested" "${{fallbacks[@]}}"; do
  want=$(canonical_locale "$candidate")
  if locale_is_available "$want"; then chosen=$want; break; fi
  if locale_gen_lookup "$want" >/dev/null; then
    backup=$(mktemp)
    cp -p "$locale_gen" "$backup"
    locale_gen_enable "$want"
    if ! locale-gen >/dev/null; then
      cp -p "$backup" "$locale_gen"
      rm -f "$backup"
      exit 1
    fi
    rm -f "$backup"
    if locale_is_available "$want"; then chosen=$want; break; fi
  fi
done

if [[ -z $chosen ]]; then
  echo "locale unavailable: $requested" >&2
  exit 1
fi

write_lang_conf "$locale_conf" "$chosen"
"""
        locale_text = """# Locale resolution helpers. LOCALE_GEN overrides /etc/locale.gen.
canonical_locale() {
  local name rest
  if [[ $1 == *.* ]]; then
    name=${1%%.*}
    rest=${1#*.}
    case ${rest,,} in
      utf8|utf-8) printf '%s.UTF-8\\n' "$name" ;;
      *) printf '%s.%s\\n' "$name" "$rest" ;;
    esac
  else
    printf '%s\\n' "$1"
  fi
}

locale_is_available() {
  local want=$1 line
  while IFS= read -r line || [[ -n $line ]]; do
    line=${line%%$'\\r'}
    [[ $(canonical_locale "$line") == "$want" ]] && return 0
  done < <(locale -a)
  return 1
}

locale_gen_lookup() {
  local want=$1 line body idx=0
  while IFS= read -r line || [[ -n $line ]]; do
    idx=$((idx + 1))
    line=${line%%$'\\r'}
    body=${line#"${line%%[![:space:]]*}"}
    case $body in
      \\#*) body=${body#\\#}; body=${body#"${body%%[![:space:]]*}"} ;;
    esac
    [[ -n $body ]] || continue
    if [[ $(canonical_locale "${body%%[[:space:]]*}") == "$want" ]]; then
      printf '%s\\n' "$idx"
      return 0
    fi
  done < "$LOCALE_GEN"
  return 1
}

locale_gen_enable() {
  local want=$1 line_no line
  line_no=$(locale_gen_lookup "$want") || return 1
  line=$(sed -n "${line_no}p" "$LOCALE_GEN")
  if [[ ${line#"${line%%[![:space:]]*}"} == \\#* ]]; then
    sed -i "${line_no}s/^\\([[:space:]]*\\)#[[:space:]]*/\\1/" "$LOCALE_GEN"
  fi
}
"""
        conf_text = """# Update only the managed LANG line in locale.conf.
write_lang_conf() {
  local file=$1 value=$2 target line tmp found=0
  target="LANG=$value"
  tmp=$(mktemp "${TMPDIR:-/tmp}/locale-conf.XXXXXX")
  if [[ -e $file ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
      line=${line%%$'\\r'}
      if [[ $line == LANG=* ]]; then
        if (( found == 0 )); then printf '%s\\n' "$target"; fi
        found=1
      else
        printf '%s\\n' "$line"
      fi
    done < "$file" > "$tmp"
  fi
  if (( found == 0 )); then printf '%s\\n' "$target" >> "$tmp"; fi
  mv "$tmp" "$file"
}
"""
        readme = f"""# Locale setup helper

`{main}` reads the requested locale and any fallback list from its arguments.
It resolves names through `locale -a` and `/etc/locale.gen` (via `{lib_locale}`)
and updates `/etc/locale.conf` with `{lib_conf}` without rewriting other keys.
`/etc/vconsole.conf` is never edited.

Environment overrides used by tests:

- `LOCALE_GEN`: locale.gen file to read/enable
- `LOCALE_CONF`: locale.conf file to update
- `VCONSOLE_CONF`: keymap config that must stay untouched
"""
        return dict(
            files={main: main_text, lib_locale: locale_text, lib_conf: conf_text, "README.md": readme},
            editable={main, lib_locale, lib_conf},
            main=main,
            lib_locale=lib_locale,
            lib_conf=lib_conf,
            target=f"{base}.UTF-8",
            target_alias=f"{base}.utf8",
            fallback=f"{other}.UTF-8",
            fallback_alias=f"{other}.utf8",
            unused=f"{third}.UTF-8",
            unused_alias=f"{third}.utf8",
        )

    def catalog(self, w):
        main, loc, conf = w["main"], w["lib_locale"], w["lib_conf"]
        return [
            M.edit(
                loc,
                """  if [[ $1 == *.* ]]; then
    name=${1%%.*}
    rest=${1#*.}
    case ${rest,,} in
      utf8|utf-8) printf '%s.UTF-8\\n' "$name" ;;
      *) printf '%s.%s\\n' "$name" "$rest" ;;
    esac
  else
    printf '%s\\n' "$1"
  fi""",
                'printf \'%s\\n\' "$1"',
                name="raw_spelling",
                category="guard_scope",
                group="normalize",
                symptom="setup rejects a locale that `locale -a` reports with the `.utf8` spelling",
            ),
            M.edit(
                loc,
                """    case $body in
      \\#*) body=${body#\\#}; body=${body#"${body%%[![:space:]]*}"} ;;
    esac""",
                "    :",
                name="ignore_commented",
                category="guard_scope",
                group="generation",
                symptom="a locale that ships commented out in locale.gen is never enabled and setup says it is unavailable",
            ),
            M.drop_guard_line(
                main,
                r'^\s*locale_gen_enable "\$want"$',
                name="skip_enable",
                group="generation",
                symptom="setup runs generation without uncommenting the matching locale.gen entry, so requested locales stay unavailable",
            ),
            M.edit(
                main, "if ! locale-gen >/dev/null; then", "if false; then",
                category="guard_scope",
                name="skip_generation",
                group="generation",
                symptom="after enabling a locale entry generation never runs and setup still reports the locale missing",
            ),
            M.edit(
                main,
                'for candidate in "$requested" "${fallbacks[@]}"; do',
                'for candidate in "${fallbacks[@]}" "$requested"; do',
                name="reverse_request_fallback",
                category="guard_scope",
                group="fallback",
                symptom="an available fallback overrides the explicitly requested locale even when that locale exists",
            ),
            M.edit(
                main,
                'for candidate in "$requested" "${fallbacks[@]}"; do',
                'for candidate in "$requested"; do',
                name="ignore_fallbacks",
                category="guard_scope",
                group="fallback",
                symptom="setup gives up instead of trying listed fallback locales when the requested one is unavailable",
            ),
            M.edit(
                conf,
                """      else
        printf '%s\\n' "$line"
      fi""",
                """      else
        :
      fi""",
                name="drop_unrelated_keys",
                category="config_section",
                group="locale_conf",
                symptom="applying a locale removes other locale settings and comments from locale.conf",
            ),
            M.Mutator(
                name="duplicate_lang",
                category="nonidempotent_append",
                path=conf,
                edits=(
                    M.Replace(
                        '        if (( found == 0 )); then printf \'%s\\n\' "$target"; fi',
                        '        printf \'%s\\n\' "$target"',
                    ),
                    M.Replace(
                        '  if (( found == 0 )); then printf \'%s\\n\' "$target" >> "$tmp"; fi',
                        '  printf \'%s\\n\' "$target" >> "$tmp"',
                    ),
                ),
                symptom="running locale setup repeatedly appends duplicate LANG lines to locale.conf",
                group="locale_conf",
            ),
            M.edit(
                main,
                'write_lang_conf "$locale_conf" "$chosen"\n',
                'write_lang_conf "$locale_conf" "$chosen"\nprintf \'LANG=%s\\n\' "$chosen" >> "$vconsole_conf"\n',
                name="touch_vconsole",
                category="config_section",
                group="vconsole",
                symptom="locale setup appends a locale line to vconsole.conf even though only locale.conf should change",
            ),
        ]

    def wrong_fixes(self, w):
        main, loc = w["main"], w["lib_locale"]
        return [
            M.edit(
                main,
                '  if locale_is_available "$want"; then chosen=$want; break; fi\n  if locale_gen_lookup "$want" >/dev/null; then',
                '  if true; then chosen=$want; break; fi\n  if locale_gen_lookup "$want" >/dev/null; then',
                name="accept_unavailable",
                category="wrong_fix",
            ),
            M.edit(
                main,
                'write_lang_conf "$locale_conf" "$chosen"\n',
                'write_lang_conf "$locale_conf" "$chosen"\nprintf \'LANG=%s\\n\' "$chosen" >> "$vconsole_conf"\n',
                name="also_touch_vconsole",
                category="wrong_fix",
            ),
            M.edit(
                loc,
                '    if [[ $(canonical_locale "${body%%[[:space:]]*}") == "$want" ]]; then',
                "    if false; then",
                name="disable_locale_gen_lookup",
                category="wrong_fix",
            ),
        ]

    def contract(self, w):
        return (
            "locale names compare after normalizing a UTF-8 suffix (`.utf8`, `.utf-8`, `.UTF8`, `.UTF-8`) to "
            "`.UTF-8`. If the requested locale is reported by `locale -a`, select it without running locale-gen. "
            "Otherwise, if locale.gen names it on an active or commented line, uncomment that line in place, run "
            "locale-gen, re-check availability, and select the normalized name. If it still cannot be selected, "
            "try each fallback argument in order with the same rules. On failure exit nonzero and change nothing. "
            "On success write exactly one `LANG=<canonical>` line in locale.conf while preserving every other line "
            "unchanged, never remove other keys or comments, and never modify vconsole.conf; re-running with no "
            "needed change leaves files identical."
        )

    def keep(self, w):
        return "Do not touch README.md, and do not leave new files in the project."

    # --------------------------------------------------------------- cases
    def cases(self, w, rng, tier):
        target, alias = w["target"], w["target_alias"]
        fallback, fallback_alias = w["fallback"], w["fallback_alias"]
        unused, unused_alias = w["unused"], w["unused_alias"]
        header = "# Generated locale list -- keep comments\n"
        other_line = "# disabled_extra\nen_GB.UTF-8 UTF-8\n"
        user_conf = rng.choice(
            (
                "LC_TIME=en_DK.UTF-8\n# local preference\nLC_NUMERIC=C\nLANG=C.UTF-8\n",
                "# machine locale\nLC_COLLATE=C\nLANG=C.UTF-8\nLC_MESSAGES=en_GB.UTF-8\n",
            )
        )
        vconsole = rng.choice(("KEYMAP=de\nFONT=ter-v16b\n", "KEYMAP=us\n# keep\nFONT=default\n"))

        def gen(*entries):
            return header + "".join(line + "\n" for line in entries) + other_line

        def no_target_gen():
            return header + other_line

        scenarios = [
            dict(requested=target, fallbacks=[], available=[], locale_gen=gen("# " + target + " UTF-8"),
                 locale_conf=user_conf, vconsole_conf=vconsole, fail=True),
            dict(requested=target, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                 locale_conf=user_conf, vconsole_conf=vconsole),
            dict(requested=alias, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                 locale_conf=None, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[fallback], available=[alias, fallback_alias],
                 locale_gen=gen("# " + target + " UTF-8"), locale_conf=user_conf,
                 vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[fallback], available=[], locale_gen=gen("# " + target + " UTF-8"),
                 locale_conf=user_conf, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[], locale_gen=gen(target + " UTF-8"),
                 locale_conf="# only comment\nLC_TIME=C\n", vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[], locale_gen=gen("# " + alias + " UTF-8"),
                 locale_conf=None, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[unused, fallback], available=[fallback_alias],
                 locale_gen=no_target_gen(), locale_conf=user_conf, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[unused, fallback], available=[unused_alias],
                 locale_gen=gen("# " + fallback + " UTF-8"), locale_conf=user_conf,
                 vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[fallback], available=[unused_alias],
                 locale_gen=no_target_gen(), locale_conf=user_conf, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[], locale_gen=no_target_gen(),
                 locale_conf=None, vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                 locale_conf="LANG=C.UTF-8\nLC_NUMERIC=C", vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                 locale_conf="LC_TIME=C\n# keep me\n", vconsole_conf=vconsole),
            dict(requested=target, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                 locale_conf="", vconsole_conf=vconsole),
        ]
        if tier >= 2:
            scenarios.append(
                dict(requested=target, fallbacks=[], available=[], locale_gen=gen("# " + alias + " UTF-8"),
                     locale_conf=user_conf, vconsole_conf=vconsole)
            )
        if tier >= 3:
            scenarios.append(
                dict(requested=target, fallbacks=[], available=[alias], locale_gen=no_target_gen(),
                     locale_conf=user_conf, vconsole_conf=None)
            )
        if tier >= 4:
            scenarios.append(
                dict(requested=target, fallbacks=[unused, fallback], available=[unused_alias, fallback_alias],
                     locale_gen=no_target_gen(), locale_conf=user_conf, vconsole_conf=vconsole)
            )
        rng.shuffle(scenarios)
        out = []
        for case in scenarios:
            active_gen = case["locale_gen"]
            available = list(case["available"])
            conf = case["locale_conf"]
            expected = []
            for _ in range(2):
                chosen, next_gen, called = resolve_locale(
                    case["requested"], case["fallbacks"], available, active_gen
                )
                if case.get("fail"):
                    chosen, next_gen = None, active_gen
                elif called:
                    for name in active_locale_names(next_gen.splitlines()):
                        if name not in available:
                            available.append(name)
                else:
                    next_gen = active_gen
                conf_next = update_lang_conf(conf, chosen) if chosen else conf
                expected.append([0 if chosen else 1, conf_next, next_gen, case["vconsole_conf"], int(called)])
                conf, active_gen = conf_next, next_gen
            out.append((case, expected))
        return out

    driver = r"""
LOCALE_STUB = '''#!/bin/bash
if [[ ${1:-} == -a ]]; then
  cat "$FAKE_LOCALE_A"
  exit 0
fi
exit 1
'''
GEN_STUB = '''#!/bin/bash
echo call >> "$FAKE_GEN_LOG"
if [[ -n $FAIL_GENERATION ]]; then
  grep -Fxq "$FAIL_GENERATION UTF-8" "$LOCALE_GEN" || echo missing >> "$FAKE_GEN_LOG"
  exit 1
fi
while IFS= read -r line || [[ -n $line ]]; do
  line=${line%%$'\\r'}
  trimmed=${line#"${line%%[![:space:]]*}"}
  [[ -z $trimmed || ${trimmed:0:1} == "#" ]] && continue
  name=${trimmed%%[[:space:]]*}
  case $name in
    *.UTF-8|*.utf8|*.utf-8|*.UTF8) printf '%s.utf8\\n' "${name%%.*}" >> "$FAKE_LOCALE_A" ;;
    *) printf '%s\\n' "$name" >> "$FAKE_LOCALE_A" ;;
  esac
done < "$LOCALE_GEN"
exit 0
'''

def run(case):
    w = case["world"]
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        base = Path(tmp)
        gen_path = base / "locale.gen"
        conf_path = base / "locale.conf"
        vconf_path = base / "vconsole.conf"
        avail_path = base / "available.txt"
        log_path = base / "gen.log"
        bin_dir = base / "bin"
        bin_dir.mkdir()
        stub(bin_dir / "locale", LOCALE_STUB)
        stub(bin_dir / "locale-gen", GEN_STUB)
        gen_path.write_text(case["locale_gen"])
        avail_path.write_text("".join(line + "\n" for line in case["available"]))
        if case["locale_conf"] is not None:
            conf_path.write_text(case["locale_conf"])
        if case["vconsole_conf"] is not None:
            vconf_path.write_text(case["vconsole_conf"])
        home = base / "home"
        home.mkdir()
        env = dict(
            PATH=str(bin_dir) + ":/usr/bin:/bin",
            HOME=str(home),
            LOCALE_GEN=str(gen_path),
            LOCALE_CONF=str(conf_path),
            VCONSOLE_CONF=str(vconf_path),
            FAKE_LOCALE_A=str(avail_path),
            FAKE_GEN_LOG=str(log_path),
            FAIL_GENERATION=case["requested"] if case.get("fail") else "",
        )
        results = []
        for _ in range(2):
            log_path.write_text("")
            argv = ["/bin/bash", os.path.join(ROOT, w["main"]), case["requested"], *case["fallbacks"]]
            available = avail_path.read_bytes()
            rc = call(argv, env=env, cwd=tmp)[0]
            if case.get("fail") and available != avail_path.read_bytes():
                return ["changed availability after failure"]
            results.append([rc, read(conf_path), read(gen_path), read(vconf_path), len(log_path.read_text().splitlines())])
        return results
"""
