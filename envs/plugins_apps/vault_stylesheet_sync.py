"""Obsidian stylesheet fan-out with indexed, missing and unindexed destinations."""

import json

from .browser_memory_policy import ReplayFamily

_THEME = ".obsidian/themes/Omarchy"
_MANIFEST = dict(
    name="Omarchy",
    version="1.0.0",
    minAppVersion="0.16.0",
    description="Automatically syncs with your current Omarchy system theme colors and fonts",
    author="Omarchy",
    authorUrl="https://omarchy.org",
)


class VaultStylesheetSync(ReplayFamily):
    env_family = "vault_stylesheet_sync"
    target = "sync-vaults.sh"
    description = (
        "Check that every indexed Obsidian vault gets the current stylesheet while retaining custom metadata."
    )
    contract = (
        "Edit only sync-vaults.sh; test it against temporary copies so the fixture vaults stay "
        "unchanged. With no rendered.css do nothing. For each vault-map.json vaults.*.path already "
        "containing a .obsidian directory, copy rendered.css exactly to .obsidian/themes/Omarchy/theme.css, "
        "creating theme directories as needed. Add manifest.json from packaged.json only where absent. "
        "Skip missing paths and ordinary directories. Keep other themes and unlisted vaults intact. "
        "Exit 0 silently even on repeats."
    )

    def fixtures(self, rand, tag, dev):
        new, custom = "Fresh " + tag, "Journal"
        paths = [custom, new, "Absent", "Plain"]
        if dev:
            paths.reverse()
        return {
            "vault-map.json": json.dumps({"vaults": {str(i): {"path": p} for i, p in enumerate(paths)}}),
            "packaged.json": json.dumps(_MANIFEST, indent=2) + "\n",
            "rendered.css": f"body {{ color: #{rand.randrange(1 << 24):06x} }}\n",
            new + "/.obsidian/config.json": "{}\n",
            custom + "/.obsidian/themes/Old/theme.css": "old\n",
            custom + "/" + _THEME + "/theme.css": "stale\n",
            custom + "/" + _THEME + "/manifest.json": '{ "name": "Custom" }\n',
            "Unlisted/" + _THEME + "/theme.css": "private\n",
            "Plain/note": tag,
        }

    def implementation(self, dev):
        loop = (
            ("mapfile -t paths < <(jq -r '.vaults[].path' vault-map.json)\nfor path in \"${paths[@]}\"; do")
            if dev
            else "while IFS= read -r path; do"
        )
        end = "done" if dev else "done < <(jq -r '.vaults[].path' vault-map.json)"
        return f"""set -e
[[ -f rendered.css ]] || exit 0
{loop}
  [[ -d "$path/.obsidian" ]] || continue
  theme="$path/{_THEME}"
  mkdir -p "$theme"
  [[ -f "$theme/manifest.json" ]] || cp packaged.json "$theme/manifest.json"
  cp rendered.css "$theme/theme.css"
{end}
"""

    def generate(self, seed, tier=1):
        task = super().generate(seed, tier)
        if task.expect_no_mutation:
            # A healthy restraint fixture has no rendered.css: the correct
            # script exits 0 with zero writes. Keeping rendered.css here made
            # the prompt and zero-mutation preservation contradict each other.
            for key in list(task.setup_files):
                if key.endswith("/rendered.css"):
                    task.setup_files.pop(key, None)
        return task

    def faults(self, dev):
        return [
            ('theme.css"\n', 'theme.css"\n  break\n'),
            ("  [[ -d", "  path=${path%% *}\n  [[ -d"),
            (" || continue", ' || mkdir -p "$path/.obsidian"'),
            ('[[ -f "$theme/manifest.json" ]] || ', ""),
        ]

    partial = ('"$path/.obsidian"', '"${path%% *}/.obsidian"')
    negatives = {
        "clobber_custom": ('[[ -f "$theme/manifest.json" ]] || ', ""),
        "stale_css": ("  cp rendered.css", '  [[ -f "$theme/theme.css" ]] || cp rendered.css'),
        "unindexed": (
            "[[ -f rendered.css ]]",
            "[[ -f rendered.css ]] && cp rendered.css Unlisted/.obsidian/themes/Omarchy/theme.css\n[[ -f rendered.css ]]",
        ),
        "write_without_css": ("|| exit 0", "|| { touch rendered.css; exit 0; }"),
    }

    cases = r"""
css = project/"rendered.css"
original = css.read_bytes() if css.exists() else b"body { color: #123456 }\n"
css.write_bytes(original)
css.unlink()
run("bash", "sync-vaults.sh")
fresh = project/("Fresh "+params["tag"])/".obsidian/themes/Omarchy"
old = project/"Journal/.obsidian/themes/Omarchy"
manifest = fresh/"manifest.json"
package = json.loads((project/"packaged.json").read_text())
for i, data in enumerate([original, original, b"/* revised */\r\nbody {}\n"]):
    if i != 1:
        css.write_bytes(data)
    writable = [d/"theme.css" for d in (old, fresh)]
    if not i:
        writable += [fresh.parent, fresh, manifest]
    run("bash", "sync-vaults.sh", outputs=writable)
    for d in (old, fresh):
        assert not d.parent.is_symlink() and d.parent.is_dir()
        assert not d.is_symlink() and d.is_dir()
        for name in ("theme.css", "manifest.json"):
            file = d/name
            assert file.is_file() and not file.is_symlink() and file.stat().st_nlink == 1
        assert (d/"theme.css").read_bytes() == data
    assert json.loads(manifest.read_text()) == package
"""
