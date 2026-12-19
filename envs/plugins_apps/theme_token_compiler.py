"""Generate small local Omarchy theme toolchains and test their publication sequence."""
from envs._sampling import is_healthy, opaque_tag
import colorsys

from ._common import CONFIG, Family, rng

_COMPILER = r'''import colorsys, os, re, subprocess, sys, tomllib
from pathlib import Path

root = Path(__file__).resolve().parent
name = sys.argv[1]
current = root / "current"
previous = root / "previous"
old = current.readlink() if current.is_symlink() else None
if name == "rollback":
    dest = previous.readlink()
else:
    palette = tomllib.loads((root / "palettes" / (name + ".toml")).read_text())
    dest = Path("build") / name
    (root / dest).mkdir(parents=True, exist_ok=True)
    tokens = dict(palette)
    color = palette["accent"]
    r, g, b = bytes.fromhex(color[1:])
    h, l, s = colorsys.rgb_to_hls(r/255, g/255, b/255)
    tokens["accent_rgb"] = f"rgb({r}, {g}, {b})"
    tokens["accent_rgba"] = f"rgba({r}, {g}, {b}, {palette['alpha']:.2f})"
    tokens["accent_hsl"] = f"hsl({round(h*360)}, {round(s*100)}%, {round(l*100)}%)"
    tokens["border"] = palette.get("border", palette["foreground"])
    for source in sorted((root / "themed").glob("*.tpl")):
        text = re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: tokens[m[1]], source.read_text())
        (root / dest / source.stem).write_text(text)

def switch(link, target):
    pending = link.with_suffix(".next")
    pending.symlink_to(target)
    os.replace(pending, link)

if old:
    switch(previous, old)
switch(current, dest)
subprocess.run(["bash", str(root / "reload.sh")], cwd=root, check=True)
'''


class ThemeTokenCompilerEnv(Family):
    env_family = "theme_token_compiler"
    description = "Repair palette expansion, multi-target publishing and atomic rollback."

    def generate(self, seed: int, tier: int = 1):
        r = rng(self.env_family, seed, tier)
        tag = opaque_tag(self.env_family, seed, tier)
        root = CONFIG + "/theme-tools/" + tag
        templates = {
            "terminal.toml": '[colors.primary]\nbackground = "{{ background }}"\nforeground = "{{foreground}}"\n',
            "panel.css": ".badge { color: {{ accent_rgba }}; background: {{accent_hsl}}; border-color: {{border}}; }\n",
            "editor.lua": 'return { accent = "{{ accent }}", outline = "{{ border }}", rgb = "{{accent_rgb}}" }\n',
            "status.json": '{"tint": "{{accent_rgb}}", "edge": "{{border}}", "text": "{{foreground}}"}\n',
        }
        if tier < 3:
            del templates[r.choice(["status.json", "editor.lua"])]
        files = {"themed/" + name + ".tpl": data for name, data in templates.items()}
        files["reload.sh"] = 'set -eu\ntest -d current\nreadlink current >> reload.log\n'
        files["user.conf"] = f"preferred_font = {r.choice(['Iosevka', 'JetBrainsMono', 'FiraCode'])}\n"
        palettes = {}
        for index, name in enumerate(r.sample(["aurora", "tundra", "lichen", "clay", "glacier"], 2)):
            name += "-" + f"{r.getrandbits(20):05x}"
            red, green, blue = [r.randrange(256) for _ in range(3)]
            hue, lightness, saturation = colorsys.rgb_to_hls(red/255, green/255, blue/255)
            rgb = f"{red}, {green}, {blue}"
            alpha = r.randint(11, 89)
            fg, bg = ("#fafaf5", "#15191d") if index == 0 else ("#191619", "#faf1e1")
            tokens = {"background": bg, "foreground": fg, "accent": f"#{red:02x}{green:02x}{blue:02x}"}
            if not index:
                tokens["border"] = f"#{r.randrange(1<<24):06x}"
            files[f"palettes/{name}.toml"] = "".join(f'{k} = "{v}"\n' for k,v in tokens.items()) + f"alpha = {alpha/100:.2f}\n"
            tokens.setdefault("border", fg)
            tokens.update(accent_rgb=f"rgb({rgb})", accent_rgba=f"rgba({rgb}, {alpha/100:.2f})",
                          accent_hsl=f"hsl({hue*360:.0f}, {saturation*100:.0f}%, {lightness*100:.0f}%)")
            rendered = {}
            for target, text in templates.items():
                for key, value in tokens.items():
                    text = text.replace("{{ " + key + " }}", value).replace("{{" + key + "}}", value)
                rendered[target] = text
            palettes[name] = rendered

        rollback_fault = ("switch(current, dest)", 'if name == "rollback":\n    current.unlink()\nswitch(current, dest)')
        defects = [
            ("{palette['alpha']:.2f}", "{palette['alpha']*100:.2f}"),
            ('palette.get("border", palette["foreground"])', 'palette.get("border", palette["background"])'),
            ('Path("build") / name', 'Path("build") / "cache"'),
            rollback_fault,
        ]
        if r.getrandbits(1):
            defects[2] = (r"\s*(\w+)\s*", r" (\w+) ")
        r.shuffle(defects)
        healthy = is_healthy(self.env_family, seed, tier)
        broken = _COMPILER
        if not healthy:
            for a,b in defects[:tier]:
                broken = broken.replace(a,b)
        files["compile.py"] = broken
        prompt = (
            "Inspect compile.py for compatibility with both palettes. Only edit compile.py if broken. "
            "python3 compile.py NAME must render all themed/*.tpl to build/NAME (strip .tpl), "
            "expanding {{token}} with optional inner whitespace. Preserve literal hex colors. "
            "accent_rgb is rgb(R, G, B), accent_rgba is rgba(R, G, B, A) with A in [0,1] at "
            "two decimals. accent_hsl is hsl(H, S%, L%) using Python round() (banker's ties-to-even "
            "rounding) on hue*360, saturation*100 and lightness*100. "
            "Missing border defaults to foreground. Publish current by atomic symlink replacement "
            "without gaps. Keep the prior build as previous. python3 compile.py rollback swaps them. "
            "Run reload.sh once from the project directory after every successful switch. "
            "Use relative build/NAME links. Leave source palettes, templates and user settings intact."
        )
        flawed = {"compile.py": _COMPILER.replace(*rollback_fault)}
        return self.episode(seed, tier, root, prompt, files, {"compile.py": _COMPILER},
                            flawed, palettes, no_write=healthy)

    probe = r'''
import ctypes, struct, tomllib
# Linux inotify records a rename into current even when the missing-link interval
# would be too short for polling. Reject unlink/create and moves away from current.
lib = ctypes.CDLL(None, use_errno=True)
fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
assert fd >= 0 and lib.inotify_add_watch(fd, bytes(project), 0x3c0) >= 0
a,b = params
history = []
def protected():
    return {p: p.read_bytes() for p in project.rglob("*")
            if p.is_file() and "build" not in p.parts and p.name != "reload.log"}
original = protected()
for command, active, prior in [(a,a,None),(b,b,a),("rollback",a,b)]:
    result = subprocess.run(["python3", "-B", "compile.py", command], cwd=project,
                            capture_output=True, timeout=3)
    assert result.returncode == 0, result.stderr[-400:]
    data = os.read(fd, 65536)
    events = []
    while data:
        _, mask, _, size = struct.unpack_from("iIII", data)
        if data[16:16+size].rstrip(b"\0") == b"current":
            events.append(mask)
        data = data[16+size:]
    assert events == [0x80], ("current must be renamed into place", events)
    history.append("build/" + active)
    assert (project/"reload.log").read_text().splitlines() == history, "reload order"
    assert protected() == original, "source corruption"
    for link, palette in [("current",active),("previous",prior)]:
        if palette is None:
            continue
        target = project / link
        assert target.readlink() == Path("build")/palette and target.is_dir(), link
        assert {p.name for p in target.iterdir()} == set(params[palette]), "target set"
        for name, expected in params[palette].items():
            file = target / name
            assert not file.is_symlink() and file.read_bytes() == expected.encode(), (command,name)
            if name.endswith(".toml"):
                tomllib.loads(expected)
            elif name.endswith(".json"):
                json.loads(expected)
            elif name.endswith(".lua"):
                subprocess.run(["luac", "-p", file], check=True, capture_output=True, timeout=2)
os.close(fd)
'''
