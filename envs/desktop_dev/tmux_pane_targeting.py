"""Stable pane IDs under changes to focus, without launching a multiplexer."""

import json

from envs.plugins_apps.browser_memory_policy import ReplayFamily

_HARNESS = r"""root=$PWD
events=$root/pane-events.json
export TMUX_PANE=$(jq -r .editor "$events")
: > trace
echo "$TMUX_PANE" > focus
tmux() {
  local index
  index=$(grep -c '"split-window"' "$root/trace" || :)
  jq -cn --arg cwd "$PWD" --args '[$cwd, $ARGS.positional]' -- "$@" >> "$root/trace"
  case $1 in
    split-window)
      jq -r ".focus[$index]" "$events" > "$root/focus"
      if [[ " $* " == *" -P "* ]]; then jq -r ".assigned[$index]" "$events"; fi ;;
    send-keys) jq -r '.drift' "$events" > "$root/focus" ;;
    display-message) cat "$root/focus" ;;
    select-pane) echo "$3" > "$root/focus" ;;
  esac
}
source layout.sh
cd "$REPO" || exit 2
tdl "$@"
"""


class TmuxPaneTargeting(ReplayFamily):
    env_family = "tmux_pane_targeting"
    target = "layout.sh"
    description = (
        "Check tdl with the fake multiplexer and inert labels. Keep my editor focused despite focus changes."
    )
    contract = (
        "Run bash replay.sh PRIMARY [SECOND] with REPO, TMUX and EDITOR set. Return 1 without actions "
        "if PRIMARY or TMUX is empty. Rename the original TMUX_PANE window to the basename. Split "
        "15% below and 30% right from the original, then optionally split the returned right pane "
        'vertically for SECOND. Keep cwd and explicit -t targets on every call. Use -c "$PWD" for '
        "splits and -P -F '#{pane_id}' for returned IDs. Send SECOND first if present, PRIMARY to "
        'the first right pane and "$EDITOR ." to the original, each as one argument followed by '
        "C-m. Select the original and return 0. Keep the fixture argument order and stay silent."
    )

    def fixtures(self, rand, tag, dev):
        ids = ["%" + str(n) for n in rand.sample(range(101 if dev else 11, 199 if dev else 99, 2), 8)]
        events = dict(editor=ids[0], assigned=ids[1:4], focus=ids[4:7], drift=ids[7])
        return {"replay.sh": _HARNESS, "pane-events.json": json.dumps(events), "Dev " + tag + "/notes": tag}

    def implementation(self, dev):
        name = '$(basename -- "$PWD")' if dev else "${PWD##*/}"
        return r"""tdl() {
  [[ -n ${1:-} && -n ${TMUX:-} ]] || return 1
  local editor="$TMUX_PANE" right lower second
  tmux rename-window -t "$editor" "NAME"
  tmux split-window -v -p 15 -t "$editor" -c "$PWD"
  right=$(tmux split-window -h -p 30 -t "$editor" -c "$PWD" -P -F '#{pane_id}')
  if [[ -n ${2:-} ]]; then
    second=$(tmux split-window -v -t "$right" -c "$PWD" -P -F '#{pane_id}')
    tmux send-keys -t "$second" "$2" C-m
  fi
  tmux send-keys -t "$right" "$1" C-m
  tmux send-keys -t "$editor" "$EDITOR ." C-m
  tmux select-pane -t "$editor"
}
""".replace("NAME", name)

    def faults(self, dev):
        return [
            self.negatives["implicit_editor"] if dev else self.negatives["follow_focus"],
            (
                'tmux split-window -v -p 15 -t "$editor" -c "$PWD"\n  right=$(tmux split-window -h -p 30 -t "$editor"',
                '''lower=$(tmux split-window -v -p 15 -t "$editor" -c "$PWD" -P -F '#{pane_id}')
  right=$(tmux split-window -h -p 30 -t "$lower"''',
            ),
            ('"$second" "$2"', '"$right" "$2"'),
            ('select-pane -t "$editor"', 'select-pane -t "$right"'),
        ]

    partial = ('select-pane -t "$editor"', 'select-pane -t "$right"')
    negatives = {
        "follow_focus": (
            'send-keys -t "$editor"',
            "send-keys -t \"$(tmux display-message -p '#{pane_id}')\"",
        ),
        "implicit_editor": ('send-keys -t "$editor"', "send-keys"),
        "assume_consecutive": ('"$second" "$2"', '"%3" "$2"'),
        "lose_cwd": ('-c "$PWD" -P', "-P"),
    }

    cases = r"""
events = project/"pane-events.json"
trace, focus = project/"trace", project/"focus"
repo = project/("Dev "+params["tag"])
for args, active in [([], True), ([""], True), (["build"], False),
                     (["tool A"], True), (["tool A", "unit tests"], True)]:
    ids = json.loads(events.read_text())
    ids["assigned"].reverse()
    put(events, json.dumps(ids))
    editor = ids["editor"]
    lower, right, second = ids["assigned"]
    expected = []
    ok = active and bool(args and args[0])
    if ok:
        cwd = ["-c", str(repo)]
        capture = cwd + ["-P", "-F", "#{pane_id}"]
        expected = [["rename-window", "-t", editor, repo.name],
                    ["split-window", "-v", "-p", "15", "-t", editor]+cwd,
                    ["split-window", "-h", "-p", "30", "-t", editor]+capture]
        if len(args) == 2:
            expected += [["split-window", "-v", "-t", right]+capture,
                         ["send-keys", "-t", second, args[1], "C-m"]]
        expected += [["send-keys", "-t", right, args[0], "C-m"],
                     ["send-keys", "-t", editor, "nvim .", "C-m"], ["select-pane", "-t", editor]]
    run("bash", "replay.sh", *args, status=int(not ok), outputs=[trace, focus],
        extra={"REPO": str(repo), "TMUX":"demo" if active else "", "EDITOR":"nvim"})
    actual = [json.loads(row)[1] for row in trace.read_text().splitlines()]
    if len(actual) >= 1 and len(expected) >= 1:
        # The first (lower) split's pane id is not consumed; asking tmux for it
        # with harmless -P -F '#{pane_id}' must be accepted.
        cap = ["-P", "-F", "#{pane_id}"]
        if actual[0] == expected[0] + cap:
            actual[0] = expected[0]
    assert actual == expected, (actual, expected)
    assert focus.read_text() == editor+"\n"
"""
