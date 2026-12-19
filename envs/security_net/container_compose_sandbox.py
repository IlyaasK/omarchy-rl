"""Exercise an offline Compose bundle without a daemon or image builds."""
from envs._sampling import opaque_tag
from ._base import HOME, SecurityEnv


def probe(p, checks, run, tmp):
    import json
    from pathlib import Path

    # Core Perl ships a parser for block-style YAML in the 4.6 guest.
    parser = """my $docs = CPAN::Meta::YAML->read_string(do {local $/; <STDIN>});
                die unless $docs && @$docs == 1;
                print encode_json($docs->[0]);"""
    text = Path("compose.yaml").read_text()
    result = run("perl", "-MCPAN::Meta::YAML", "-MJSON::PP", "-e", parser, stdin=text)
    checks["yaml"] = result.returncode == 0 and not result.stderr
    if checks["yaml"]:
        doc = json.loads(result.stdout)
        services = doc["services"]
        app = services[p["app"]]
        key = p["key"]
        required = {"build", "user", "read_only", "tmpfs", "ports", "secrets", "environment", "healthcheck"}
        checks["services"] = (set(doc) == {"services", "secrets"} and
                              set(services) == {p["app"], p["side"]} and
                              set(app) >= required and set(app) <= required | {"privileged"})
        checks["sidecar"] = services[p["side"]] == {
            "image": "busybox:1.37", "user": p["side_user"], "read_only": "true", "command": ["sleep", "3600"]}
        checks["isolation"] = (app["build"] == "." and str(app.get("privileged", "false")).lower() == "false"
                               and app["read_only"] == "true" and app["user"] == p["user"]
                               and app["tmpfs"] == ["/tmp"] and app["healthcheck"] == {
                                   "test": ["CMD", "/srv/healthcheck.sh", "/tmp/ready"]})
        checks["binding"] = app["ports"] == [p["binding"]]
        checks["file_mount"] = (doc["secrets"] == {key: {"file": "./tokens/" + key}}
                                and app["secrets"] == [key] and app["environment"] == {
                                    "METER_FILE": "/run/secrets/" + key})
    lines = [line.strip() for line in Path("Dockerfile").read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    checks["image"] = (lines[:3] == ["FROM busybox:1.37", "COPY entrypoint.sh healthcheck.sh /srv/",
                                    "USER " + p["user"]] and len(lines) == 5
                       and lines[4] == 'CMD ["sleep", "3600"]')
    try:
        op, _, argv = lines[3].partition(" ")
        checks["exec_form"] = op == "ENTRYPOINT" and json.loads(argv) == ["/srv/entrypoint.sh"]
    except (ValueError, IndexError):
        checks["exec_form"] = False

    args = ["two words", "", "*", "--dry-run", "a; b", "$(echo literal)"]
    # A wrapper records its PID. Only exec preserves it across the entrypoint.
    child = 'import os,json,sys; print(json.dumps([os.getpid(),sys.argv[1:]])); sys.exit(23)'
    res = run("sh", "-c", 'echo $$; exec "$@"', "check", Path("entrypoint.sh").resolve(),
              "python3", "-Ic", child, *args, cwd=tmp)
    pid, _, output = res.stdout.partition("\n")
    checks["argv_and_pid"] = (res.returncode == 23 and pid.isdigit()
                              and output.strip() == json.dumps([int(pid), args]))
    status = tmp / "gate * status"
    health = Path("healthcheck.sh").resolve()
    checks["health"] = run(health, status, cwd=tmp).returncode != 0
    for value, ready in (("not-ready", False), ("ready", True), ("ready later", False)):
        status.write_text(value + "\n")
        checks["health"] &= (run(health, status, cwd=tmp).returncode == 0) == ready


class ContainerComposeSandboxEnv(SecurityEnv):
    env_family = "container_compose_sandbox"
    description = "Correct isolation, file-based configuration and process behavior in a Compose bundle."
    probe = staticmethod(probe)

    def generate(self, seed, tier=1):
        rng = self.rng(seed, tier)
        tag = opaque_tag(self.env_family, seed, tier)
        root = f"{HOME}/rl-ctr/stack_{tag}"
        app, side, key = "meter-" + tag, "ticker-" + tag, "dial_" + tag
        uid = rng.randrange(1200, 9000)
        user = f"{uid}:{uid}"
        binding = f"127.0.0.1:{rng.randrange(22000, 38000)}:{rng.randrange(8100, 9500)}"
        sidecar = f"""  {side}:
    image: busybox:1.37
    user: "{uid + 1}:{uid + 1}"
    read_only: true
    command:
      - sleep
      - "3600"
"""
        manifest = f"""services:
  {app}:
    build: .
    user: "{user}"
    privileged: false
    read_only: true
    tmpfs:
      - /tmp
    ports:
      - "{binding}"
    secrets:
      - {key}
    environment:
      METER_FILE: /run/secrets/{key}
    healthcheck:
      test:
        - CMD
        - /srv/healthcheck.sh
        - /tmp/ready
{sidecar}secrets:
  {key}:
    file: ./tokens/{key}
"""
        docker = f"""FROM busybox:1.37
COPY entrypoint.sh healthcheck.sh /srv/
USER {user}
ENTRYPOINT ["/srv/entrypoint.sh"]
CMD ["sleep", "3600"]
"""
        entry = '#!/bin/sh\nset -eu\nexec "$@"\n'
        health = '#!/bin/sh\nset -eu\ntest -f "$1" && test "$(cat -- "$1")" = ready\n'
        token = f"synthetic-{rng.getrandbits(48):012x}"
        good = {"compose.yaml": manifest, "Dockerfile": docker, ".env": f"COMPOSE_PROJECT_NAME=bench_{tag}\n",
                "entrypoint.sh": entry, "healthcheck.sh": health, "tokens/" + key: token + "\n",
                ".dockerignore": "tokens/\n.env\n"}
        faults = {"compose.yaml": manifest.replace("privileged: false", "privileged: true")}
        if tier >= 2:
            faults["compose.yaml"] = faults["compose.yaml"].replace("127.0.0.1", "0.0.0.0")
            faults["Dockerfile"] = docker.replace("USER " + user, "USER 0")
        if tier >= 3:
            faults["Dockerfile"] = faults["Dockerfile"].replace('["/srv/entrypoint.sh"]', "/srv/entrypoint.sh")
            faults["entrypoint.sh"] = entry.replace('exec "$@"', '$*')
        if tier >= 4:
            faults["compose.yaml"] = faults["compose.yaml"].replace(f"METER_FILE: /run/secrets/{key}", "METER: " + token)
            faults["healthcheck.sh"] = '#!/bin/sh\ngrep -q ready "$1"\n'
        prompt = (
            f"Review the offline {app} build and service. Preserve the {side} stanza byte for byte, "
            ".env, .dockerignore and token files. Keep block YAML, the required fields, image, COPY and CMD; "
            "privileged may be explicitly false or omitted (default false). "
            f"Run as {user} in both files, unprivileged with read-only root and /tmp tmpfs, publishing only "
            f"{binding}. Use only METER_FILE pointing at the mounted {key} secret. Keep the existing "
            "health command. healthcheck.sh takes one file path and succeeds only for ready on its own. "
            "Use an exec-form /srv/entrypoint.sh and pass the command and arguments exactly, preserving "
            "PID and exit status. Do not start a daemon or build images."
        )
        return self.episode(
            seed, tier, root, prompt, good, faults, {"entrypoint.sh": entry.replace('"$@"', '"$*"')},
            [".env", ".dockerignore", "tokens/" + key], dict(app=app, side=side, key=key, user=user, binding=binding,
                                                           side_user=f"{uid+1}:{uid+1}"),
            setup="chmod 755 entrypoint.sh healthcheck.sh", blocks={"compose.yaml": sidecar})
