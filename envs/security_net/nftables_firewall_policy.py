"""Offline packet-filter exercises for a synthetic instrument rack."""
from envs._sampling import opaque_tag
from ._base import HOME, SecurityEnv


def probe(p, checks, run, tmp):
    import re
    from pathlib import Path

    result = run("nft", "-c", "-f", "main.nft")
    denied = {"netlink: Error: cache initialization failed: Operation not permitted",
              "Error: Operation not permitted (perhaps you must be root?)"}
    errors = set(result.stderr.strip().splitlines())
    # Unprivileged netlink denial is inconclusive. Reject any other diagnostic,
    # and require a complete parse of the restricted ruleset in either case.
    if errors or result.returncode:
        if result.returncode != 1 or errors != denied or result.stdout.strip():
            checks["nft_parse"] = False
            return
    paths = [Path("main.nft"), *(Path("conf.d") / f"{n}.nft" for n in ("ports", "flow", "desk"))]
    if Path("conf.d").is_symlink() or any(f.is_symlink() or not f.is_file() for f in paths):
        checks["nft_parse"] = False
        return

    def strip_comments(text):
        out, in_quote, escaped, i = [], False, False, 0
        while i < len(text):
            ch = text[i]
            if escaped:
                out.append(ch)
                escaped = False
                i += 1
            elif in_quote and ch == "\\":
                out.append(ch)
                escaped = True
                i += 1
            elif ch == '"':
                in_quote = not in_quote
                out.append(ch)
                i += 1
            elif ch == "#" and not in_quote:
                while i < len(text) and text[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    def statements(text):
        cleaned = strip_comments(text)
        return [" ".join(line.split()) for line in re.split(r"[;\n]", cleaned) if line.strip()]

    main = strip_comments(Path("main.nft").read_text())
    table = re.fullmatch(r"\s*table\s+ip\s+(\w+)\s*\{([^{}]*)\}\s*", main)
    includes = [f'include "{Path.cwd()}/conf.d/{part}.nft"' for part in ("ports", "flow", "desk")]
    checks["topology"] = bool(table and table[1] == p["table"] and statements(table[2]) == includes)
    ports = Path("conf.d/ports.nft").read_text()
    named = re.fullmatch(r"\s*set\s+(\w+)\s*\{\s*type\s+(\w+)\s*;\s*elements\s*=\s*"
                         r"\{\s*([1-9][0-9]*(?:\s*,\s*[1-9][0-9]*)*)\s*\}\s*;?\s*\}\s*", ports)
    checks["service_set"] = bool(named and named[1] == p["group"] and named[2] == "inet_service"
                                 and sorted(map(int, named[3].split(","))) == p["ports"])
    flow = strip_comments(Path("conf.d/flow.nft").read_text())
    pattern = r"(?m)^[ \t]*chain[ \t]+(\w+)[ \t]*\{([^{}]*)\}[ \t]*$"
    chains = [(name, statements(body)) for name, body in re.findall(pattern, flow)]
    checks["chain_shape"] = (not re.sub(pattern, "", flow).strip() and len(chains) == 3
                             and {k for k, v in chains} == set(p["chains"]))
    # The desk include is byte-pinned by the preservation check. No other
    # chains, duplicate definitions, unresolved sets or extra rules are legal.
    by_name = dict(chains)
    inbound, outbound, nat = [by_name.get(k, []) for k in p["chains"]]
    checks["fail_closed"] = inbound[:2] == ["type filter hook input priority filter", "policy drop"]
    match = "tcp dport @" + p["group"]
    def normalize_rule(s):
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"related,\s*established|established,\s*related", "established,related", s)
        # `ct state new` is semantically redundant after the established/related
        # accept rule but equivalent and commonly written by operators.
        s = re.sub(r"^ct state new\s+", "", s)
        s = re.sub(r"\s+ct state new(?=\s+(?:accept|drop)$)", "", s)
        return s

    rules = [normalize_rule(s) for s in inbound[2:]]
    checks["priority"] = rules == [
        "ct state established,related accept", f"{match} limit rate {p['rate']}/second accept",
        match + " drop", "jump " + p["desk"]]
    out_rules = [normalize_rule(s) for s in outbound]
    checks["outbound"] = (
        len(out_rules) == 4
        and out_rules[0] == "type filter hook output priority filter"
        and out_rules[1] == "policy drop"
        and out_rules[2] == "ct state established,related accept"
        and re.fullmatch(rf"(?:ct state new )?udp dport {p['udp']}(?: ct state new)? accept", out_rules[3]) is not None
    )
    checks["nat"] = nat == ["type nat hook postrouting priority srcnat", "policy accept",
                            f"ip saddr {p['source']} masquerade"]

    checks["nft_parse"] = all(checks.values())


class NftablesFirewallPolicyEnv(SecurityEnv):
    env_family = "nftables_firewall_policy"
    description = "Repair a modular IPv4 ruleset for a laboratory telemetry rack."
    probe = staticmethod(probe)

    def generate(self, seed, tier=1):
        rng = self.rng(seed, tier)
        tag = opaque_tag(self.env_family, seed, tier)
        root = f"{HOME}/rl-net/nft_{tag}"
        table, group, desk = "rack_" + tag, "feeds_" + tag, "desk_" + tag
        ports = sorted(rng.sample(range(8000, 28000), tier + 1))
        udp, rate = rng.randrange(30000, 49000), rng.randrange(4, 38)
        chains = [prefix + tag for prefix in ("arrive_", "depart_", "stamp_")]
        source = f"192.0.2.{rng.randrange(1, 255)}"
        main = f"table ip {table} {{\n" + "".join(
            f'    include "{root}/conf.d/{name}.nft"\n' for name in ("ports", "flow", "desk")) + "}\n"
        named = f"set {group} {{ type inet_service; elements = {{ {', '.join(map(str, ports))} }}; }}\n"
        block = f"    # Desk reservation {tag}\n    jump {desk}\n"
        state = "    ct state established,related accept\n"
        allow = f"    tcp dport @{group} limit rate {rate}/second accept\n"
        drop = f"    tcp dport @{group} drop\n"
        flow = f"""chain {chains[0]} {{
    type filter hook input priority filter; policy drop;
{state}{allow}{drop}{block}}}
chain {chains[1]} {{
    type filter hook output priority filter; policy drop;
{state}    udp dport {udp} accept
}}
chain {chains[2]} {{
    type nat hook postrouting priority srcnat; policy accept;
    ip saddr {source} masquerade
}}
"""
        policy = "conf.d/flow.nft"
        good = {"main.nft": main, "conf.d/ports.nft": named, policy: flow,
                "conf.d/desk.nft": f'chain {desk} {{\n    iifname "lo" counter accept comment "operator {tag}"\n}}\n'}
        faults = {"conf.d/ports.nft": named.replace("inet_service", rng.choice(("ipv4_addr", "inet_service :")))}
        if tier >= 2:
            faults[policy] = flow.replace(state, "", 1) if rng.getrandbits(1) else flow.replace(allow + drop, drop + allow)
        if tier >= 3:
            faults[policy] = faults[policy].replace("policy drop", "policy accept", 1)
        if tier >= 4:
            faults["main.nft"] = main.replace("ports.nft", "retired.nft")
        prompt = (
            f"Audit main.nft for the {table} IPv4 rack without applying it. Keep the three absolute "
            f"includes in ports, flow, desk order. The named service set {group} must contain TCP ports "
            f"{ports}. Keep the existing hook names and priorities. Input and output default to drop "
            f"and must first accept established and related traffic. Then admit the set at {rate}/second, "
            f"drop excess matches and keep the desk reservation comment and jump verbatim at the end. "
            f"Allow new outbound UDP only to port {udp}. Keep postrouting masquerade for {source}, "
            "the accepting NAT policy and conf.d/desk.nft unchanged. Use the existing rule forms."
        )
        return self.episode(seed, tier, root, prompt, good, faults,
                            {policy: flow.replace(allow + drop, drop + allow)}, ["conf.d/desk.nft"],
                            dict(table=table, group=group, ports=ports, rate=rate, chains=chains,
                                 source=source, udp=udp, desk=desk), blocks={policy: block})
