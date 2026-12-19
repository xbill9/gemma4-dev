"""Workspace, tools and scorer of the 2026-11-26 agent study, copied unchanged from its agent.py
(benchmarks/runs/2026-11-26-agent-e2b-3050oem). Seeds 0-49 are that study's 500 test tasks."""
import random, re
TASKS = 10
# This host has no NVIDIA driver README (the other hosts' filler text), so the filler is the kernel's
# kernel-parameters.txt (filler.txt.gz). Workspaces therefore differ from the 3050 and 1650 Ti runs.
import gzip, os
PAD = [l.strip() for l in gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "filler.txt.gz"), "rt") if len(l.strip()) > 30]
SERVICES = ["billing", "ledger", "gateway", "search", "inventory", "checkout", "notify", "auth", "reports",
            "scheduler", "uploads", "metrics", "catalog", "payroll", "shipping", "pricing", "profiles", "audit",
            "mailer", "exports", "webhooks", "sessions", "quotas", "backups"]
PEOPLE = ["Abena Osei", "Bruno Keller", "Chiara Moretti", "Dmitri Volkov", "Elif Yilmaz", "Farah Haddad",
          "Goran Petrovic", "Hana Sato", "Ines Duarte", "Jonas Lindqvist", "Kavya Rao", "Liam Byrne",
          "Mei Chen", "Nils Andersen", "Olga Nowak", "Pablo Ruiz", "Rhea Kapoor", "Sven Holm"]
TEAMS = ["Atlas", "Beacon", "Comet", "Delta", "Echo", "Falcon"]
SYSTEM = ("You are an operations assistant. You can only learn about the systems through the tools, which read a "
          "workspace of plain-text files. Use the tools to find each answer, then call submit_answer with just the "
          "answer. Do not guess.")
def workspace(seed):
    rng = random.Random(f"ws-{seed}")
    pad = lambda n: [rng.choice(PAD) for _ in range(n)]
    svcs = rng.sample(SERVICES, 12); owners = rng.sample(PEOPLE, 12)
    files, truth = {}, {}
    man = ["# deploy manifest: one entry per service"] + pad(25)
    used = set()
    for s, o in zip(svcs, owners):
        cfg = f"configs/cfg-{rng.randrange(16**4):04x}.conf"
        port = rng.randrange(2000, 65000); used.add(port)
        lines = [f"# config {cfg}"] + pad(rng.randrange(60, 140))
        lines.insert(rng.randrange(5, len(lines)), f"listen_port = {port}")
        lines.insert(rng.randrange(5, len(lines)), f"max_connections = {rng.randrange(16, 4096)}")
        files[cfg] = lines
        man += [f"service={s} config={cfg} owner={o}"] + pad(rng.randrange(8, 20))
        err = f"E{rng.randrange(1000, 10000)}"
        log = [f"2026-11-{rng.randrange(1, 28):02d} {rng.randrange(24):02d}:{rng.randrange(60):02d} INFO {l}" for l in pad(rng.randrange(90, 180))]
        log.insert(rng.randrange(10, len(log)), f"2026-11-{rng.randrange(1, 28):02d} {rng.randrange(24):02d}:{rng.randrange(60):02d} ERROR code {err} in {s}")
        files[f"logs/{s}.log"] = log
        truth[s] = {"port": str(port), "owner": o, "error": err}
    files["deploy/manifest.txt"] = man
    roster = ["# on-call roster"] + pad(20)
    pagers = {}
    for o in rng.sample(PEOPLE, len(PEOPLE)):
        pagers[o] = str(rng.randrange(1000, 10000))
        roster += [f"{o}: team {rng.choice(TEAMS)}, pager {pagers[o]}"] + pad(rng.randrange(4, 10))
    files["people/roster.txt"] = roster
    for i in range(6):
        files[f"docs/notes-{i}.txt"] = pad(rng.randrange(80, 160))
    tasks = []
    kinds = ["port", "pager", "error", "owner"] * 3
    for k, s in zip(kinds[:TASKS], rng.sample(svcs, TASKS)):
        t = truth[s]
        if k == "port": tasks.append((k, f"What port does service {s} listen on?", t["port"]))
        elif k == "pager": tasks.append((k, f"What is the pager number of the owner of service {s}?", pagers[t["owner"]]))
        elif k == "error": tasks.append((k, f"What error code is in the log of service {s}?", t["error"]))
        else: tasks.append((k, f"What port does the service owned by {t['owner']} listen on?", t["port"]))
    return files, tasks


def run_tool(files, name, args):
    try:
        if name == "list_files":
            d = (args.get("dir") or ".").strip("/").strip(".").strip("/")
            names = sorted(p for p in files if not d or p.startswith(d + "/"))
            if not names: return f"No such directory: {args.get('dir')}"
            if not d: return "\n".join(sorted({p.split('/')[0] + "/" for p in files}))
            return "\n".join(names)
        if name == "read_file":
            p = str(args.get("path", "")).lstrip("./")
            if p not in files: return f"No such file: {args.get('path')}"
            s = max(1, int(args.get("start_line") or 1)); L = files[p]
            body = "\n".join(f"{i}: {L[i-1]}" for i in range(s, min(len(L), s + 59) + 1))
            more = f"\n[lines {s}-{min(len(L), s + 59)} of {len(L)}" + (f"; call read_file with start_line={s + 60} for more]" if s + 60 <= len(L) else "]")
            return body + more
        if name == "search":
            q = str(args.get("text", ""))
            if not q: return "Empty search."
            hits = [f"{p}:{i+1}: {l}" for p in sorted(files) for i, l in enumerate(files[p]) if q.lower() in l.lower()]
            return "\n".join(hits[:15]) + (f"\n[{len(hits)} matches, first 15 shown]" if len(hits) > 15 else "") if hits else "No matches."
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Tool error: {e}"


def digits(s): return re.sub(r"\D", "", str(s))


def score(answer, via, truth):
    """Tool answer: its digits equal the truth's. Prose answer: the last number in it (E-prefix allowed) is the truth."""
    if answer is None: return False
    if via == "tool": return digits(answer) == digits(truth) != ""
    nums = re.findall(r"E?\d{3,6}", answer)
    return bool(nums) and digits(nums[-1]) == digits(truth)


