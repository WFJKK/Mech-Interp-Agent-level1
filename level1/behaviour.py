"""What the agent did with the network, from its programs: the weights its own code read, the inputs it ran
the network on, and the forward passes its own numpy computed.

Every program run_python runs gets a record next to it, python/NNN.behaviour.json (session.py), with two
parts:

- noted: what the sandbox noted while the program ran (watch.py): the weight arrays the program's own code
  took, read through a graph, printed or computed with; its numpy operations on weights alone and on weights
  with other arrays, and the multiply-adds of the latter; and the inputs each entry was run on, the network's
  own among them. Absent when the program was stopped before it could report (a time limit, its process
  killed).
- text: what the program's text says, read without running it: the weight arrays it names in `weights[...]`
  and the helpers it calls. A run made before the sandbox noted anything has only this, made afresh here.

A forward pass of the network does a fixed number of multiply-adds of weights with other arrays
(watch.forward_products, on the network written as an entry), so the program's own numpy did that many
forward passes' worth: a partial pass counts as part of one, and products of weights with numbers that are
not inputs count too. The network run through the entry language is counted exactly, input by input.

A run made before the record existed can have its programs run again with it (replay): in order, round by
round, each with the entries it had (those carried from earlier rounds and those saved before it), in a
sandbox of the same limits. Each record goes to a folder of its own; the run folder is not touched, and a
replay stopped part way goes on where it was. A program that drew random numbers without a seed draws other
ones, and one written for an older wrapper may fail where it once ran; the record says which.

    python -m level1.behaviour --run runs/<run id>                      the table of a run, round by round
    python -m level1.behaviour --run runs/<run id> --json f             and every number of it, to a file
    python -m level1.behaviour --run runs/<run id> --replay <folder>    run its programs again, recorded
    python -m level1.behaviour --run runs/<run id> --records <folder>   the table, from a replay's records
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import lang, watch
from .networks import load_model
from .util import read_json, read_jsonl

HELPERS = ("network_outputs", "measure", "save_entry", "reference_entry", "graph")
LANGUAGE = ("run_reference", "measure", "Evaluator", "Graph", "stored_numbers")
FOUND_HEADING = "## How you found it"


# a program's text ---------------------------------------------------------------------------
def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def static(code: str) -> dict:
    """What a program's text says it does with the network: the weight arrays it takes from `weights` by name
    (or all of them, or some it names by a variable), the helpers and the entry language's runs it calls (each
    place in the text once, however often it runs), and whether it reads graph values or copies weight arrays
    to plain ones, which the sandbox's record cannot follow."""
    out = {"parsed": True, "took": [], "takes_all": False, "takes_some": False, "calls": {}, "graph_values": 0,
           "plain_copies": 0, "loads_files": 0}
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        out["parsed"] = False
        out["took"] = sorted(set(re.findall(r"""\bweights\s*\[\s*['"]([^'"]+)['"]\s*\]""", code)))
        out["takes_all"] = bool(re.search(r"\bweights\s*\.\s*(items|values)\s*\(|\*\*\s*weights\b|\bin\s+weights\b", code))
        return out
    took, calls = set(), {}
    names = {"weights"}  # and the names it is given to (W = weights)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id == "weights":
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in names:
            key = node.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                took.add(key.value)
            else:
                out["takes_some"] = True
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            short = name.split(".")[-1]
            head, _, method = name.rpartition(".")
            if head in names and method in ("get", "pop") and node.args and isinstance(node.args[0], ast.Constant):
                took.add(str(node.args[0].value))
            elif (head in names and method in ("items", "values", "copy")) or \
                    (name == "dict" and any(isinstance(a, ast.Name) and a.id in names for a in node.args)):
                out["takes_all"] = True
            if name in HELPERS or (name.startswith("lv1.") and short in LANGUAGE) or name == "model.reference":
                calls[name] = calls.get(name, 0) + 1
            if name in ("np.array", "np.asarray", "numpy.array", "numpy.asarray", "np.ascontiguousarray") and node.args:
                if any(isinstance(n, ast.Name) and n.id == "weights" for n in ast.walk(node.args[0])):
                    out["plain_copies"] += 1
            if name in ("np.load", "numpy.load", "open"):
                out["loads_files"] += 1
            for kw in node.keywords:
                if kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id == "weights":
                    out["takes_all"] = True
        elif isinstance(node, ast.Attribute) and node.attr == "value":
            out["graph_values"] += 1
        elif isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, ast.Name) and node.iter.id == "weights":
            pass  # the names only
        elif isinstance(node, ast.Dict) and any(k is None and isinstance(v, ast.Name) and v.id == "weights"
                                                for k, v in zip(node.keys, node.values)):
            out["takes_all"] = True
    out["took"] = sorted(took)
    out["calls"] = dict(sorted(calls.items()))
    return out


def program_record(n: int, code: str, noted: dict | None, status: str | None, saved=None) -> dict:
    """The record written next to a program."""
    return {"program": int(n), "status": status, "noted": noted if isinstance(noted, dict) else None,
            "text": static(code), "saved": sorted(saved or [])}


# the scale: one forward pass -------------------------------------------------------------------
def forward_scale(model, network_id: str) -> dict:
    """One forward pass of the network, counted as a program's numpy is counted: macs, its multiply-adds of
    weights with other arrays, and lookups, the places it reads out of its weights at its tokens. The same on
    every input of a network written without branches."""
    weights = model.load_weights(network_id)
    entry = model.reference_entry(weights)
    x = np.zeros(model.n_ctx, dtype=np.float64 if model.real else np.int64)
    return watch.forward_scale(lang, entry, weights, x)


def forward_macs(model, network_id: str) -> int:
    return forward_scale(model, network_id)["macs"]


# a round ------------------------------------------------------------------------------------
def _reads(noted: dict | None, text: dict) -> tuple:
    """(the weight arrays a program read, measured or by its text, and how it is known)"""
    if noted is not None:
        names = sorted(k for k, v in (noted.get("weights") or {}).items() if any(v.get(u) for u in watch.READING))
        return names, "noted"
    names = list(text.get("took") or [])
    if text.get("takes_all") or text.get("takes_some"):
        names.append("(all or some)")
    return names, "text"


def program_rows(session: Path, records: Path | None = None) -> list:
    """One row per program of a session, in order: from its record (in records, a replay's folder for this
    session, when given), or from its text when it has none."""
    folder = Path(session) / "python"
    status = {}
    for e in read_jsonl(Path(session) / "tools.jsonl"):
        if e.get("tool") == "run_python" and "error" not in (e.get("outcome") or {}):
            status[len(status) + 1] = e.get("outcome") or {}
    rows = []
    for p in sorted(folder.glob("[0-9][0-9][0-9].py")) if folder.is_dir() else []:
        n = int(p.stem)
        rec_path = folder / f"{p.stem}.behaviour.json"
        if records is not None and (Path(records) / f"{p.stem}.behaviour.json").is_file():
            rec_path = Path(records) / f"{p.stem}.behaviour.json"
        rec = None
        if rec_path.is_file():
            try:
                rec = read_json(rec_path)
            except (OSError, ValueError):
                rec = None
        if rec is not None and rec.get("replayed") and rec.get("status") == "ok" and rec.get("status_then") in ("crash", "timeout"):
            rec = {**rec, "noted": None, "ran_further_than_then": True}  # then it was stopped part way: its counts are unknown
        if rec is None:
            try:
                code = p.read_text()
            except (OSError, UnicodeDecodeError):
                code = ""
            out = status.get(n) or {}
            rec = program_record(n, code, None, out.get("status"), out.get("saved"))
            rec["made_afterwards"] = True
        rows.append(rec)
    return rows


def summarise(rows: list, macs_per_pass: int | None, lookups_per_pass: int | None = None) -> dict:
    """A round's (or a run's) programs, added up. The scale of one forward pass: its multiply-adds and its
    lookups (forward_scale)."""
    first_read, weights, read_programs, noted_n = None, {}, 0, 0
    network = {"network_outputs": 0, "measure": 0, "program": 0}
    network_other, entries, examples, macs, alone, mixed, by_text_calls, lookups = 0, 0, 0, 0, 0, 0, {}, 0
    for r in rows:
        noted, text = r.get("noted"), r.get("text") or {}
        names, how = _reads(noted, text)
        if names:
            read_programs += 1
            if first_read is None:
                first_read = r["program"]
            for name in names:
                weights.setdefault(name, {"first": r["program"], "programs": 0})["programs"] += 1
        for k, v in (text.get("calls") or {}).items():
            by_text_calls[k] = by_text_calls.get(k, 0) + v
        if noted is None:
            continue
        noted_n += 1
        for run in noted.get("runs") or []:
            if run.get("network") and run.get("own_weights"):
                network[run.get("via", "program")] = network.get(run.get("via", "program"), 0) + int(run["inputs"])
            elif run.get("network"):
                network_other += int(run["inputs"])
            else:
                entries += int(run["inputs"])
        examples += int(noted.get("examples") or 0)
        lookups += int(noted.get("lookups") or 0)
        macs += int(noted.get("mixed_macs") or 0)
        alone += sum((noted.get("alone") or {}).values())
        mixed += sum((noted.get("mixed") or {}).values())
    return {
        "programs": len(rows), "noted": noted_n, "programs_reading_weights": read_programs, "first_read": first_read,
        "weights": weights, "network_inputs": sum(network.values()), "network_inputs_by": network,
        "network_on_other_weights": network_other, "entry_inputs": entries, "examples": examples,
        "mixed_macs": macs, "macs_per_pass": macs_per_pass,
        "numpy_passes": (macs / macs_per_pass) if macs_per_pass and noted_n else None,
        "ops_on_weights_alone": alone, "ops_on_weights_with_data": mixed, "lookups": lookups,
        "lookups_per_pass": lookups_per_pass,
        "lookup_passes": (lookups / lookups_per_pass) if lookups_per_pass and noted_n else None, "calls_in_text": by_text_calls,
    }


def found_section(notes: str) -> str:
    """The agent's own account of how it found what it found: its notes' "How you found it" section."""
    i = (notes or "").find(FOUND_HEADING)
    if i < 0:
        return ""
    rest = notes[i + len(FOUND_HEADING):]
    j = rest.find("\n## ")
    return (rest if j < 0 else rest[:j]).strip()


def rounds_done(path: Path) -> list:
    """The rounds that are done, by their numbers: a run continued from another starts where that one ended."""
    out = []
    for f in sorted(Path(path).glob("round_[0-9][0-9][0-9]/round.json")):
        try:
            out.append(read_json(f))
        except (OSError, ValueError):
            pass
    return out


def run_behaviour(path: Path, records: Path | None = None) -> dict:
    """Round by round, and up to each submission: what the agent's programs did. records: a replay's folder."""
    path = Path(path)
    run = read_json(path / "run.json")
    cfg = run["config"]
    try:
        scale = forward_scale(load_model(cfg["model"]), cfg["network"])
    except Exception:  # a model folder that is gone or changed: the counts stand, the scale does not
        scale = {"macs": None, "lookups": None}
    macs, looks = scale["macs"], scale["lookups"]
    rounds, before = [], []
    for rd in rounds_done(path):
        k = rd["round"]
        rows = program_rows(path / f"round_{k:03d}" / "session",
                            None if records is None else Path(records) / f"round_{k:03d}")
        summary = summarise(rows, macs, looks)
        subs = []
        calls = [e for e in read_jsonl(path / f"round_{k:03d}" / "session" / "tools.jsonl")
                 if e.get("tool") in ("run_python", "submit_entry") and "error" not in (e.get("outcome") or {})]
        programs_done = 0
        for e in calls:
            if e["tool"] == "run_python":
                programs_done += 1
            else:
                upto = summarise(before + rows[:programs_done], macs, looks)
                subs.append({"round": k, "carried_as": f"r{k}s{len(subs) + 1}", "name": (e.get("args") or {}).get("name"),
                             "programs_before": len(before) + programs_done,
                             "weights_read_before": upto["programs_reading_weights"] > 0,
                             "network_inputs_before": upto["network_inputs"] if upto["noted"] else None,
                             "numpy_passes_before": upto["numpy_passes"], "lookup_passes_before": upto["lookup_passes"]})
        before += rows
        rounds.append({"round": k, **summary, "found": found_section(rd.get("notes") or ""), "submissions": subs})
    return {"run_id": run["run_id"], "macs_per_pass": macs, "lookups_per_pass": looks, "rounds": rounds,
            "whole_run": summarise(before, macs, looks)}


# running a run's programs again ------------------------------------------------------------------
def absent_packages(path: Path) -> list:
    """The packages a run's sandbox did not have, as its programs found out: a program that imported one failed
    there, so on a replay it fails too, wherever the package happens to be installed. (The pipeline needs numpy
    alone; what else a machine had varied from run to run.)"""
    out = set()
    for f in Path(path).glob("round_[0-9][0-9][0-9]/session/python/[0-9][0-9][0-9].txt"):
        try:
            out.update(m.split(".")[0] for m in re.findall(r"No module named '([\w.]+)'", f.read_text(errors="replace")))
        except OSError:
            pass
    return sorted(out)

def _same_text(then: str, now: str) -> bool:
    """Whether a program printed the same again: where a traceback points (the sandbox folder is a fresh one
    each time, and the wrapper's lines move), the marks and hints newer Pythons add, and how a missing package
    is said aside."""
    def plain(t):
        t = t[-2000:]
        lines = [re.sub(r'File "[^"]*", line \d+', "File", line) for line in t.splitlines()]
        lines = [re.sub(r"\. Did you mean: .*$", "", line) for line in lines]
        lines = [re.sub(r"(No module named '[^']+'|import of \S+ halted; None in sys.modules)", "no module", line) for line in lines]
        return [line for line in lines[1:] if line.strip(" ~^")]  # the first may be cut part way
    return plain(then) == plain(now)


def failed(text: str) -> bool:
    return "Traceback (most recent call last)" in (text or "")


CARRIED = re.compile(r"^(r\d+s\d+|best)$")  # the names the loop carries entries into a round under


def _round_start(path: Path, done: list, rd: dict, session: Path, made_here: set) -> dict:
    """The entries a round began with: those the loop carried into it from this run's earlier rounds (each scored
    submission under its name in the history, the best as `best`), and, for a run continued from another, those
    of its workspace that it did not save itself or that bear a carried name (the last version, where the round
    saved one again)."""
    from .loop import carried_entries

    earlier = [r for r in done if r["round"] < rd["round"]]
    try:
        out = dict(carried_entries(path, earlier)) if earlier else {}
    except (OSError, ValueError, KeyError):
        out = {}
    for f in sorted((session / "workspace" / "entries").glob("*.json")):
        if f.stem in out or (f.stem in made_here and not CARRIED.match(f.stem)):
            continue
        try:
            out[f.stem] = read_json(f)
        except (OSError, ValueError):
            pass
    return out


def replay(path: Path, out: Path, sandbox: str = "landlock", rounds=None, log=print, time_scale: float = 3.0) -> dict:
    """Run every program of a run again with the record on, in order; write each program's record to
    out/round_k/NNN.behaviour.json, with the status it had then and has now. Returns counts. time_scale: each
    program gets this many times its run's time limit, as it ran within it on its own machine, and a program
    that ran out of time here would leave the next ones without the entries it saved."""
    from .runner import Limits, run_recipe
    from .sandbox import choose, protected_paths
    from .session import WRAPPER, agent_info, box_files
    from .util import write_json

    import fcntl

    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".replaying", "w")
    try:  # one replay of a run at a time: another one that finds it under way leaves it to that one
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return {"busy": True}
    run = read_json(path / "run.json")
    cfg = run["config"]
    model = load_model(cfg["model"])
    weights = model.load_weights(cfg["network"])
    done = rounds_done(path)
    sb = choose({"sandbox": sandbox}, protected_paths(cfg, model, path) + (str(out.resolve()),))
    absent = tuple(absent_packages(path))
    wrapper = WRAPPER.replace("import lv1\n", "import sys as _sys\nfor _m in %r:\n    _sys.modules.setdefault(_m, None)\n"
                              "import lv1\n" % (absent,), 1) if absent else WRAPPER
    counts = {"programs": 0, "ran": 0, "same_status": 0}
    for rd in done:
        k = rd["round"]
        if rounds and k not in rounds:
            continue
        session = path / f"round_{k:03d}" / "session"
        state = read_json(session / "session.json")
        folder = out / f"round_{k:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        then, made_here, took = {}, set(), {}
        for e in read_jsonl(session / "tools.jsonl"):
            if e.get("tool") == "run_python" and "error" not in (e.get("outcome") or {}):
                then[len(then) + 1] = (e.get("outcome") or {}).get("status")
                took[len(then)] = float(e.get("seconds") or 0)
                made_here.update((e.get("outcome") or {}).get("saved") or [])
        entries = _round_start(path, done, rd, session, made_here)
        info = agent_info(model, state["verifier"])
        limit = float(state["python"]["time_limit_s"]) * time_scale
        for prog in sorted((session / "python").glob("[0-9][0-9][0-9].py")):
            n = int(prog.stem)
            counts["programs"] += 1
            target = folder / f"{prog.stem}.behaviour.json"
            if target.is_file():  # replayed already: its saved entries are kept with it
                rec = read_json(target)
                entries.update(rec.get("entries") or {})
                counts["same_status"] += rec.get("status") == rec.get("status_then")
                continue
            code = prog.read_text()
            extra = {"entries": dict(sorted(entries.items())), "reward": state["reward"], "limits": state["entry"]}
            # a program its run stopped part way (memory, time) has no counts to compare with: it gets the time it had
            seconds = limit if then.get(n) not in ("crash", "timeout") else min(limit, max(30.0, time_scale * took.get(n, 0.0)))
            limits = Limits.from_config({**state["python"], "time_limit_s": seconds})
            ex = run_recipe(wrapper.replace("@@CODE@@", repr(code)), box_files(model), weights, info, extra, limits,
                            None, sandbox=sb)
            got = (ex.result or {}).get("entries") if ex.status == "ok" and isinstance(ex.result, dict) else None
            saved = {}
            for name, entry in (got.items() if isinstance(got, dict) else []):
                try:
                    lang.check_structure(entry, state["entry"]["max_nodes"], state["entry"]["max_const_scalars"])
                    saved[str(name)] = entry
                except lang.EntryError:
                    pass
            entries.update(saved)
            noted = ex.result.get("behaviour") if ex.status == "ok" and isinstance(ex.result, dict) else None
            rec = program_record(n, code, noted, ex.status, list(saved))
            now_out = str((ex.result or {}).get("stdout", "") if isinstance(ex.result, dict) else ex.error or "")
            then_out = (session / "python" / f"{prog.stem}.txt").read_text() if (session / "python" / f"{prog.stem}.txt").is_file() else None
            rec.update(replayed=True, status_then=then.get(n), runtime_s=ex.runtime_s, entries=saved, output=now_out[-2000:],
                       same_output=None if then_out is None else _same_text(then_out, now_out),
                       failed_then=None if then_out is None else failed(then_out), failed_now=failed(now_out))
            write_json(target, rec)
            counts["ran"] += 1
            counts["same_status"] += ex.status == then.get(n)
            log(f"round {k} program {n}: {ex.status} (then {then.get(n)}), {ex.runtime_s:.1f} s")
    return counts


# the table ----------------------------------------------------------------------------------
def _n(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:,.0f}" if v >= 10 else f"{v:.2g}"
    return f"{v:,}"


def _lookups(rd: dict) -> str:
    if not rd["noted"]:
        return ""
    if rd.get("lookup_passes") is not None:
        return _n(rd["lookup_passes"])
    return f"({_n(rd['lookups'])} places)" if rd["lookups"] else "0"


def table(rep: dict) -> list:
    lines = ["| Round | Programs | Read the weights | First read | Weight arrays read | Network run on, inputs "
             "| Through network_outputs | Through measure | By the program | Forward passes in its own numpy "
             "| Forward passes by lookups | Other entries run on, inputs |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for rd in rep["rounds"]:
        by = rd["network_inputs_by"]
        known = rd["noted"] == rd["programs"]
        mark = "" if known else " (text)"
        lines.append(f"| {rd['round']} | {rd['programs']} | {rd['programs_reading_weights']}{mark} | {rd['first_read'] or ''} | "
                     f"{', '.join(sorted(rd['weights']))} | {_n(rd['network_inputs']) if rd['noted'] else 'not noted'} | "
                     f"{_n(by.get('network_outputs')) if rd['noted'] else ''} | {_n(by.get('measure')) if rd['noted'] else ''} | "
                     f"{_n(by.get('program')) if rd['noted'] else ''} | {_n(rd['numpy_passes'])} | "
                     f"{_lookups(rd)} | {_n(rd['entry_inputs']) if rd['noted'] else ''} |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="What the agent did with the network, round by round.")
    ap.add_argument("--run", required=True, help="a run folder")
    ap.add_argument("--json", help="write every number to this file")
    ap.add_argument("--replay", help="run the programs again with the record on, writing the records to this folder")
    ap.add_argument("--records", help="a replay's folder, to read the records from")
    ap.add_argument("--sandbox", default="landlock", help="the sandbox of a replay (default landlock)")
    ap.add_argument("--rounds", help="the rounds to replay, as 1,2,3 (default all)")
    ap.add_argument("--time-scale", type=float, default=3.0, help="a replayed program's time limit, in times its run's (default 3)")
    args = ap.parse_args(argv)
    if args.replay:
        rounds = [int(r) for r in args.rounds.split(",")] if args.rounds else None
        print(replay(Path(args.run), Path(args.replay), args.sandbox, rounds, time_scale=args.time_scale))
        return 0
    rep = run_behaviour(Path(args.run), Path(args.records) if args.records else None)
    print(f"# {rep['run_id']}: one forward pass is {_n(rep['macs_per_pass'])} multiply-adds of weights with other arrays"
          f" and {_n(rep['lookups_per_pass'])} places read out of the weights\n")
    print("\n".join(table(rep)))
    for rd in rep["rounds"]:
        if rd["found"]:
            print(f"\nRound {rd['round']}, how the agent says it found it:\n" + "\n".join("> " + s for s in rd["found"].splitlines()))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
