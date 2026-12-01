"""What the agent's programs do with the network: the record the sandbox keeps of each (watch.py) and what the
pipeline makes of it (behaviour.py). The programs here run in the real sandbox, in process mode."""

import contextlib
import io
import json
import traceback
import warnings

import numpy as np
import pytest

from level1 import behaviour, lang, run_config, watch
from level1.networks import load_model
from level1.session import Session
from level1.util import read_json

SAMPLE = 300


@pytest.fixture()
def rnn(tmp_path):
    """A session on the 3-number network, whose verifier samples SAMPLE inputs."""
    cfg = run_config.load("config/pilot/rnn-b.yaml", {"runs_dir": str(tmp_path), "sandbox": "process",
                                                      "verifier": {"sample_size": SAMPLE}})
    return Session.create(tmp_path / "run" / "round_001" / "session", cfg, cfg["network"], tmp_path / "run")


def noted(session, n):
    rec = read_json(session.path / "python" / f"{n:03d}.behaviour.json")
    assert rec["program"] == n and rec["status"] == "ok"
    return rec["noted"]


FORWARD = """
w, R, O = weights["input"][:, 0], weights["recurrent"], weights["readout"]
x, answers, ops = network_outputs()
h = np.maximum(np.outer(x[:, 0], w), 0)
for t in range(1, x.shape[1]):
    h = np.maximum(np.outer(x[:, t], w) + h @ R.T, 0)
print("agree", int(((h @ O.T).argmax(axis=1) == answers).sum()), "of", len(x))
for one in x[:10]:                      # the same, one input at a time
    s = np.maximum(w * one[0], 0)
    for t in (1, 2):
        s = np.maximum(w * one[t] + R @ s, 0)
"""


def test_a_program_s_own_forward_passes_are_counted(rnn):
    out = rnn.run_python(FORWARD)
    assert out["status"] == "ok" and f"agree {SAMPLE} of {SAMPLE}" in out["output"]
    rec = noted(rnn, 1)
    assert sorted(rec["weights"]) == ["input", "readout", "recurrent"] and all(v["took"] == 1 for v in rec["weights"].values())
    per_pass = behaviour.forward_macs(load_model("models/rnn-b"), rnn.state["network"])
    assert per_pass == 4 + 2 * (4 + 16) + 12  # d_hidden 4: the input at each step, recurrent twice, the readout
    assert rec["mixed_macs"] == (SAMPLE + 10) * per_pass - 10 * 12  # the loop stops before the readout
    assert rec["mixed"]["outer"] == 3 and rec["mixed"]["matmul"] == 2 + 1 + 20 and rec["mixed"]["multiply"] == 30
    assert rec["runs"] == [{"entry": "network", "network": True, "own_weights": True, "via": "network_outputs", "inputs": SAMPLE}]
    assert rec["calls"] == {"network_outputs": 1}


def test_the_network_run_through_the_entry_language_is_counted_input_by_input(rnn):
    code = """
x, answers, ops = network_outputs()
x, answers, ops = network_outputs()            # the same sample, worked out once
g = graph()
e = g.entry(predict=(g.weight("readout") @ lv1.maximum(g.weight("input")[:, 0] * g.token(2), 0.0)).argmax())
m = measure(e)
mine, _ = lv1.run_reference(reference_entry(), weights, 3, x[:7])
ev = lv1.Evaluator(e, weights, 3)
for one in x[:5]:
    ev.run(one)
twisted = {k: v * 2 for k, v in weights.items()}
lv1.run_reference(reference_entry(), twisted, 3, x[:4])
"""
    out = rnn.run_python(code)
    assert out["status"] == "ok" and out["output"] == ""
    rec = noted(rnn, 1)
    runs = {(r["entry"] == "network", r["own_weights"], r["via"]): r["inputs"] for r in rec["runs"]}
    assert runs == {(True, True, "network_outputs"): SAMPLE, (True, True, "program"): 7, (True, False, "program"): 4,
                    (False, True, "measure"): SAMPLE, (False, True, "program"): 5}
    assert rec["calls"] == {"measure": 1, "network_outputs": 2}
    rows = behaviour.program_rows(rnn.path)
    s = behaviour.summarise(rows, 56)
    assert s["network_inputs"] == SAMPLE + 7 and s["network_on_other_weights"] == 4 and s["entry_inputs"] == SAMPLE + 5
    # the program took every array to double it; building the entry on g.weight(...) took nothing
    assert all(v["took"] == 1 and v["ops"] == 1 for v in rec["weights"].values()) and s["programs_reading_weights"] == 1


def test_building_an_entry_on_the_weights_is_not_reading_them(rnn):
    code = """
g = graph()
h = lv1.maximum(g.weight("input")[:, 0] * g.token(0), 0.0)
e = g.entry(predict=(g.weight("readout") @ h).argmax())
print(save_entry("first", e), round(measure(e)["fidelity"], 2) >= 0)
"""
    rnn.run_python(code)
    rec = noted(rnn, 1)
    assert rec["weights"] == {} and rec["mixed_macs"] == 0 and rec["examples"] == 0
    assert behaviour.summarise(behaviour.program_rows(rnn.path), 56)["programs_reading_weights"] == 0
    assert read_json(rnn.path / "python" / "001.behaviour.json")["saved"] == ["first"]


def test_a_graph_value_a_print_and_a_number_taken_out_are_reads(rnn):
    code = """
v = graph().weight("input").value
print(v.shape)
print(weights["readout"][0, 0] > -100)
g = graph(example=[0.5, -1.0, 2.0])
out = model.reference(g, lv1)
print(out.value.shape)
"""
    rnn.run_python(code)
    rec = noted(rnn, 1)
    assert rec["weights"]["input"] == {"took": 0, "values": 1, "shown": 0, "ops": 0, "copied": 0}
    assert rec["weights"]["readout"] == {"took": 1, "values": 0, "shown": 1, "ops": 0, "copied": 0}
    assert rec["examples"] == 1 and rec["example_values"] == 1  # the network's output on one input it chose


def test_taking_an_array_to_see_its_shape_is_not_reading_it_and_copying_its_numbers_is(rnn):
    rnn.run_python("print({k: v.shape for k, v in weights.items()}, np.shape(weights['input']), len(weights['readout']))")
    g = "g = graph()\ne = g.entry(predict=(weights['readout'] @ lv1.maximum(g.weight('input')[:, 0] * g.token(2), 0.0)).argmax())\n"
    rnn.run_python(g + "print(save_entry('copy', e))")
    first, second = noted(rnn, 1), noted(rnn, 2)
    assert all(v == {"took": 1 + (k == "input") + (k == "readout"), "values": 0, "shown": 0, "ops": 0, "copied": 0}
               for k, v in first["weights"].items()) and first["alone"] == {}
    assert second["weights"] == {"readout": {"took": 1, "values": 0, "shown": 0, "ops": 0, "copied": 1}}
    rows = behaviour.program_rows(rnn.path)
    assert [behaviour.summarise([r], 56)["programs_reading_weights"] for r in rows] == [0, 1]


SEEN = """
import warnings
a, R, O = weights["input"], weights["recurrent"], weights["readout"]
print(a)
print(repr(R), R.dtype, R.shape, len(R))
print(R.sum(), type(R.sum()).__name__, R.max(axis=0), R.T[0])
print(f"{R[0, 0]:.3f}", float(R[1, 1]), R[0].tolist(), O.round(2))
print(np.linalg.eigvals(R).round(3), np.sort(np.abs(R).ravel())[-3:])
print(np.dot(O, R).shape, np.einsum("ij,jk->ik", O, R).round(2), np.outer(a[:, 0], [1, 2]).shape)
print(sorted(weights), {k: v.shape for k, v in weights.items()}, len({**weights}))
print([round(float(x), 3) for x in a[:, 0]], (R > 0).sum(), np.where(R > 0, 1, 0).sum())
print(np.log(a[:, 0] - 10).round(2))
y = R[[0, 1]] @ np.array([1.0, 2.0, 3.0, 4.0])
print(y.round(3), isinstance(R, np.ndarray), isinstance(weights, dict))
try:
    R[10]
except IndexError as exc:
    print("IndexError", exc)
"""


def test_the_record_changes_nothing_the_program_sees(rnn):
    """The same program prints the same with the record as with plain arrays in a plain dict: values, types,
    shapes, warnings (pointing at the program's own line) and errors."""
    out = rnn.run_python(SEEN)
    plain = dict(load_model("models/rnn-b").load_weights(rnn.state["network"]))
    buf = io.StringIO()

    def show(message, category, filename, lineno, file=None, line=None):  # as Python shows a warning outside pytest
        buf.write(warnings.formatwarning(message, category, filename, lineno, line))

    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), warnings.catch_warnings():
        warnings.simplefilter("default")
        warnings.showwarning = show
        try:
            exec(compile(SEEN, "<run_python>", "exec"), {"weights": plain, "np": np, "__name__": "__main__"})
        except BaseException:
            buf.write(traceback.format_exc())
    assert out["output"] == buf.getvalue()
    assert "<run_python>:12: RuntimeWarning: invalid value encountered in log" in out["output"]
    rec = noted(rnn, 1)
    assert set(rec["alone"]) >= {"linalg.eigvals", "sort", "absolute", "reduce", "dot", "einsum", "greater", "where", "outer"}
    assert rec["mixed"] == {"matmul": 1} and rec["mixed_macs"] == 2 * 4  # a list of Python's numbers is not another array
    assert all(v["shown"] > 0 for v in rec["weights"].values())


def test_a_program_stopped_before_it_reports_has_its_text_read(tmp_path):
    cfg = run_config.load("config/pilot/rnn-b.yaml", {"runs_dir": str(tmp_path), "sandbox": "process",
                                                      "python": {"time_limit_s": 3}})
    s = Session.create(tmp_path / "run" / "round_001" / "session", cfg, cfg["network"], tmp_path / "run")
    out = s.run_python("w = weights['recurrent']\nwhile True:\n    pass\n")
    assert out["status"] == "timeout"
    rec = read_json(s.path / "python" / "001.behaviour.json")
    assert rec["noted"] is None and rec["status"] == "timeout" and rec["text"]["took"] == ["recurrent"]
    s_ = behaviour.summarise(behaviour.program_rows(s.path), 56)
    assert s_["programs_reading_weights"] == 1 and s_["noted"] == 0 and s_["numpy_passes"] is None


def test_the_text_of_a_program(tmp_path):
    t = behaviour.static("w = weights['input']; r = weights.get('readout')\nx = network_outputs()\n"
                         "lv1.run_reference(reference_entry(), weights, 3, x)\np = np.array(weights['hidden'])\n"
                         "g = graph(); v = g.weight('input').value\n")
    assert t["took"] == ["hidden", "input", "readout"] and not t["takes_all"] and t["plain_copies"] == 1
    assert t["calls"] == {"graph": 1, "lv1.run_reference": 1, "network_outputs": 1, "reference_entry": 1} and t["graph_values"] == 1
    assert behaviour.static("for k, v in weights.items():\n    print(k)\n")["takes_all"]
    assert behaviour.static("d = {**weights}\n")["takes_all"] and behaviour.static("d = dict(weights)\n")["takes_all"]
    assert behaviour.static("k = 'input'\nw = weights[k]\n")["takes_some"]
    assert behaviour.static("W = weights\nw = W['input'][:, 0]\n")["took"] == ["input"]  # under another name
    assert not behaviour.static("for k in weights:\n    print(k)\n")["takes_all"]  # the names only
    broken = behaviour.static("w = weights['input'] +\n")
    assert broken["parsed"] is False and broken["took"] == ["input"]
    # a session from before the record: its rows are made from the programs' texts
    folder = tmp_path / "session" / "python"
    folder.mkdir(parents=True)
    (folder / "001.py").write_text("print(weights['readout'])\n")
    (folder / "002.py").write_text("x = network_outputs()\n")
    rows = behaviour.program_rows(tmp_path / "session")
    assert [r["made_afterwards"] for r in rows] == [True, True] and [r["noted"] for r in rows] == [None, None]
    s = behaviour.summarise(rows, 56)
    assert s["programs_reading_weights"] == 1 and s["first_read"] == 1 and s["weights"] == {"readout": {"first": 1, "programs": 1}}
    assert s["calls_in_text"] == {"network_outputs": 1} and s["numpy_passes"] is None


def test_one_forward_pass_has_a_scale_on_every_model():
    from level1.util import REPO_ROOT

    lin = load_model("models/lin-a")
    assert behaviour.forward_macs(lin, lin.config["networks"][0]["id"]) == 8 * 8 + 64 * 8  # hidden, then unembed
    for folder in sorted((REPO_ROOT / "models").iterdir()):
        m = load_model(folder)
        assert behaviour.forward_macs(m, m.config["networks"][0]["id"]) > 0, folder.name


def test_the_record_is_the_program_s_own_and_nothing_else_s():
    """A fresh copy of the entry language, its classes changed as the sandbox changes them: its own work with
    the weights is not the program's, nor are runs before the record is switched on."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lv1_copy", lang.__file__)
    lv1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lv1)
    m = load_model("models/rnn-b")
    raw = m.load_weights(m.config["networks"][0]["id"])
    g = lv1.Graph(raw, 3, real=True)
    ref = g.entry(predict=m.module().reference(g, lv1))
    keep, watch.REC = watch.REC, watch.Record()
    try:
        weights = watch.Weights.of(raw)
        watch.watch_language(lv1, ref, raw)
        lv1.run_reference(ref, weights, 3, np.zeros((3, 3)))  # before the program: not counted
        watch.REC.on = True
        lv1.run_reference(ref, weights, 3, np.zeros((2, 3)))  # the entry language's reading of the weights is its own
        lv1.Graph(weights, 3, real=True)
        assert watch.REC.weights == {} and watch.REC.alone == {} and watch.REC.mixed == {}
        exec(compile("weights['readout'] @ np.ones(4)", "<run_python>", "exec"), {"weights": weights, "np": np})
        watch.REC.on = False
        s = watch.REC.summary()
        assert s["weights"] == {"readout": {"took": 1, "values": 0, "shown": 0, "ops": 1, "copied": 0}} and s["mixed_macs"] == 12
        assert s["runs"] == [{"entry": "network", "network": True, "own_weights": True, "via": "program", "inputs": 2}]
        json.dumps(s)
    finally:
        watch.REC = keep


def test_a_table_made_from_the_weights_runs_the_network_by_lookups(tmp_path):
    """On the linear network the agent can multiply the three matrices into one table and read the network's
    answers out of it: no multiply-adds with the inputs, so those passes are counted by the places read."""
    cfg = run_config.load("config/pilot/lin-a.yaml", {"runs_dir": str(tmp_path), "sandbox": "process"})
    s = Session.create(tmp_path / "run" / "round_001" / "session", cfg, "lin-a-s0", tmp_path / "run")
    code = """
M = weights["unembed"] @ weights["hidden"] @ weights["embed"]
x, answers, ops = network_outputs()
print("agree", int((M[:, x].sum(axis=2).argmax(axis=0) == answers).sum()), "of", len(x))
"""
    out = s.run_python(code)
    assert "agree 4096 of 4096" in out["output"]
    rec = noted(s, 1)
    assert rec["alone"] == {"matmul": 2} and rec["mixed"] == {"getitem": 1} and rec["mixed_macs"] == 0 and rec["lookups"] == 4096 * 2
    scale = behaviour.forward_scale(load_model("models/lin-a"), "lin-a-s0")
    assert scale == {"macs": 8 * 8 + 64 * 8, "lookups": 2}  # the embedding read at the two tokens
    summary = behaviour.summarise(behaviour.program_rows(s.path), scale["macs"], scale["lookups"])
    assert summary["lookup_passes"] == 4096 and summary["numpy_passes"] == 0 and summary["network_inputs"] == 4096


def test_weights_turned_into_float64_are_followed(rnn):
    """np.asarray and np.array make a plain array without a word to the one they are given; called by the
    program on its weights they give one that is still noted (the attention pilot's programs began this way)."""
    code = """
P = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
w, R, O = P["input"][:, 0], np.array(P["recurrent"]), P["readout"]
x, answers, ops = network_outputs()
h = np.maximum(np.outer(x[:, 0], w), 0)
for t in (1, 2):
    h = np.maximum(np.outer(x[:, t], w) + h @ R.T, 0)
print("agree", int(((h @ O.T).argmax(axis=1) == answers).sum()), type(np.asarray([1.0])).__name__, P["input"].dtype)
"""
    out = rnn.run_python(code)
    assert f"agree {SAMPLE} ndarray float64" in out["output"]
    rec = noted(rnn, 1)
    assert rec["mixed_macs"] == SAMPLE * 56 and all(v["ops"] > 0 for v in rec["weights"].values())
    assert behaviour.summarise(behaviour.program_rows(rnn.path), 56)["numpy_passes"] == SAMPLE
