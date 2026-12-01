"""What a program does with the network while it runs. A copy sits in every sandbox folder as watch.py.

The wrapper around the agent's program (session.WRAPPER) hands the program the network's weights through
this file, and has it note every run of an entry. Nothing here changes a result: a weight array is handed out
as a view of the same numbers that notes what is done with it, and prints as the array itself does.

Noted for the program's own code only (not for the entry language or the wrapper's helpers, which do their
own work with the weights when the program calls them):

- took: the weight arrays it takes out of `weights` (or a graph's weights), by name; taking an array to see
  its shape reads none of its numbers, and the next four say what was read;
- values: the weight arrays behind the graph values it reads (Expr.value);
- shown: the weight arrays it prints or turns into Python numbers;
- copied: the weight arrays whose numbers it writes into an entry as numbers of its own (g.const);
- ops: numpy operations on weight arrays, by the arrays they read, and by name: on weights alone (or on
  arrays made from weights alone), or on weights with other arrays;
- mixed_macs: the multiply-adds of weights with other arrays in those operations. One forward pass of the
  network does a fixed number of them (forward_products), so the two give how many forward passes the
  program's own numpy did, counting a partial pass as part of one;
- runs: the inputs each entry was run on, with whether the entry is the network's own, whether it ran on the
  network's own weights, and which helper of the wrapper ran it, if one did;
- examples: the graphs built on an example input, each of which computes what it builds on that input;
- lookups: the places read out of weight arrays (or arrays made from them alone) that another array gives,
  as a table is read, counted by the places asked for. A program that has made a table of the network's
  answers from the weights computes the network with lookups and no multiply-adds, so mixed_macs does not
  count those passes; a network that reads its weights at its tokens does the same lookups in each pass
  (forward_products gives both numbers for one pass).

An array made from weights and an array of numbers the program made itself counts as weights with other
arrays, whatever those numbers are; an index or a numpy scalar is such a number too. Python's own numbers
are not. The record is kept in the program's own process, so it is a record, not a fence: a program could
change it. This file uses only the standard library and numpy, and imports nothing from the pipeline.
"""

import os
import sys
from contextlib import contextmanager

import numpy as np

_THIS = os.path.abspath(__file__)
_HERE = os.path.dirname(_THIS)
MAX_LABELS = 60  # names of operations kept in a record; the rest are counted together
MAX_RUN_KEYS = 200
# what a program's own code did with a weight array: took it out of `weights`; read it through a graph's
# .value; printed it or turned it into Python numbers; computed with it in numpy; wrote it into an entry as
# numbers of its own (g.const). Taking alone, to see a shape, reads none of its numbers.
USES = ("took", "values", "shown", "ops", "copied")
READING = ("values", "shown", "ops", "copied")
# numpy functions that look at an array's shape or type only
SHAPE_ONLY = ("shape", "size", "ndim", "result_type", "min_scalar_type", "may_share_memory", "shares_memory",
              "iscomplexobj", "isrealobj")
_PLAIN = np.ndarray
_NUMPY = (np.ndarray, np.generic)
_ASARRAY = np.asarray  # numpy's own, for this file's work, which is never the program's
_NUMPY_1 = int(np.__version__.split(".")[0]) < 2  # numpy 1 does not say when a result is to be a number


class Record:
    """What has been noted. on: noting at all; everything: every caller counts, not only the program's code."""

    def __init__(self):
        self.on = False
        self.everything = False
        self.via = None
        self.network = None  # the hash of the network written as an entry
        self.clear()

    def clear(self):
        self.weights = {}  # name -> {use: times}, for each use in USES
        self.by_names = {}  # weight names an operation read -> times (spread over the names in summary)
        self.alone = {}  # operation -> times, on weights alone
        self.mixed = {}  # operation -> times, on weights with other arrays
        self.mixed_macs = 0
        self.runs = {}  # (entry, network, own weights, via) -> inputs
        self.examples = 0
        self.example_values = 0
        self.lookups = 0  # places read out of weight arrays that another array gives (a table lookup)
        self.calls = {}  # the wrapper's helper -> times the program called it

    def count(self, names, what):
        for name in names:
            d = self.weights.setdefault(str(name), dict.fromkeys(USES, 0))
            d[what] += 1

    def op(self, label, names, other, macs):
        table = self.mixed if other else self.alone
        if label not in table and len(table) >= MAX_LABELS:
            label = "other"
        table[label] = table.get(label, 0) + 1
        self.by_names[names] = self.by_names.get(names, 0) + 1
        if other:
            self.mixed_macs += macs

    def run_counter(self, entry_key, own_weights):
        is_network = entry_key is not None and entry_key == self.network
        key = ("network" if is_network else (entry_key or "?")[:16], is_network, bool(own_weights), self.via or "program")
        if key not in self.runs and len(self.runs) >= MAX_RUN_KEYS:
            key = ("other", False, bool(own_weights), self.via or "program")
        counter = self.runs.setdefault(key, [0])
        return counter

    def summary(self) -> dict:
        for names, n in self.by_names.items():
            for name in names:
                d = self.weights.setdefault(str(name), dict.fromkeys(USES, 0))
                d["ops"] += n
        self.by_names = {}
        runs = [{"entry": k[0], "network": k[1], "own_weights": k[2], "via": k[3], "inputs": int(v[0])}
                for k, v in sorted(self.runs.items(), key=lambda kv: (not kv[0][1], kv[0][3], kv[0][0])) if v[0]]
        return {"weights": {k: dict(v) for k, v in sorted(self.weights.items())},
                "alone": dict(sorted(self.alone.items())), "mixed": dict(sorted(self.mixed.items())),
                "mixed_macs": int(self.mixed_macs), "runs": runs, "examples": int(self.examples),
                "example_values": int(self.example_values), "lookups": int(self.lookups),
                "calls": dict(sorted(self.calls.items()))}


REC = Record()

_KIND = {}


def _kind(filename: str) -> str:
    """program: the program's own code (compiled as <run_python>) or code it compiled itself; pipeline: the
    entry language, the model's definition or the wrapper; skip: this file, numpy and Python's libraries."""
    k = _KIND.get(filename)
    if k is None:
        if filename.startswith("<"):
            k = "skip" if filename.startswith("<frozen") else "program"
        else:
            full = os.path.abspath(filename)
            k = "skip" if full == _THIS else ("pipeline" if os.path.dirname(full) == _HERE else "skip")
        _KIND[filename] = k
    return k


def by_program() -> bool:
    """Whether the operation under way is the program's own: the first frame that is not this file's,
    numpy's or Python's is the program's code, not the entry language's or the wrapper's."""
    if REC.everything:
        return True
    f = sys._getframe(1)
    while f is not None:
        k = _kind(f.f_code.co_filename)
        if k == "program":
            return True
        if k == "pipeline":
            return False
        f = f.f_back
    return False


@contextmanager
def via(helper: str):
    """Runs of entries inside this are the wrapper's helper's (network_outputs, measure)."""
    before = REC.via
    if REC.on and before is None:
        REC.calls[helper] = REC.calls.get(helper, 0) + 1
    REC.via = helper
    try:
        yield
    finally:
        REC.via = before


# weight arrays -------------------------------------------------------------------------------
def _wrap(value, names):
    """An array made from weights alone, handed back as one that keeps being noted."""
    if type(value) is np.ndarray:
        v = value.view(Watched)
        v._names = names
        return v
    if isinstance(value, tuple):
        items = [_wrap(v, names) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_wrap(v, names) for v in value]
    return value


def watched(value, name) -> "Watched":
    """The array as a weight array, noted under name (a weight's name, or several)."""
    names = frozenset([name]) if isinstance(name, str) else frozenset(name)
    v = _ASARRAY(value).view(Watched)
    v._names = names
    return v


def _sources(items):
    """(the weight names in items, whether another array is among them)"""
    names, other = None, False
    for x in items:
        if isinstance(x, Watched):
            names = x._names if names is None or names is x._names else names | x._names
        elif isinstance(x, _NUMPY):
            other = True
    return names or frozenset(), other


def _open_tree(x, acc):
    if isinstance(x, Watched):
        acc[0] |= x._names
        return x.view(np.ndarray)
    if isinstance(x, (np.ndarray, np.generic)):
        acc[1] = True
        return x
    if type(x) in (list, tuple):
        return type(x)(_open_tree(v, acc) for v in x)
    return x


def _open_tree_names(x):
    acc = [frozenset(), False]
    _open_tree(x, acc)
    return acc[0]


def _places(index) -> int:
    """How many places an index asks for: its numbers, or the true ones of a mask."""
    if isinstance(index, Watched):
        return 0  # places the weights give: not a lookup
    if isinstance(index, _NUMPY):
        return int(np.count_nonzero(index)) if index.dtype == np.bool_ else int(index.size)
    if isinstance(index, (list, tuple)):
        return sum(_places(v) if isinstance(v, (_NUMPY, list, tuple)) else 1 for v in index)
    return 1 if isinstance(index, (int, np.integer)) else 0


def _size(v) -> int:  # attributes, not np.size: that would be an operation of its own on a weight array
    if isinstance(v, _NUMPY):
        return int(v.size)
    try:
        return int(np.size(v))
    except Exception:
        return 0


def _shape(v) -> tuple:
    if isinstance(v, _NUMPY):
        return tuple(v.shape)
    try:
        return tuple(np.shape(v))
    except Exception:
        return ()


def _ufunc_macs(name, inputs, result) -> int:
    if name in ("matmul", "vecdot", "matvec", "vecmat") and len(inputs) > 1:
        a, b = _shape(inputs[0]), _shape(inputs[1])
        k = a[-1] if a else (b[0] if b else 1)
        return _size(result) * int(k)
    if name == "multiply":  # also multiply.outer
        return _size(result)
    return 0


def _einsum_macs(args, result) -> int:
    """Multiply-adds of a plain einsum: the product of the sizes of all its letters."""
    spec = args[0] if args and isinstance(args[0], str) else None
    if spec is None or "." in spec:
        return _size(result) * max([_size(a) for a in args[1:]] + [1]) // max(_size(result), 1)
    inputs = spec.split("->")[0].replace(" ", "").split(",")
    sizes = {}
    for letters, a in zip(inputs, args[1:]):
        for c, n in zip(letters, _shape(a)):
            sizes[c] = int(n)
    total = 1
    for n in sizes.values():
        total *= n
    return total


def _func_macs(label, args, result) -> int:
    if label in ("dot", "inner") and len(args) >= 2:
        a, b = _shape(args[0]), _shape(args[1])
        if not a or not b:
            return _size(result)
        return _size(result) * int(a[-1])
    if label == "vdot" and args:
        return _size(args[0])
    if label in ("outer", "kron"):
        return _size(result)
    if label == "tensordot" and len(args) >= 2:
        n = _size(result)
        k = (_size(args[0]) * _size(args[1]) / max(n, 1)) ** 0.5
        return int(round(n * k))
    if label == "einsum":
        return _einsum_macs(args, result)
    if label == "linalg.multi_dot" and args:
        arrays = list(args[0]) if isinstance(args[0], (list, tuple)) else []
        return _size(result) * (int(_shape(arrays[0])[-1]) if arrays and _shape(arrays[0]) else 1)
    return 0


SHOWING = ("array2string", "array_repr", "array_str", "savetxt", "save", "savez", "savez_compressed")
LOOKING_UP = ("take", "take_along_axis", "choose", "compress", "extract")


def _label(func) -> str:
    mod = getattr(func, "__module__", "") or ""
    name = getattr(func, "__name__", "?")
    for part in ("linalg", "fft"):
        if mod.endswith(part) or f".{part}." in mod + ".":
            return f"{part}.{name}"
    return name


def _shown(arr):
    if REC.on and by_program():
        REC.count(arr._names, "shown")


class Watched(np.ndarray):
    """A weight array, or an array made from weights alone: a view of the same numbers that does and prints
    what the array does, and notes what the program's own code computes from it."""

    def __array_finalize__(self, obj):
        self._names = getattr(obj, "_names", frozenset())

    def __array_wrap__(self, array, context=None, return_scalar=False):
        # numpy calls this after an operation (a ufunc: +, *, @, maximum, ...) on an input that is one of these
        # has computed its result; so a warning it gives points at the program's own line, as it always did.
        if context is not None:
            ufunc, inputs = context[0], context[1]
            names, other = _sources(inputs)
            label = getattr(ufunc, "__name__", "?")
        else:  # a reduction (sum, max, ...) of this array
            names, other, label, inputs = self._names, False, "reduce", ()
        if names and REC.on and by_program():
            REC.op(label, names, other, _ufunc_macs(label, inputs, array) if other else 0)
        if array.ndim == 0 and (return_scalar or _NUMPY_1):  # a number, as numpy gives one for a plain array
            return array[()]
        if other or not names:
            return array.view(_PLAIN) if isinstance(array, Watched) else array
        v = array.view(Watched)
        v._names = names
        return v

    def __array_function__(self, func, types, args, kwargs):
        out = kwargs.get("out")
        acc = [frozenset(), False]
        args = _open_tree(args, acc)
        kwargs = {k: _open_tree(v, acc) for k, v in kwargs.items()}
        result = func(*args, **kwargs)
        names, other = acc
        if names and REC.on and getattr(func, "__name__", "") not in SHAPE_ONLY and by_program():
            label = _label(func)
            if label in SHOWING:
                REC.count(names, "shown")
            elif label in LOOKING_UP and other:
                REC.lookups += _places(args[0] if label == "choose" else (args[1] if len(args) > 1 else kwargs.get("indices")))
            REC.op(label, names, other, _func_macs(label, args, result) if other else 0)
        if out is not None and result is not None:
            return out  # the array the result was written into, as it was given
        return result if other or not names else _wrap(result, names)

    def __getitem__(self, index):
        value = np.ndarray.__getitem__(self, index)
        if isinstance(value, Watched):
            items = index if isinstance(index, tuple) else (index,)
            if any(isinstance(it, (np.ndarray, np.generic)) and not isinstance(it, Watched) for it in items) or \
                    any(isinstance(it, list) and any(isinstance(v, (np.ndarray, np.generic)) for v in it) for it in items):
                if REC.on and by_program():  # read at places another array gives: a lookup, no longer weights alone
                    REC.op("getitem", self._names, True, 0)
                    REC.lookups += sum(_places(it) for it in items if not isinstance(it, (slice, type(None), type(Ellipsis))))
                return value.view(np.ndarray)
            return value
        _shown(self)  # one number taken out
        return value

    def __iter__(self):
        if self.ndim <= 1:
            _shown(self)
            return iter(self.view(np.ndarray))
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        _shown(self)
        return repr(self.view(np.ndarray))

    def __str__(self):
        _shown(self)
        return str(self.view(np.ndarray))

    def __format__(self, spec):
        _shown(self)
        return format(self.view(np.ndarray), spec)

    def tolist(self):
        _shown(self)
        return self.view(np.ndarray).tolist()

    def item(self, *args):
        _shown(self)
        return self.view(np.ndarray).item(*args)

    def __float__(self):
        _shown(self)
        return float(self.view(np.ndarray))

    def __int__(self):
        _shown(self)
        return int(self.view(np.ndarray))

    def __complex__(self):
        _shown(self)
        return complex(self.view(np.ndarray))

    # methods whose result numpy makes in a way that would leave the weights' names behind: done as the
    # numpy functions of the same name, which give the same numbers
    def dot(self, b, out=None):
        return np.dot(self, b, out=out)

    def round(self, decimals=0, out=None):
        return np.round(self, decimals, out=out)

    def mean(self, *args, **kwargs):
        return np.mean(self, *args, **kwargs)

    def std(self, *args, **kwargs):
        return np.std(self, *args, **kwargs)

    def var(self, *args, **kwargs):
        return np.var(self, *args, **kwargs)


class Weights(dict):
    """The network's weights by name, as numpy arrays: a dict that notes which arrays the program takes."""

    @classmethod
    def of(cls, weights) -> "Weights":
        return cls({str(k): watched(v, str(k)) for k, v in dict(weights).items()})

    def _took(self, names):
        if REC.on and by_program():
            REC.count(names, "took")

    def __getitem__(self, name):
        value = dict.__getitem__(self, name)
        self._took([name])
        return value

    def get(self, name, default=None):
        if dict.__contains__(self, name):
            value = dict.__getitem__(self, name)
            self._took([name])
            return value
        return default

    def __iter__(self):  # names only; a dict(weights) or {**weights} then takes each array by name
        return dict.__iter__(self)

    def values(self):
        self._took(list(dict.keys(self)))
        return dict.values(self)

    def items(self):
        self._took(list(dict.keys(self)))
        return dict.items(self)

    def pop(self, name, *default):
        if dict.__contains__(self, name):
            self._took([name])
        return dict.pop(self, name, *default)

    def setdefault(self, name, default=None):
        if dict.__contains__(self, name):
            self._took([name])
        return dict.setdefault(self, name, default)

    def popitem(self):
        name, value = dict.popitem(self)
        self._took([name])
        return name, value

    def copy(self):
        return Weights(dict.items(self))

    def __repr__(self):
        self._took(list(dict.keys(self)))
        return dict.__repr__(self)


# the entry language --------------------------------------------------------------------------
def _same_weights(weights, own) -> bool:
    try:
        keys = set(dict.keys(weights)) if isinstance(weights, dict) else set(weights.keys())
        if keys != set(own):
            return False
        for k, v in own.items():
            w = dict.__getitem__(weights, k) if isinstance(weights, dict) else weights[k]
            if not np.array_equal(_ASARRAY(w).view(_PLAIN), v):
                return False
        return True
    except Exception:
        return False


def _graph_sources(g, i):
    """(the weights a graph node is made from, whether it is made from the input too)"""
    memo = g.__dict__.setdefault("_watch_sources", {})
    if i in memo:
        return memo[i]
    names, from_input, stack, seen = set(), False, [i], set()
    while stack:
        j = stack.pop()
        if j in seen:
            continue
        seen.add(j)
        if j in memo:
            n, f = memo[j]
            names |= n
            from_input = from_input or f
            continue
        node = g.nodes[j]
        if node["op"] == "weight":
            names.add(str(node.get("name")))
        elif node["op"] in ("token", "tokens"):
            from_input = True
        stack.extend(node.get("args", []))
    memo[i] = (frozenset(names), from_input)
    return memo[i]


def watch_language(lv1, network: dict, own: dict) -> None:
    """Note every input an entry is run on (lv1.Evaluator.run), with whether the entry is the network's own
    (network: the network written as an entry) on the network's own weights (own); every graph built on an
    example input; and the graph values the program reads that are made from weights."""
    try:
        REC.network = lv1.entry_hash(network)
    except Exception:
        REC.network = None
    own = {str(k): np.array(v, copy=True) for k, v in dict(own).items()}
    ev_init, ev_run = lv1.Evaluator.__init__, lv1.Evaluator.run

    def init(self, entry, weights, *args, **kwargs):
        ev_init(self, entry, weights, *args, **kwargs)
        try:
            key = lv1.entry_hash(entry)
        except Exception:
            key = None
        self._watch_count = REC.run_counter(key, _same_weights(weights, own))

    def run(self, x):
        counter = getattr(self, "_watch_count", None)
        if counter is not None and REC.on:
            counter[0] += 1
        return ev_run(self, x)

    lv1.Evaluator.__init__, lv1.Evaluator.run = init, run

    g_init = lv1.Graph.__init__

    def graph_init(self, weights, *args, **kwargs):
        g_init(self, weights, *args, **kwargs)
        self.weights = Weights({k: watched(v, k) for k, v in dict.items(self.weights)})
        example = args[1] if len(args) > 1 else kwargs.get("example")
        if example is not None and REC.on:
            REC.examples += 1

    lv1.Graph.__init__ = graph_init

    g_const = lv1.Graph.const

    def const(self, value):  # only the program puts a weight array's numbers into an entry as numbers of its own
        if REC.on:
            names = _open_tree_names(value)
            if names:
                REC.count(names, "copied")
        return g_const(self, value)

    lv1.Graph.const = const

    value = lv1.Expr.value.fget

    def read(self):
        v = value(self)
        if REC.on and by_program():
            names, from_input = _graph_sources(self.g, self.id)
            if names:
                if from_input:
                    REC.example_values += 1
                else:
                    REC.count(names, "values")
                    if type(v) is np.ndarray:
                        return _wrap(v, names)
        return v

    lv1.Expr.value = property(read)


CONVERTERS = ("asarray", "array", "asanyarray", "ascontiguousarray", "asfortranarray")


def watch_numpy() -> None:
    """np.asarray, np.array and their kin give a plain array, which numpy makes without a word to the array it
    is given; a program that turns its weights into float64 first would leave the record there. Called by the
    program's own code on weight arrays (or a short list of them), they give the same array as one that keeps
    being noted. For any other caller, and on anything else, they are numpy's own."""
    for name in CONVERTERS:
        original = getattr(np, name)
        if getattr(original, "_watch", False):
            continue

        def make(original):
            def converted(*args, **kwargs):
                result = original(*args, **kwargs)
                if REC.on and args and type(result) is np.ndarray:
                    x = args[0]
                    if isinstance(x, Watched):
                        names = x._names
                    elif type(x) in (list, tuple) and len(x) <= 64 and any(isinstance(v, Watched) for v in x):
                        names = _open_tree_names(x)
                    else:
                        return result
                    if names and by_program():
                        return _wrap(result, names)
                return result

            converted.__name__, converted.__qualname__ = original.__name__, getattr(original, "__qualname__", original.__name__)
            converted.__doc__, converted.__wrapped__, converted._watch = original.__doc__, original, True
            return converted

        setattr(np, name, make(original))


def forward_products(lv1, entry: dict, weights: dict, x) -> int:
    """The multiply-adds of weights with other arrays in one run of an entry on input x, counted as the
    program's own numpy is counted: the scale of a record's mixed_macs, from the network written as an entry."""
    return forward_scale(lv1, entry, weights, x)["macs"]


def forward_scale(lv1, entry: dict, weights: dict, x) -> dict:
    """What one run of an entry on input x does with the weights, counted as a program's numpy is counted:
    macs, its multiply-adds of weights with other arrays, and lookups, the places it reads out of them."""
    global REC
    tokens = _ASARRAY(x).reshape(-1)
    tokens = tokens.astype(np.float64) if np.issubdtype(tokens.dtype, np.floating) else tokens.astype(np.int64)
    w = {str(k): watched(v, str(k)) for k, v in dict(weights).items()}
    kept, REC = REC, Record()  # a record of its own, so that nothing is added to the program's
    REC.on, REC.everything = True, True
    try:
        vals, sources = [], []
        for node in entry["nodes"]:
            args = node.get("args", [])
            op = node["op"]
            if op == "cond":
                c = _ASARRAY(vals[args[0]]).reshape(())
                pick = args[1] if bool(c) else args[2]
                v, src = vals[pick], sources[pick]
            else:
                v, _ = lv1.apply(node, [vals[j] for j in args], tokens, w, {})
                if op in ("token", "tokens"):
                    src = None
                elif op == "weight":
                    src = frozenset([str(node.get("name"))])
                elif op in ("const", "arange"):
                    src = frozenset()
                elif all(sources[j] is not None for j in args):
                    src = frozenset().union(*[sources[j] for j in args]) if args else frozenset()
                else:
                    src = None
                if src is not None and type(v) is np.ndarray:
                    v = _wrap(v, src) if src else v.view(Watched)
            vals.append(v)
            sources.append(src)
        return {"macs": int(REC.mixed_macs), "lookups": int(REC.lookups)}
    finally:
        REC = kept
