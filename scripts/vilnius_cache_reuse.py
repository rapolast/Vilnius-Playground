"""Which cached layers can a server code change reach? (Vilnius: "Reuse old cache in pre-bakes", 2026-12-17)

The revisit cache has ONE code key for every layer (revisit.code_key: every server module any layer imports, ~329 of
~395 files), so an edit of intersection code also re-keys the trees, far tiles and terrain blocks. This tool tells, per
layer, whether the changed functions can be reached from that layer's builder. Read-only: it changes no key, no
cache item and no server file. scripts\\ is not in the cache key.

  python scripts\\vilnius_cache_reuse.py snapshot            # remember the server code now (cache\\vilnius_reuse)
  python scripts\\vilnius_cache_reuse.py report              # what changed since the last snapshot, per layer
  python scripts\\vilnius_cache_reuse.py report --base git:HEAD
  python scripts\\vilnius_cache_reuse.py report --json out.json

Verdicts are conservative: a call the tool cannot resolve (obj.method(...)) counts every method of that name in
any class, and a change outside functions (a constant, an import) counts for every function of its module. So
"not affected" means no path was found even with that over-approximation; "affected" may be a false alarm.
Server snapshots are also taken by vilnius_earthd.py at each start (VILNIUS_CODE_SNAPSHOT=off: none).
"""
import argparse
import ast
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SERVER = os.path.join(REPO, "server")
ROOT = os.path.dirname(REPO) if os.path.exists(os.path.join(os.path.dirname(REPO), "run_vilnius.bat")) else REPO


def store_dir():
    cache = os.environ.get("BNGE_CACHE_DIR") or os.path.join(ROOT, "cache")
    return os.path.join(cache, "vilnius_reuse")


# Each layer's builder entry points (module.function); the cache kind(s) in brackets.
LAYERS = {
    "road tiles [roadsg]": ["blockworker.prebuild_geo", "blockworker._geo_content", "blockworker._write_geo_content"],
    "road skins [rskin]": ["blockworker.prebuild_geo_skin", "blockworker._geo_skin_build", "blockworker._geo_skin"],
    "sign tiles [signs]": ["blockworker._signs_tile"],
    "tree geotiles [vegg]": ["blockworker._veg_geo", "blockworker._veg"],
    "tree cells [cache\\vegetation]": ["vegetation.Vegetation"],
    "far tiles [far, fargeo, farfin]": ["blockworker._far_tile_", "blockworker._far_geometry",
                                         "blockworker._far_global_tile", "blockworker.far_global_geometry"],
    "far buildings/bridges [bldfar, bldsky, brfar]": ["blockworker.far_buildings_tile", "blockworker.skyline_tile",
                                                        "blockworker.far_bridge_tile", "blockworker._far_geo_build"],
    "terrain blocks [cache\\blocks]": ["blockworker._build"],
    "AI road graph [navgraph]": ["blockworker.navgraph"],
}
# Layers whose key also holds earthd.py's bytes (blockcache._code_id)
EARTHD_KEYED = ("terrain blocks [cache\\blocks]",)

MODULE = "<module>"
CTORS = ("__init__", "__new__", "__post_init__", "__call__")
# obj.name(...) with one of these names is taken as a built-in container/str/file call, not a server method (else every
# class's add() or get() is reached from everywhere). A server method of such a name is only reached by self.name.
BUILTIN_METHODS = frozenset(n for t in (list, dict, set, str, bytes, tuple, frozenset, bytearray) for n in dir(t)
                            if not n.startswith("_")) | {"read", "write", "close", "flush", "seek", "tell", "result",
                                                         "submit", "done", "cancel", "acquire", "release", "wait",
                                                         "set", "is_set", "put", "get_nowait", "join", "start", "run"}
# Modules that make keys, not content: walking into them reaches every data key's module (revisit.code_key imports
# vilniusprops, vilniuscafes ...), which changes keys only (that is the problem this tool works around)
KEY_ONLY = {"revisit", "revisitpack", "blockcache"}


# ---- sources ----------------------------------------------------------------------------------------------------------

def read_tree(server=SERVER):
    out = {}
    for n in sorted(os.listdir(server)):
        if n.endswith(".py"):
            with open(os.path.join(server, n), "rb") as f:
                out[n] = f.read().replace(b"\r\n", b"\n")
    return out


def snapshot(label="", server=SERVER, quiet=False):
    """Keep the server sources now (content-addressed, gzip): manifest <t>.json {t, label, files: {name: sha1}}."""
    d = store_dir()
    os.makedirs(os.path.join(d, "blobs"), exist_ok=True)
    os.makedirs(os.path.join(d, "manifests"), exist_ok=True)
    files = {}
    for n, data in read_tree(server).items():
        h = hashlib.sha1(data).hexdigest()
        files[n] = h
        p = os.path.join(d, "blobs", h + ".gz")
        if not os.path.exists(p):
            tmp = f"{p}.{os.getpid()}.tmp"
            with gzip.open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, p)
    last = latest_manifest()
    if last is not None and last["files"] == files:
        if not quiet:
            print(f"snapshot: unchanged since {time.strftime('%Y-%m-%d %H:%M', time.localtime(last['t']))}")
        return last
    t = time.time()
    m = {"t": t, "label": label, "files": files}
    with open(os.path.join(d, "manifests", f"{int(t * 1000)}.json"), "w", encoding="utf-8") as f:
        json.dump(m, f)
    if not quiet:
        print(f"snapshot: {len(files)} server files kept ({label or 'no label'})")
    return m


def manifests():
    d = os.path.join(store_dir(), "manifests")
    out = []
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        try:
            with open(os.path.join(d, n), encoding="utf-8") as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            pass
    return out


def latest_manifest(before=None):
    ms = [m for m in manifests() if before is None or m["t"] <= before]
    return ms[-1] if ms else None


def manifest_tree(m):
    out = {}
    for n, h in m["files"].items():
        with gzip.open(os.path.join(store_dir(), "blobs", h + ".gz"), "rb") as f:
            out[n] = f.read()
    return out


def git_tree(rev):
    import io
    import tarfile
    data = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", rev, "server"], capture_output=True,
                          check=True).stdout
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".py") and m.name.count("/") == 1:
                out[os.path.basename(m.name)] = tf.extractfile(m).read().replace(b"\r\n", b"\n")
    return out


# ---- symbols ----------------------------------------------------------------------------------------------------------

def _dump(node):
    return hashlib.sha1(ast.dump(node, include_attributes=False).encode()).hexdigest()


def symbols(src):
    """{symbol: hash}: every function and method ("f", "C.m"), each class's own body outside its methods ("C"), and the
    module's statements outside them (MODULE). None: the file does not parse."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    out, rest = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = _dump(node)
        elif isinstance(node, ast.ClassDef):
            body = []
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{sub.name}"] = _dump(sub)
                else:
                    body.append(sub)
            out[node.name] = hashlib.sha1((node.name + "".join(_dump(b) for b in body)
                                           + "".join(_dump(b) for b in node.bases)).encode()).hexdigest()
        else:
            rest.append(node)
    out[MODULE] = hashlib.sha1("".join(_dump(n) for n in rest).encode()).hexdigest()
    return out


def changed_symbols(old, new):
    """{(module, symbol)} changed, added or removed between two trees {file: bytes}."""
    out = set()
    for n in sorted(set(old) | set(new)):
        if old.get(n) == new.get(n):
            continue
        mod = n[:-3]
        a = symbols(old[n]) if n in old else {}
        b = symbols(new[n]) if n in new else {}
        if a is None or b is None:
            out.add((mod, "*"))
            continue
        for s in set(a) | set(b):
            if a.get(s) != b.get(s):
                out.add((mod, s))
    return out


# ---- call graph -------------------------------------------------------------------------------------------------------

class Index:
    """Every server module's functions and what each one names: local functions, imported names, module.attr."""

    def __init__(self, tree):
        self.defs = {}          # (mod, sym) -> refs set
        self.by_name = {}       # bare function/method name -> {(mod, sym)}
        self.mods = set()
        for n, src in tree.items():
            mod = n[:-3]
            self.mods.add(mod)
            try:
                t = ast.parse(src)
            except SyntaxError:
                continue
            aliases, from_names = self._imports(t)
            for node in t.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._add(mod, node.name, node, aliases, from_names)
                elif isinstance(node, ast.ClassDef):
                    methods = []
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self._add(mod, f"{node.name}.{sub.name}", sub, aliases, from_names, cls=node.name)
                            methods.append((mod, f"{node.name}.{sub.name}"))
                    # a class named: its body and its constructors (other methods: reached by obj.name)
                    self.defs[(mod, node.name)] = {m for m in methods if m[1].split(".")[-1] in CTORS} | {(mod, MODULE)}

    def _imports(self, t):
        aliases, from_names = {}, {}
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for a in node.names:
                    aliases[a.asname or a.name.split(".")[0]] = a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for a in node.names:
                    from_names[a.asname or a.name] = (node.module.split(".")[0], a.name)
        return aliases, from_names

    def _add(self, mod, sym, node, aliases, from_names, cls=None):
        refs = {(mod, MODULE)}          # (its module's constants and imports)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id in from_names:
                    m, a = from_names[sub.id]
                    refs.add((m, a))
                    refs.add((m, MODULE))
                elif sub.id in aliases:
                    refs.add((aliases[sub.id], MODULE))
                else:
                    refs.add((mod, sub.id))
            elif isinstance(sub, ast.Attribute):
                base = sub.value
                if isinstance(base, ast.Name) and base.id in aliases:
                    refs.add((aliases[base.id], sub.attr))
                    refs.add((aliases[base.id], MODULE))
                elif isinstance(base, ast.Name) and base.id in ("self", "cls") and cls:
                    refs.add((mod, f"{cls}.{sub.attr}"))
                else:
                    refs.add(("?", sub.attr))       # (an object's method: any of that name)
        self.defs[(mod, sym)] = refs
        self.by_name.setdefault(sym.split(".")[-1], set()).add((mod, sym))

    def reach(self, entries):
        """Every (mod, sym) reachable from entries (an over-approximation)."""
        seen, todo = set(), list(entries)
        while todo:
            s = todo.pop()
            if s in seen:
                continue
            seen.add(s)
            mod, sym = s
            if mod in KEY_ONLY:
                continue
            if mod == "?":          # (obj.name(...): every METHOD of that name; module functions are reached by
                if sym not in CTORS and sym not in BUILTIN_METHODS:                 # name or module.name)
                    todo.extend(k for k in self.by_name.get(sym, ()) if "." in k[1])
                continue
            if s in self.defs:
                todo.extend(self.defs[s])
            elif mod in self.mods and sym != MODULE:
                todo.extend(k for k in self.by_name.get(sym, ()) if k[0] == mod)
        return seen


_PRODUCES = re.compile(rb"\brevisit\.(?:key|load|store)\(|\b_revisit_tile\(")
_IMPORT = re.compile(rb"^[ \t]*(?:from[ \t]+([A-Za-z_]\w*)[\w.]*[ \t]+import\b|import[ \t]+([^#\n]+))", re.M)


def closure(tree):
    """The server files in the cache key (revisit.source_closure's rule, on bytes)."""
    srcs = {n[:-3]: d for n, d in tree.items()}
    todo = [m for m, d in srcs.items() if m != "revisit" and _PRODUCES.search(d)]
    seen = set()
    while todo:
        m = todo.pop()
        if m in seen or m not in srcs:
            continue
        seen.add(m)
        for a, b in _IMPORT.findall(srcs[m]):
            names = [a.decode()] if a else [p.strip().split(b" ")[0].split(b".")[0].decode() for p in b.split(b",")]
            for n in names:
                if n in srcs and n not in seen and n != "revisitpack":
                    todo.append(n)
    seen.add("revisit")
    return {f"{m}.py" for m in seen}


def layer_report(old, new):
    changed = changed_symbols(old, new)
    keyed = closure(new) | closure(old)
    idx = Index({n: d for n, d in new.items() if n in keyed})
    changed = {c for c in changed if f"{c[0]}.py" in keyed}
    out = {}
    for layer, entries in LAYERS.items():
        ents = [tuple(e.split(".", 1)) for e in entries]
        reach = idx.reach(ents)
        mods = {m for m, _ in reach}
        hits = sorted(c for c in changed if c in reach or (c[1] == "*" and c[0] in mods))
        if layer in EARTHD_KEYED and old.get("earthd.py") != new.get("earthd.py"):
            hits.append(("earthd", "(file: terrain block key)"))
        out[layer] = hits
    return changed, out


def generations_note():
    p = os.path.join(os.environ.get("BNGE_CACHE_DIR") or os.path.join(ROOT, "cache"), "revisit", "generations.json")
    try:
        with open(p, encoding="utf-8") as f:
            gens = sorted(json.load(f), key=lambda g: -g["t"])
    except (OSError, ValueError):
        return None
    if len(gens) < 2:
        return None
    a, b = gens[1], gens[0]
    return {"switches_same": a["switches"] == b["switches"], "code_same": a["code"] == b["code"],
            "newest": time.strftime("%Y-%m-%d %H:%M", time.localtime(b["t"])),
            "before": time.strftime("%Y-%m-%d %H:%M", time.localtime(a["t"]))}



# ---- generations: which code + data each kept generation was built from ----------------------------------------------
# The cache's own record (revisit generations.json) has only hashes. At each server start (vilnius_earthd.py wraps
# revisit.register) and each pre-warm run, this keeps beside it: the code key -> its server code snapshot (manifest
# time), the Vilnius data keys (code_key's other parts) and the build switches. A carry-forward reads it.

DATA_KEYS = ("vilniuscity", "vilniuslandmarks", "vilniusads", "vilniusprops", "vilniussigns", "vilniustrolley")


def data_keys():
    """The parts of revisit.code_key that are data, not code (needs the server on sys.path and its environment)."""
    out = {}
    for m in DATA_KEYS:
        try:
            out[m] = __import__(m).key()
        except Exception as e:
            out[m] = f"error:{type(e).__name__}"
    try:
        import pastataibld
        out["pastataibld"] = pastataibld.gen_key()
    except Exception as e:
        out["pastataibld"] = f"error:{type(e).__name__}"
    vp = os.environ.get("BNE_VILNIUS_PASSAGES", "").strip()
    if vp:
        try:
            with open(vp, "rb") as f:
                out["passages"] = hashlib.sha1(f.read()).hexdigest()
        except OSError:
            out["passages"] = "missing"
    try:
        import heightmap
        out["square"] = repr(heightmap.SQUARE)
    except Exception:
        pass
    return out


def _gen_index_path():
    return os.path.join(store_dir(), "generations.json")


def read_gen_index():
    try:
        with open(_gen_index_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def record_generation(who="server"):
    """Note this process's generation (revisit.code_key, switches, data keys, a code snapshot). Never raises."""
    try:
        import revisit
        code, sw = revisit.code_key(), revisit.switches_key()
        m = snapshot(f"{who} {code}", quiet=True)
        idx = read_gen_index()
        idx[code] = {"t": time.time(), "who": who, "switches": sw, "manifest": m["t"], "data": data_keys()}
        if len(idx) > 40:
            for k in sorted(idx, key=lambda c: idx[c]["t"])[:len(idx) - 40]:
                idx.pop(k)
        os.makedirs(store_dir(), exist_ok=True)
        tmp = f"{_gen_index_path()}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(idx, f, indent=1)
        os.replace(tmp, _gen_index_path())
        return code
    except Exception as e:
        print(f"vilnius_cache_reuse: generation not noted ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return None


# Layers a pre-warm may carry forward (cache kind -> LAYERS name)
CARRY_KINDS = {"roadsg": "road tiles [roadsg]", "far": "far tiles [far, fargeo, farfin]"}


def plan_reuse(kinds=tuple(CARRY_KINDS), log=print):
    """{"old": code, "kinds": [kind, ...]} the items of an older generation a pre-warm may copy to this one's keys, or
    None. Only a generation noted here (code snapshot + data keys), with the same build switches and the same data
    keys, newest first; a kind only when no changed server function reaches its builder (layer_report)."""
    import revisit
    cur_code, cur_sw = revisit.code_key(), revisit.switches_key()
    cur_data = data_keys()
    idx = read_gen_index()
    cands = sorted((c for c, g in idx.items() if c != cur_code), key=lambda c: -idx[c]["t"])
    new = read_tree()
    for c in cands:
        g = idx[c]
        if g["switches"] != cur_sw:
            continue
        if g["data"] != cur_data:
            diff = sorted(k for k in set(g["data"]) | set(cur_data) if g["data"].get(k) != cur_data.get(k))
            log(f"  reuse: generation {c[:8]} skipped: Vilnius data changed since ({', '.join(diff)})")
            continue
        m = next((m for m in manifests() if m["t"] == g["manifest"]), None)
        if m is None:
            continue
        _changed, rep = layer_report(manifest_tree(m), new)
        ok = [k for k in kinds if not rep[CARRY_KINDS[k]]]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(g["t"]))
        for k in kinds:
            hits = rep[CARRY_KINDS[k]]
            if hits:
                log(f"  reuse: {CARRY_KINDS[k]}: rebuilt, {len(hits)} changed part(s) reach it "
                    f"(e.g. {hits[0][0]}.{hits[0][1]})")
            else:
                log(f"  reuse: {CARRY_KINDS[k]}: unchanged since {when}: old tiles will be copied (after a check)")
        return {"old": c, "kinds": ok, "when": when} if ok else None
    log("  reuse: no older noted generation with the same settings and data (nothing to carry forward)")
    return None


class Carry:
    """A worker's carry-forward: copy an older generation's item to the current key, after VERIFY of them were built
    fresh and came out byte-identical. A mismatch (or a missing old item while checking) turns it off for the run
    (a flag file every worker reads)."""
    VERIFY = 3                  # (per worker: with 8-12 workers about 24-36 tiles checked)

    def __init__(self, cache_dir, plan, flag):
        self.cache_dir, self.plan, self.flag = cache_dir, plan, flag
        self.checked = {k: 0 for k in (plan or {}).get("kinds", ())}

    def on(self, kind):
        return self.plan is not None and kind in self.checked and not os.path.exists(self.flag)

    def old_key(self, key_fn):
        import revisit
        with revisit._lock:
            saved = list(revisit._code)
            revisit._code[:] = [self.plan["old"]]
        try:
            return key_fn()
        finally:
            with revisit._lock:
                revisit._code[:] = saved

    def old_item(self, kind, key_fn):
        import revisit
        return revisit.load(self.cache_dir, kind, self.old_key(key_fn))

    def needs_check(self, kind):
        return self.checked.get(kind, 0) < self.VERIFY

    def check(self, kind, new_key, old):
        """After a fresh build of a tile whose old item is `old`: the same bytes? Turns reuse off if not."""
        import revisit
        new = revisit.load(self.cache_dir, kind, new_key)
        same = new is not None and old is not None and _same(new[0], old[0])
        if same:
            self.checked[kind] += 1
        else:
            try:
                with open(self.flag, "a", encoding="utf-8") as f:
                    f.write(f"{kind} {new_key} differs from the older generation's: carry-forward off\n")
            except OSError:
                pass
        return same

    def copy(self, kind, new_key, old):
        import revisit
        blobs, extra = old
        return revisit.store(self.cache_dir, kind, new_key, blobs, extra)


def _same(a, b):
    if set(a) != set(b):
        return False
    for n in a:
        x, y = a[n], b[n]
        x = x.read() if hasattr(x, "read") else x
        y = y.read() if hasattr(y, "read") else y
        if x != y:
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="remember the server code now")
    s.add_argument("--label", default="")
    r = sub.add_parser("report", help="which layers the code changes since --base can reach")
    r.add_argument("--base", default="last", help="last (newest snapshot that differs), a manifest .json, or git:<rev>")
    r.add_argument("--json", help="also write the result here")
    a = ap.parse_args(argv)
    if a.cmd == "snapshot":
        snapshot(a.label)
        return 0
    new = read_tree()
    if a.base.startswith("git:"):
        old, base_name = git_tree(a.base[4:]), a.base
    elif a.base == "last":
        cur = {n: hashlib.sha1(d).hexdigest() for n, d in new.items()}
        ms = [m for m in manifests() if m["files"] != cur]
        if not ms:
            print("No older snapshot that differs from the code now. Take one with: snapshot "
                  "(vilnius_earthd.py takes one at each server start).")
            return 2
        m = ms[-1]
        old, base_name = manifest_tree(m), time.strftime("snapshot of %Y-%m-%d %H:%M", time.localtime(m["t"]))
    else:
        with open(a.base, encoding="utf-8") as f:
            m = json.load(f)
        old, base_name = manifest_tree(m), a.base
    t0 = time.time()
    changed, rep = layer_report(old, new)
    files = sorted({m for m, _ in changed})
    print(f"Server code now vs {base_name}: {len(files)} file(s) changed, {len(changed)} function(s)/part(s)")
    for f_ in files:
        syms = sorted(s_ for m_, s_ in changed if m_ == f_)
        print(f"  {f_}.py: {', '.join(syms[:8])}{' ...' if len(syms) > 8 else ''}")
    print()
    print("Per layer (can a changed part be reached from the layer's builder?):")
    for layer, hits in rep.items():
        if hits:
            ex = ", ".join(f"{m_}.{s_}" for m_, s_ in hits[:4])
            print(f"  REBUILD   {layer}: {len(hits)} changed part(s) reach it, e.g. {ex}")
        else:
            print(f"  KEEP      {layer}: nothing changed reaches it")
    short = {layer: layer.split(" [")[0] for layer in rep}
    print("\nWhich edit reaches which layer:")
    for f_ in files:
        hit = [short[l] for l, hits in rep.items() if any(m_ == f_ for m_, _ in hits)]
        print(f"  {f_}.py -> {', '.join(hit) if hit else 'no cached layer'}")
    g = generations_note()
    if g and not g["switches_same"]:
        print(f"\nNote: the last two server starts ({g['before']}, {g['newest']}) had different build switches: "
              "every layer was rebuilt for that reason, whatever the code says.")
    print(f"\n(Today every layer is still re-keyed by any of these edits: one code key. KEEP = safe to reuse.) "
          f"[{time.time() - t0:.1f} s]")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"base": base_name, "changed": sorted(map(list, changed)),
                       "layers": {k: [list(h) for h in v] for k, v in rep.items()}, "generations": g}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
