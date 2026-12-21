"""Structured output: the model's reply is guaranteed to be valid JSON matching a JSON schema.

How it works
------------
1. The schema is compiled into a pushdown automaton over characters (`Grammar`). Its state is a
   small stack of frames ("inside an object, after the key 'age'", "inside a string, just saw a
   backslash", ...). `Grammar.step(state, ch)` returns the next state, or None if `ch` would
   break the JSON or the schema.
2. Before each token is sampled, every vocabulary token is tested against the current state:
   a token is allowed only if all of its characters can be fed in. Testing 50,000 tokens one by
   one would be far too slow, so the vocabulary is stored in a character trie (`TokenIndex`):
   walking the trie shares common prefixes, and a whole branch is cut off as soon as its first
   character fails.
3. Inside a JSON string almost every token is fine. Tokens made only of "plain" characters
   (no quote, backslash or control characters) can't change the state there, so they are
   allowed in one go and only the few hundred other tokens are walked.
4. Allowed-token sets are cached per state. States repeat constantly (every character inside
   the same string has the same state), so after the first few tokens most steps are a
   dictionary lookup.
5. Disallowed tokens get a score of -inf before sampling, so greedy, temperature, top-k and
   top-p all still work, just restricted to tokens that keep the output valid.

Supported JSON Schema: type (object, array, string, number, integer, boolean, null, or a list of
them), properties, required, items, minItems, maxItems, enum, const, anyOf (when the first
character decides the branch), and local $ref/$defs (no recursion).
Object properties are generated in the order the schema lists them; optional ones may be skipped.
Formatting is compact: no whitespace except an optional single space after ':' and ','.
"""
import json
import threading

STRING_ESCAPES = '"\\/bfnrt'
HEX = set("0123456789abcdefABCDEF")
DIGITS = set("0123456789")


class SchemaError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# Schema -> grammar nodes. Nodes live in a list; frames refer to them by index, so states are
# small tuples of small tuples: cheap to hash, cheap to copy.
# ---------------------------------------------------------------------------------------------
class Grammar:
    def __init__(self, schema):
        self.nodes = []
        self._defs = schema.get("$defs", schema.get("definitions", {})) if isinstance(schema, dict) else {}
        self._resolving = set()
        self.root = self._compile(schema)
        self.start = (("V", self.root),)
        self._step_cache = {}
        self.allowed_cache = {}      # (index id, state) -> frozenset of token ids
        self.tensor_cache = {}       # (state, vocab size, device) -> bool mask tensor
        self.lock = threading.Lock()

    def _add(self, node):
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _compile(self, s):
        if s is True or s == {}:
            return self._add(("any",))
        if not isinstance(s, dict):
            raise SchemaError(f"schema must be an object, got {s!r}")
        if "$ref" in s:
            ref = s["$ref"]
            for prefix in ("#/$defs/", "#/definitions/"):
                if ref.startswith(prefix) and ref[len(prefix):] in self._defs:
                    name = ref[len(prefix):]
                    if name in self._resolving:
                        raise SchemaError(f"recursive schemas are not supported ($ref {ref})")
                    self._resolving.add(name)
                    try:
                        return self._compile(self._defs[name])
                    finally:
                        self._resolving.discard(name)
            raise SchemaError(f"only local $ref to $defs is supported, got {ref!r}")
        if "const" in s:
            return self._add(("enum", (json.dumps(s["const"], ensure_ascii=False, separators=(",", ":")),)))
        if "enum" in s:
            vals = s["enum"]
            if not vals:
                raise SchemaError("enum must not be empty")
            return self._add(("enum", tuple(sorted({json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in vals}))))
        if "anyOf" in s or "oneOf" in s:
            members = [self._compile(m) for m in s.get("anyOf", s.get("oneOf"))]
            return self._union(members)
        t = s.get("type")
        if isinstance(t, list):
            return self._union([self._compile({**s, "type": x}) for x in t])
        if t is None:
            if "properties" in s:
                t = "object"
            elif "items" in s:
                t = "array"
            else:
                return self._add(("any",))
        if t == "object":
            props = s.get("properties")
            if props is None:
                return self._add(("free_object",))
            required = set(s.get("required", []))
            unknown = required - set(props)
            if unknown:
                raise SchemaError(f"required properties missing from 'properties': {sorted(unknown)}")
            return self._add(("object", tuple((name, self._compile(sub), name in required) for name, sub in props.items())))
        if t == "array":
            item = self._compile(s.get("items", {}))
            lo, hi = int(s.get("minItems", 0)), s.get("maxItems")
            if hi is not None and int(hi) < lo:
                raise SchemaError("maxItems < minItems")
            return self._add(("array", item, lo, None if hi is None else int(hi)))
        if t in ("string", "number", "integer"):
            return self._add((t,))
        if t == "boolean":
            return self._add(("enum", ("false", "true")))
        if t == "null":
            return self._add(("enum", ("null",)))
        raise SchemaError(f"unsupported type {t!r}")

    def _union(self, members):
        firsts = {}
        for m in members:
            for ch in self.first_chars(m):
                if ch in firsts and firsts[ch] != m:
                    a, b = self.nodes[firsts[ch]][0], self.nodes[m][0]
                    if {a, b} == {"number", "integer"}:            # number already covers integer
                        firsts[ch] = firsts[ch] if a == "number" else m
                        continue
                    raise SchemaError(f"anyOf branches {a} and {b} both start with {ch!r}; not supported")
                firsts[ch] = m
        return self._add(("union", tuple(sorted(firsts.items()))))

    def first_chars(self, n):
        node = self.nodes[n]
        k = node[0]
        if k in ("object", "free_object"):
            return {"{"}
        if k == "array":
            return {"["}
        if k == "string":
            return {'"'}
        if k in ("number", "integer"):
            return set("-0123456789")
        if k == "enum":
            return {v[0] for v in node[1]}
        if k == "union":
            return {c for c, _ in node[1]}
        return set('{["-0123456789tfn')                                # any

    # ---- the automaton ----------------------------------------------------------------------
    def step(self, state, ch):
        """Feed one character. Returns the new state, or None if ch is not allowed here."""
        key = (state, ch)
        try:
            return self._step_cache[key]
        except KeyError:
            pass
        out = self._step(state, ch)
        if len(self._step_cache) > 2_000_000:
            self._step_cache.clear()
        self._step_cache[key] = out
        return out

    def feed(self, state, text):
        for ch in text:
            state = self.step(state, ch)
            if state is None:
                return None
        return state

    def accepts_end(self, state):
        """Can the output stop here and be complete, valid JSON?"""
        if state == ():
            return True
        if len(state) != 1:
            return False
        f = state[0]
        if f[0] == "N":
            return f[2] in ("zero", "int", "frac", "expdig")
        if f[0] == "L":
            return any(len(o) == f[2] for o in f[1])
        return False

    def _step(self, state, ch):
        stack = list(state)
        while stack:
            frame = stack.pop()
            kind = frame[0]
            if kind == "V":
                frame = self._open_value(frame[1], ch)
                if frame is None:
                    return None
                kind = frame[0]
                if kind in ("S", "O", "F", "A"):             # opening char consumed by _open_value
                    stack.append(frame)
                    return tuple(stack)
                # N and L frames consume ch themselves: fall through
            r = getattr(self, "_" + kind)(frame, ch)
            if r is None:
                return None
            action = r[0]
            if action == "stay":
                stack.append(r[1])
                return tuple(stack)
            if action == "push":                         # parent updated; child consumes ch next
                stack.append(r[1])
                stack.append(r[2])
                continue
            if action == "enter":                        # ch consumed; continue inside a new child
                stack.append(r[1])
                stack.append(r[2])
                return tuple(stack)
            if action == "pop":                          # frame finished and consumed ch
                return tuple(stack)
            if action == "reprocess":                    # frame finished without consuming ch
                continue
        return None                                      # nothing left to consume ch

    def _open_value(self, n, ch):
        node = self.nodes[n]
        k = node[0]
        if k == "any":
            if ch == "{":
                return ("F", "open")
            if ch == "[":
                return ("A", n, 0, "open")
            if ch == '"':
                return ("S", 0)
            if ch in "-0123456789":
                return ("N", False, "start", 0)
            if ch in "tfn":
                return ("L", ("false", "null", "true"), 0)
            return None
        if k == "union":
            for c, m in node[1]:
                if c == ch:
                    return self._open_value(m, ch)
            return None
        if k == "object":
            return ("O", n, 0, "open") if ch == "{" else None
        if k == "free_object":
            return ("F", "open") if ch == "{" else None
        if k == "array":
            return ("A", n, 0, "open") if ch == "[" else None
        if k == "string":
            return ("S", 0) if ch == '"' else None
        if k in ("number", "integer"):
            return ("N", k == "integer", "start", 0) if ch in "-0123456789" else None
        if k == "enum":
            return ("L", node[1], 0)
        return None

    # strings: phase 0 = normal, "e" = after backslash, 1..4 = \u hex digits read so far
    def _S(self, f, ch):
        p = f[1]
        if p == 0:
            if ch == '"':
                return ("pop",)
            if ch == "\\":
                return ("stay", ("S", "e"))
            return None if ord(ch) < 0x20 else ("stay", f)
        if p == "e":
            if ch == "u":
                return ("stay", ("S", 1))
            return ("stay", ("S", 0)) if ch in STRING_ESCAPES else None
        if ch not in HEX:
            return None
        return ("stay", ("S", 0 if p == 4 else p + 1))

    # numbers: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?   (integers: no fraction/exponent)
    # Digit runs are capped (15 digits, 3 in the exponent) so a model can't ramble digits forever.
    MAX_DIGITS, MAX_EXP = 15, 3

    def _N(self, f, ch):
        _, integer, p, n = f
        digit = ch in DIGITS
        if p == "start":
            nxt = ("minus", 0) if ch == "-" else ("zero", 1) if ch == "0" else ("int", 1) if digit else None
        elif p == "minus":
            nxt = ("zero", 1) if ch == "0" else ("int", 1) if digit else None
        elif p in ("zero", "int"):
            if p == "int" and digit:
                nxt = ("int", n + 1) if n < self.MAX_DIGITS else None
            elif ch == "." and not integer:
                nxt = ("dot", 0)
            elif ch in "eE" and not integer:
                nxt = ("exp", 0)
            else:
                return ("reprocess",) if not digit else None
        elif p == "dot":
            nxt = ("frac", 1) if digit else None
        elif p == "frac":
            if digit:
                nxt = ("frac", n + 1) if n < self.MAX_DIGITS else None
            elif ch in "eE":
                nxt = ("exp", 0)
            else:
                return ("reprocess",)
        elif p == "exp":
            nxt = ("expsign", 0) if ch in "+-" else ("expdig", 1) if digit else None
        elif p == "expsign":
            nxt = ("expdig", 1) if digit else None
        else:                                            # expdig
            if digit:
                nxt = ("expdig", n + 1) if n < self.MAX_EXP else None
            else:
                return ("reprocess",)
        return None if nxt is None else ("stay", ("N", integer) + nxt)

    # literals: true/false/null and enum values, matched against a set of candidate texts
    def _L(self, f, ch):
        _, opts, pos = f
        match = tuple(o for o in opts if len(o) > pos and o[pos] == ch)
        if match:
            if all(len(o) == pos + 1 for o in match):
                return ("pop",)
            return ("stay", ("L", match, pos + 1))
        if any(len(o) == pos for o in opts):
            return ("reprocess",)
        return None

    # objects with known properties, generated in schema order
    def _candidates(self, n, idx):
        props, out = self.nodes[n][1], []
        for j in range(idx, len(props)):
            out.append(j)
            if props[j][2]:                              # required: can't skip past it
                break
        return out

    def _can_close(self, n, idx):
        return not any(req for _, _, req in self.nodes[n][1][idx:])

    def _key_options(self, n, idx):
        props = self.nodes[n][1]
        return tuple((json.dumps(props[j][0], ensure_ascii=False) + ":", j) for j in self._candidates(n, idx))

    def _O(self, f, ch):
        _, n, idx, p = f
        if isinstance(p, tuple):                         # ("key", options, pos): matching '"name":'
            _, opts, pos = p
            match = tuple(o for o in opts if len(o[0]) > pos and o[0][pos] == ch)
            if not match:
                return None
            done = [o for o in match if len(o[0]) == pos + 1]
            if done:                                     # keys end in '":' so a finished key is unique
                return ("stay", ("O", n, done[0][1], "colon"))
            return ("stay", ("O", n, idx, ("key", match, pos + 1)))
        if p == "open":
            if ch == "}" and self._can_close(n, 0):
                return ("pop",)
            return self._O(("O", n, 0, ("key", self._key_options(n, 0), 0)), ch) if ch == '"' else None
        if p in ("colon", "colon_sp"):
            if ch == " " and p == "colon":
                return ("stay", ("O", n, idx, "colon_sp"))
            child = self.nodes[n][1][idx][1]
            return ("push", ("O", n, idx, "after"), ("V", child))
        if p == "after":
            nxt = idx + 1
            if ch == "," and self._candidates(n, nxt):
                return ("stay", ("O", n, nxt, "comma"))
            if ch == "}" and self._can_close(n, nxt):
                return ("pop",)
            return None
        if p in ("comma", "comma_sp"):
            if ch == " " and p == "comma":
                return ("stay", ("O", n, idx, "comma_sp"))
            return self._O(("O", n, idx, ("key", self._key_options(n, idx), 0)), ch) if ch == '"' else None
        return None

    # free-form objects ({"type": "object"} with no properties, or JSON mode)
    def _F(self, f, ch):
        p = f[1]
        if p == "open":
            if ch == "}":
                return ("pop",)
            return ("enter", ("F", "key_done"), ("S", 0)) if ch == '"' else None
        if p == "key_done":
            return ("stay", ("F", "colon")) if ch == ":" else None
        if p in ("colon", "colon_sp"):
            if ch == " " and p == "colon":
                return ("stay", ("F", "colon_sp"))
            return ("push", ("F", "after"), ("V", self._any()))
        if p == "after":
            if ch == ",":
                return ("stay", ("F", "comma"))
            return ("pop",) if ch == "}" else None
        if p in ("comma", "comma_sp"):
            if ch == " " and p == "comma":
                return ("stay", ("F", "comma_sp"))
            return ("enter", ("F", "key_done"), ("S", 0)) if ch == '"' else None
        return None

    def _any(self):
        if not hasattr(self, "_any_node"):
            self._any_node = self._add(("any",))
        return self._any_node

    def _A(self, f, ch):
        _, n, count, p = f
        node = self.nodes[n]
        item = node[1] if node[0] == "array" else self._any()
        lo, hi = (node[2], node[3]) if node[0] == "array" else (0, None)
        if p == "open":
            if ch == "]":
                return ("pop",) if lo == 0 else None
            if hi == 0:
                return None
            return ("push", ("A", n, 1, "after"), ("V", item))
        if p == "after":
            if ch == "," and (hi is None or count < hi):
                return ("stay", ("A", n, count, "comma"))
            if ch == "]" and count >= lo:
                return ("pop",)
            return None
        if p in ("comma", "comma_sp"):
            if ch == " " and p == "comma":
                return ("stay", ("A", n, count, "comma_sp"))
            return ("push", ("A", n, count + 1, "after"), ("V", item))
        return None


_GRAMMARS = {}
_GRAMMARS_LOCK = threading.Lock()


def compile_schema(schema) -> Grammar:
    """Compiled grammars are cached by schema, so repeat requests reuse their mask caches."""
    key = json.dumps(schema, sort_keys=True)
    with _GRAMMARS_LOCK:
        g = _GRAMMARS.get(key)
        if g is None:
            if len(_GRAMMARS) > 64:
                _GRAMMARS.clear()
            g = _GRAMMARS[key] = Grammar(schema)
        return g


JSON_OBJECT_SCHEMA = {"type": "object"}


# ---------------------------------------------------------------------------------------------
# The vocabulary as a character trie
# ---------------------------------------------------------------------------------------------
class TokenIndex:
    def __init__(self, strings, eos_id=None):
        """strings[i] = the text of token i, or None for tokens that can't be used in JSON
        (special tokens, and pieces of a multi-byte character that aren't text on their own)."""
        self.strings = strings
        self.eos_id = eos_id
        self.trie = [{}, []]                       # node = [children by char, token ids ending here]
        self.special_trie = [{}, []]               # only tokens with '"', '\\' or control chars
        plain = []
        for i, s in enumerate(strings):
            if not s:
                continue
            self._insert(self.trie, s, i)
            if any(c == '"' or c == "\\" or ord(c) < 0x20 for c in s):
                self._insert(self.special_trie, s, i)
            else:
                plain.append(i)
        self.plain = frozenset(plain)

    @staticmethod
    def _insert(root, s, i):
        node = root
        for c in s:
            nxt = node[0].get(c)
            if nxt is None:
                nxt = node[0][c] = [{}, []]
            node = nxt
        node[1].append(i)

    def allowed(self, grammar: Grammar, state):
        key = (id(self), state)
        hit = grammar.allowed_cache.get(key)
        if hit is not None:
            return hit
        ids = set()
        if state and state[-1] == ("S", 0):         # inside a string: plain tokens never change the state
            ids.update(self.plain)
            root = self.special_trie
        else:
            root = self.trie
        stack = [(root, state)]
        while stack:
            node, st = stack.pop()
            for ch, child in node[0].items():
                ns = grammar.step(st, ch)
                if ns is None:
                    continue
                if child[1]:
                    ids.update(child[1])
                if child[0]:
                    stack.append((child, ns))
        if self.eos_id is not None and state != () and grammar.accepts_end(state):
            ids.add(self.eos_id)
        out = frozenset(ids)
        with grammar.lock:
            if len(grammar.allowed_cache) > 20000:
                grammar.allowed_cache.clear()
            grammar.allowed_cache[key] = out
        return out


# ---------------------------------------------------------------------------------------------
# One request's constraint
# ---------------------------------------------------------------------------------------------
class JsonConstraint:
    """Tracks one generation. Before sampling: apply(logits). After sampling: advance(token)."""

    def __init__(self, grammar: Grammar, index: TokenIndex):
        self.grammar, self.index = grammar, index
        self.state = grammar.start
        self.text = ""

    def fresh(self):
        return JsonConstraint(self.grammar, self.index)

    @property
    def done(self) -> bool:
        """The JSON value is complete and nothing more can follow."""
        return self.state == ()

    def allowed(self):
        return self.index.allowed(self.grammar, self.state)

    def advance(self, token_id: int):
        if token_id == self.index.eos_id:
            return
        s = self.index.strings[token_id] if token_id < len(self.index.strings) else None
        new = self.grammar.feed(self.state, s) if s else None
        if new is None:
            raise ValueError(f"token {token_id} ({s!r}) is not allowed after {self.text[-40:]!r}")
        self.state = new
        self.text += s

    def apply(self, logits):
        """logits: [..., vocab] tensor. Returns a copy where disallowed tokens score -inf."""
        import torch
        V = logits.shape[-1]
        key = (self.state, V, logits.device)
        mask = self.grammar.tensor_cache.get(key)
        if mask is None:
            ids = [i for i in self.allowed() if i < V]
            mask = torch.ones(V, dtype=torch.bool, device=logits.device)       # True = blocked
            if ids:
                mask[torch.tensor(ids, device=logits.device)] = False
            with self.grammar.lock:
                if len(self.grammar.tensor_cache) > 2000:
                    self.grammar.tensor_cache.clear()
                self.grammar.tensor_cache[key] = mask
        return logits.masked_fill(mask, float("-inf"))


def make_constraint(schema, tokenizer) -> JsonConstraint:
    """schema: a JSON schema dict, or None for 'any JSON object' (OpenAI's json_object mode)."""
    grammar = compile_schema(JSON_OBJECT_SCHEMA if schema is None else schema)
    return JsonConstraint(grammar, tokenizer.token_index())


# ---------------------------------------------------------------------------------------------
# Checking a finished answer (used by tests and the benchmark)
# ---------------------------------------------------------------------------------------------
def validate(value, schema, defs=None) -> bool:
    """Does `value` satisfy `schema` (the subset above)?"""
    if defs is None:
        defs = schema.get("$defs", schema.get("definitions", {})) if isinstance(schema, dict) else {}
    if schema is True or schema == {}:
        return True
    if "$ref" in schema:
        return validate(value, defs[schema["$ref"].split("/")[-1]], defs)
    if "const" in schema:
        return value == schema["const"] and type(value) is type(schema["const"])
    if "enum" in schema:
        return any(value == v and type(value) is type(v) for v in schema["enum"])
    if "anyOf" in schema or "oneOf" in schema:
        return any(validate(value, m, defs) for m in schema.get("anyOf", schema.get("oneOf")))
    t = schema.get("type")
    if isinstance(t, list):
        return any(validate(value, {**schema, "type": x}, defs) for x in t)
    if t is None:
        t = "object" if "properties" in schema else "array" if "items" in schema else None
    if t is None:
        return True
    if t == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties")
        if props is None:
            return True
        if any(k not in props for k in value) or any(r not in value for r in schema.get("required", [])):
            return False
        return all(validate(v, props[k], defs) for k, v in value.items())
    if t == "array":
        if not isinstance(value, list):
            return False
        if len(value) < schema.get("minItems", 0) or ("maxItems" in schema and len(value) > schema["maxItems"]):
            return False
        return all(validate(v, schema.get("items", {}), defs) for v in value)
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    return False
