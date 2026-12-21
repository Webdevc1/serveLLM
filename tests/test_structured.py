"""Structured output: the grammar and the token masks (pure Python, no model needed)."""
import json
import random
import string

import pytest

from servellm.structured import Grammar, JsonConstraint, SchemaError, TokenIndex, compile_schema, validate

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "height_m": {"type": "number"},
        "city": {"type": ["string", "null"]},
        "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "employed": {"type": "boolean"},
        "level": {"enum": ["junior", "senior", 10, 1]},
    },
    "required": ["name", "age", "skills"],
}
NESTED = {
    "$defs": {"Point": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                        "required": ["x", "y"], "title": "Point"}},
    "type": "object",
    "properties": {
        "kind": {"const": "polygon"},
        "points": {"type": "array", "items": {"$ref": "#/$defs/Point"}, "minItems": 3},
        "meta": {"type": "object"},
        "tags": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
    },
    "required": ["kind", "points"],
}
SCHEMAS = [PERSON, NESTED, {"type": "object"}, {"type": "array", "items": {"type": "integer"}}, {"type": "string"}]


def accepts(schema, text):
    g = compile_schema(schema)
    s = g.feed(g.start, text)
    return s is not None and g.accepts_end(s)


@pytest.mark.parametrize("value", [
    {"name": "Asha", "age": 31, "skills": []},
    {"name": "Bilal \"B\" Khan\n", "age": -4, "height_m": 1.75, "city": None, "skills": ["go", "rust"], "employed": True, "level": "senior"},
    {"name": "Chen", "age": 0, "city": "Pune", "skills": ["a", "b", "c", "d"], "level": 10},
    {"name": "Dev", "age": 7, "height_m": 2e-3, "skills": ["x"], "employed": False, "level": 1},
    {"name": "Émile 漢字", "age": 12, "skills": []},
])
def test_valid_documents_are_accepted_in_either_spacing(value):
    for seps in ((",", ":"), (", ", ": ")):
        assert accepts(PERSON, json.dumps(value, separators=seps, ensure_ascii=False))
        assert accepts(PERSON, json.dumps(value, separators=seps))          # \uXXXX escapes too


@pytest.mark.parametrize("text", [
    '{"age": 3, "name": "a", "skills": []}',            # properties out of schema order
    '{"name": "a", "skills": []}',                       # missing required "age"
    '{"name": "a", "age": 3, "skills": [], "x": 1}',     # unknown property
    '{"name": "a", "age": 3.5, "skills": []}',           # integer field given a fraction
    '{"name": "a", "age": 03, "skills": []}',            # leading zero
    '{"name": "a", "age": 3, "skills": [],}',            # trailing comma
    '{"name": "a\tb", "age": 3, "skills": []}',          # raw control character in a string
    '{"name": "a\\q", "age": 3, "skills": []}',          # invalid escape
    '{"name": "a", "age": 3, "skills": ["1","2","3","4","5"]}',   # maxItems 4
    '{"name": "a", "age": 3, "skills": [], "level": "boss"}',      # not in enum
    '{"name": "a", "age": 3, "skills": [], "employed": yes}',
    '{ "name": "a", "age": 3, "skills": []}',            # space after '{' isn't part of the format
    '{"name": "a",  "age": 3, "skills": []}',            # two spaces
    '{"name": "a", "age": 3, "skills": []} ',            # anything after the end
])
def test_invalid_documents_are_rejected(text):
    assert not accepts(PERSON, text)


def test_enum_values_that_are_prefixes_of_each_other():
    assert accepts(PERSON, '{"name":"a","age":1,"skills":[],"level":1}')
    assert accepts(PERSON, '{"name":"a","age":1,"skills":[],"level":10}')
    assert not accepts(PERSON, '{"name":"a","age":1,"skills":[],"level":100}')


def test_refs_const_anyof_and_free_objects():
    pts = [{"x": 0, "y": 1.5}, {"x": -2, "y": 3e2}, {"x": 4, "y": 0.0}]
    doc = {"kind": "polygon", "points": pts, "meta": {"a": [1, {"b": None}], "c": "d"}, "tags": None}
    assert accepts(NESTED, json.dumps(doc))
    assert accepts(NESTED, json.dumps({**doc, "tags": ["a"]}))
    assert not accepts(NESTED, json.dumps({**doc, "points": pts[:2]}))          # minItems 3
    assert not accepts(NESTED, json.dumps({**doc, "kind": "square"}))
    assert accepts({"type": "object"}, '{"any": {"thing": [1, 2.5, "x", true, null]}, "k": -0.5e+3}')


@pytest.mark.parametrize("schema", [
    {"$defs": {"N": {"type": "object", "properties": {"next": {"$ref": "#/$defs/N"}}}}, "$ref": "#/$defs/N"},
    {"anyOf": [{"type": "object", "properties": {"a": {}}}, {"type": "object", "properties": {"b": {}}}]},
    {"type": "date"},
    {"type": "object", "properties": {"a": {}}, "required": ["b"]},
    {"$ref": "https://example.com/schema.json"},
])
def test_unsupported_schemas_are_refused_clearly(schema):
    with pytest.raises(SchemaError):
        Grammar(schema)


ALPHABET = string.printable + "é漢😀"


def random_document(g, rng, limit=60):
    """Walk the automaton choosing random allowed characters, steering towards the end."""
    s, out = g.start, []
    for step in range(5000):
        if s == ():
            return "".join(out)
        options = [c for c in ALPHABET if g.step(s, c) is not None]
        assert options, f"dead end after {''.join(out)!r}"
        if len(out) > limit:                       # time to wrap up: close things, stop growing numbers
            options = [c for c in options if c in '"]}'] or [c for c in options if c not in "0123456789.eE+-"] or options
        c = rng.choice(options)
        out.append(c)
        s = g.step(s, c)
        if g.accepts_end(s) and len(out) > limit and rng.random() < 0.5:
            return "".join(out)
    raise AssertionError("did not finish")


@pytest.mark.parametrize("schema", SCHEMAS)
def test_every_path_through_the_automaton_is_valid_json_for_the_schema(schema):
    g, rng = compile_schema(schema), random.Random(0)
    for _ in range(150):
        text = random_document(g, rng)
        value = json.loads(text)
        assert validate(value, schema), text


# ---- token level ------------------------------------------------------------------------------
def toy_vocab():
    words = ['{"', '"}', '":', '": ', '", "', '","', '":"', '": "', ', "', '},', '}]', ']}', '"]', '["', '[{',
             '{', '}', '[', ']', ',', ':', ' ', '"', '\\', '\\n', '\\"', 'name', 'age', 'Asha', ' Asha', '12', '3.5',
             'true', 'false', 'null', 'tr', 'ue', 'ski', 'lls', 'skills', '-', '0', 'e', 'E', '+', '\n', '\t', 'é',
             '":[', '":{', 'polygon', 'points', '"x":', '"y":', 'kind', '", "level": "', 'junior', 'senior']
    vocab = sorted(set(words) | set(string.printable) | set('é漢'))
    return vocab + [None, None]                   # two "special" tokens, the last one is EOS


@pytest.mark.parametrize("schema", SCHEMAS)
def test_trie_masks_equal_brute_force_and_sampling_stays_valid(schema):
    vocab = toy_vocab()
    eos = len(vocab) - 1
    index = TokenIndex(vocab, eos_id=eos)
    g = Grammar(schema)
    rng = random.Random(1)
    for trial in range(40):
        c = JsonConstraint(g, index)
        for _ in range(400):
            allowed = c.allowed()
            brute = {i for i, s in enumerate(vocab) if s and g.feed(c.state, s) is not None}
            if g.accepts_end(c.state) and c.state != ():
                brute.add(eos)
            assert allowed == brute
            if c.done:
                break
            closers = [i for i in allowed if i != eos and vocab[i][-1] in '"]}0123456789el']
            pick = rng.choice(sorted(closers) if closers and rng.random() < 0.5 else sorted(allowed))
            if pick == eos:
                break
            c.advance(pick)
        else:
            continue
        if c.done or g.accepts_end(c.state):
            assert validate(json.loads(c.text), schema), c.text


def test_advance_rejects_a_disallowed_token():
    vocab = toy_vocab()
    c = JsonConstraint(Grammar(PERSON), TokenIndex(vocab, eos_id=len(vocab) - 1))
    with pytest.raises(ValueError):
        c.advance(vocab.index("["))
    c.advance(vocab.index('{"'))
    assert c.text == '{"' and not c.done


def test_mask_cache_makes_repeat_states_free():
    vocab = toy_vocab()
    g, index = Grammar(PERSON), TokenIndex(vocab, eos_id=len(vocab) - 1)
    c = JsonConstraint(g, index)
    for tok in ['{"', 'name', '":"', 'A', 's', 'h', 'a']:
        c.advance(vocab.index(tok))
        c.allowed()
    # every character inside the string value has the same state, so one cache entry serves them all
    # (keys aren't strings to the automaton: they're fixed text, matched letter by letter)
    states_inside = {k for k in g.allowed_cache if k[1] and k[1][-1] == ("S", 0)}
    assert len(states_inside) == 1


def test_numbers_cannot_ramble_forever():
    g = compile_schema({"type": "array", "items": {"type": "number"}})
    assert accepts({"type": "array", "items": {"type": "number"}}, "[" + "9" * 15 + ".5e-123]")
    assert g.feed(g.start, "[" + "9" * 16) is None
    assert g.feed(g.start, "[1." + "0" * 16) is None
    assert g.feed(g.start, "[1e1234") is None


def test_benchmark_dataset_renders_every_fact():
    """bench_structured.py's made-up people (regression: `skills` was passed to format() twice)."""
    import bench_structured
    items = bench_structured.dataset(40)
    assert len(items) == 40
    for text, truth in items:
        assert truth["name"] in text and str(truth["age"]) in text and truth["city"] in text
        assert truth["job"] in text and all(skill in text for skill in truth["skills"])
