"""The suite's fixed prompt corpus: prose and code generated from frozen word lists with its own PRNG (splitmix64), so it
contains no third-party text and gives the same bytes on every machine and Python version. Nothing here reads the
repository, so prompts do not change when the engine's source does.

    context(tokens, kind, key)  a document of about `tokens` tokens ("code" or "prose"), different for every key
    check()                     the sha256 of fixed pieces against MANIFEST (run by run.py before anything else)

Changing a word list or a template changes every prompt: update MANIFEST and make new references (run.py --make-refs)."""
import hashlib

M64 = (1 << 64) - 1


class Rng:
    def __init__(self, key):
        self.s = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % n

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def chance(self, num, den):
        return self.below(den) < num


W = lambda s: s.split()
NOUNS = W("""river bridge harbor market valley orchard mill tower lantern ledger archive garden quarry canal meadow ferry station
workshop library chapel granary furnace kiln cellar vineyard pasture forge loom wagon barge pier warehouse school clinic
council survey map census road wall gate well spring dam reservoir field hedge path ridge slope cliff shore island lake pond
stream forest grove thicket marsh dune plateau basin delta inlet cove reef lighthouse beacon signal clock bell compass
anchor sail mast rope net trap kettle oven bench table shelf cabinet drawer window door roof chimney stair corridor courtyard
fountain statue monument square street alley lane avenue district parish county province border frontier settlement village
town city capital port fortress castle palace manor estate farm ranch dairy brewery bakery tannery foundry press
""")
PEOPLE = W("""surveyor archivist miller ferryman blacksmith weaver baker clerk mayor teacher doctor sailor carpenter mason
gardener shepherd merchant innkeeper engineer librarian cartographer apprentice keeper warden steward treasurer captain pilot
""")
ADJS = W("""old new quiet narrow wide steep shallow deep bright dim heavy light early late northern southern eastern western
central outer inner upper lower small large long short wooden stone brick iron copper silver green grey brown red white
broad crowded empty busy distant nearby sheltered exposed ancient modern humble grand plain careful patient sudden slow
steady rough smooth damp dry cold warm hollow solid
""")
VERBS = [("build", "built"), ("repair", "repaired"), ("cross", "crossed"), ("measure", "measured"), ("record", "recorded"),
         ("carry", "carried"), ("open", "opened"), ("close", "closed"), ("move", "moved"), ("count", "counted"),
         ("draw", "drew"), ("store", "stored"), ("sell", "sold"), ("buy", "bought"), ("plant", "planted"),
         ("harvest", "harvested"), ("follow", "followed"), ("leave", "left"), ("reach", "reached"), ("visit", "visited"),
         ("divide", "divided"), ("restore", "restored"), ("inspect", "inspected"), ("widen", "widened"), ("clear", "cleared"),
         ("guard", "guarded"), ("mark", "marked"), ("lift", "lifted"), ("lower", "lowered"), ("paint", "painted"),
         ("replace", "replaced"), ("extend", "extended"), ("survey", "surveyed"), ("supply", "supplied"), ("sort", "sorted")]
PREPS = W("near beside behind across along beyond under above toward around past between")
SEASONS = W("spring summer autumn winter")
PERIODS = W("decade century year season month week")
ORDS = W("first second third fourth fifth sixth seventh eighth ninth tenth")
CONJ = W("because although while after before since once")
NUMS = W("two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty")


def plural(n):
    if n.endswith(("s", "x", "ch", "sh")):
        return n + "es"
    if n.endswith("y") and n[-2] not in "aeiou":
        return n[:-1] + "ies"
    return n + "s"


def art(w):
    return "an" if w[0] in "aeiou" else "a"


def sentence(r):
    n1, n2, p = r.pick(NOUNS), r.pick(NOUNS), r.pick(PEOPLE)
    a1, a2 = r.pick(ADJS), r.pick(ADJS)
    v, vp = r.pick(VERBS)
    v2, vp2 = r.pick(VERBS)
    pr, num = r.pick(PREPS), r.pick(NUMS)
    t = r.below(14)
    if t == 0:
        s = f"the {a1} {n1} stood {pr} the {n2}"
    elif t == 1:
        s = f"in the {r.pick(SEASONS)} the {p} {vp} {num} {plural(n1)} {pr} the {n2}"
    elif t == 2:
        s = f"{r.pick(CONJ)} the {n1} was {a1}, the {p} {vp} the {n2} and {vp2} the {r.pick(NOUNS)}"
    elif t == 3:
        s = f"records from the {r.pick(ORDS)} {r.pick(PERIODS)} show that {num} {plural(n1)} were {vp} {pr} the {n2}"
    elif t == 4:
        s = f"the {p} asked whether the {a1} {n1} could be {vp} before the {r.pick(SEASONS)}"
    elif t == 5:
        s = f"nobody expected the {n1} to {v} the {a2} {n2} so quickly"
    elif t == 6:
        s = f"{art(a1)} {a1} {n1} was {vp} {pr} {art(a2)} {a2} {n2}, and the {p} {vp2} it twice"
    elif t == 7:
        s = f"each {r.pick(PERIODS)} the {plural(p)} {v} the {plural(n1)} and {v2} the {n2}"
    elif t == 8:
        s = f"the {n1} {pr} the {n2} had been {vp} by {num} {plural(p)}"
    elif t == 9:
        s = f"from the {a1} {n1} one could see the {n2} and, further off, the {r.pick(NOUNS)}"
    elif t == 10:
        s = f"the {p} kept a list of every {n1} that was {vp} that {r.pick(SEASONS)}"
    elif t == 11:
        s = f"later the {plural(n1)} were {vp} again, this time {pr} the {a2} {n2}"
    elif t == 12:
        s = f"it took {num} {plural(r.pick(PERIODS))} to {v} the {n1} and {v2} the {n2}"
    else:
        s = f"the {a1} {plural(n1)} and the {a2} {plural(n2)} were {vp} together"
    return s[0].upper() + s[1:] + "."


def prose_section(r):
    out = [f"## The {r.pick(ADJS)} {r.pick(NOUNS)} of the {r.pick(NOUNS)}", ""]
    for _ in range(2 + r.below(4)):
        out.append(" ".join(sentence(r) for _ in range(3 + r.below(5))))
        out.append("")
    return "\n".join(out)


def ident(r, parts=2):
    ws = [r.pick(VERBS)[0]] + [r.pick(NOUNS) for _ in range(parts - 1)]
    return "_".join(ws)


def camel(r):
    return r.pick(ADJS).capitalize() + r.pick(NOUNS).capitalize()


def py_func(r):
    name, a, b = ident(r), r.pick(NOUNS), r.pick(NOUNS)
    if a == b:
        b = b + "_count"
    k = r.below(6)
    doc = sentence(r).rstrip(".").lower()
    lines = [f"def {name}({plural(a)}, {b}_limit={r.below(90) + 10}):", f'    """Return the {a} values that {doc}."""']
    if k == 0:
        lines += [f"    total = 0", f"    for {a} in {plural(a)}:", f"        if {a} > {b}_limit:", f"            continue",
                  f"        total += {a} * {r.below(7) + 2}", f"    return total"]
    elif k == 1:
        lines += [f"    seen = {{}}", f"    for {a} in {plural(a)}:", f"        key = str({a}).lower()",
                  f"        seen[key] = seen.get(key, 0) + 1", f"    return sorted(k for k, v in seen.items() if v <= {b}_limit)"]
    elif k == 2:
        lines += [f"    if not {plural(a)}:", f'        raise ValueError("no {plural(a)} to {r.pick(VERBS)[0]}")',
                  f"    best = {plural(a)}[0]", f"    for {a} in {plural(a)}[1:]:", f"        if abs({a} - {b}_limit) < abs(best - {b}_limit):",
                  f"            best = {a}", f"    return best"]
    elif k == 3:
        lines += [f"    out = []", f"    for i, {a} in enumerate({plural(a)}):", f"        if i % {r.below(3) + 2} == 0:",
                  f'            out.append(f"{{i}}: {{{a}}}")', f"        elif len(out) >= {b}_limit:", f"            break", f'    return "\\n".join(out)']
    elif k == 4:
        lines += [f"    low, high = 0, len({plural(a)}) - 1", f"    while low <= high:", f"        mid = (low + high) // 2",
                  f"        if {plural(a)}[mid] < {b}_limit:", f"            low = mid + 1", f"        else:", f"            high = mid - 1", f"    return low"]
    else:
        lines += [f"    window = []", f"    result = []", f"    for {a} in {plural(a)}:", f"        window.append({a})",
                  f"        if len(window) > {r.below(5) + 3}:", f"            window.pop(0)", f"        result.append(sum(window) / len(window))",
                  f"    return [x for x in result if x < {b}_limit]"]
    return "\n".join(lines)


def py_class(r):
    cname, f1, f2 = camel(r), r.pick(NOUNS), r.pick(NOUNS)
    if f1 == f2:
        f2 += "_total"
    v1, v2 = r.pick(VERBS)[0], r.pick(VERBS)[0]
    return "\n".join([
        f"class {cname}:", f'    """{sentence(r)}"""', "",
        f"    def __init__(self, {f1}, {f2}=None):", f"        self.{f1} = {f1}", f"        self.{f2} = {f2} or []", f"        self.history = []", "",
        f"    def {v1}(self, item):", f"        self.history.append(item)", f"        self.{f2}.append(item)", f"        return len(self.{f2})", "",
        f"    def {v2}_all(self):", f"        done = [x for x in self.{f2} if x is not None]", f"        self.{f2} = []", f"        return done", "",
        f"    def __repr__(self):", f'        return f"{cname}({{self.{f1}!r}}, {{len(self.{f2})}} items)"'])


def rs_func(r):
    name, a = ident(r), r.pick(NOUNS)
    st = camel(r)
    k = r.below(3)
    if k == 0:
        return "\n".join([f"/// {sentence(r)}", f"pub fn {name}({plural(a)}: &[u32], limit: u32) -> u64 {{",
                          f"    {plural(a)}.iter().filter(|&&x| x <= limit).map(|&x| x as u64 * {r.below(9) + 2}).sum()", "}"])
    if k == 1:
        return "\n".join([f"/// {sentence(r)}", f"pub struct {st} {{", f"    pub {a}: Vec<String>,", f"    pub limit: usize,", "}", "",
                          f"impl {st} {{", f"    pub fn {r.pick(VERBS)[0]}(&mut self, item: &str) -> bool {{",
                          f"        if self.{a}.len() >= self.limit {{", "            return false;", "        }",
                          f"        self.{a}.push(item.to_lowercase());", "        true", "    }", "}"])
    return "\n".join([f"/// {sentence(r)}", f"pub fn {name}(input: &str) -> Result<Vec<i64>, String> {{",
                      "    let mut out = Vec::new();", "    for (i, part) in input.split(',').enumerate() {",
                      "        match part.trim().parse::<i64>() {", "            Ok(v) => out.push(v),",
                      f'            Err(_) => return Err(format!("{a} {{i}}: not a number")),', "        }", "    }", "    Ok(out)", "}"])


def code_section(r):
    if r.chance(1, 3):
        parts = [f"// file: src/{r.pick(NOUNS)}_{r.pick(NOUNS)}.rs"] + [rs_func(r) for _ in range(2 + r.below(3))]
    else:
        parts = [f"# file: {r.pick(NOUNS)}/{r.pick(VERBS)[0]}_{r.pick(NOUNS)}.py", f"import {r.pick(['os', 're', 'json', 'math', 'itertools', 'collections'])}"]
        parts += [py_class(r) if r.chance(1, 3) else py_func(r) for _ in range(2 + r.below(3))]
    return "\n\n".join(parts) + "\n"


# chars a token on this generator's output, measured through the Inkling-2-Mini server (usage.prompt_tokens); only sizes depend on it
CHARS_PER_TOKEN = {"code": 3.02, "prose": 4.41}
_cache = {}


def context(tokens, kind, key=""):
    """About `tokens` tokens of generated code or prose (cut at a line end); the same (tokens, kind, key) always gives the same text."""
    ck = (tokens, kind, key)
    if ck in _cache:
        return _cache[ck]
    r = Rng(f"{kind}/{key}")
    want = int(tokens * CHARS_PER_TOKEN[kind])
    parts, n = [], 0
    gen = code_section if kind == "code" else prose_section
    while n < want:
        s = gen(r)
        parts.append(s)
        n += len(s) + 1
    text = "\n".join(parts)[:want]
    text = text[:text.rfind("\n") + 1] if "\n" in text else text
    _cache[ck] = text
    return text


def digest(*pieces):
    return hashlib.sha256("\x00".join(pieces).encode()).hexdigest()


MANIFEST = "90dc80c81dabe11136b5ca648ca9ff9c89e38a6fc43e31693fee8f2c9ce997b2"


def check():
    """sha256 of fixed pieces of the corpus; run.py stops when it differs from MANIFEST (the generator changed)."""
    d = digest(context(3000, "code", "manifest"), context(3000, "prose", "manifest"), context(50000, "code", "manifest-long"))
    return d == MANIFEST, d


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--dump"]:
        print(context(int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else ""), end="")
    else:
        ok, d = check()
        print(("ok " if ok else "CHANGED ") + d)
