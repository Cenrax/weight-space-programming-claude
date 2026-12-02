"""RulePatch benchmark: five business rules over structured records, and a stream of 20 sequential patches.

Every rule reads a fixed 8-token record (digits / letters, fixed schema per rule) and writes an 8-token answer,
left-padded with '0'. The sequence format and vocabulary are those of experiments/moe (BOS TAG x1..x8 SEP y1..y8),
so the same MoE model, forward pass and decoder are reused unchanged.

The rules are parameterised; a patch replaces parameters (or adds a new rule on a free tag). `RuleBook` is the
Python rule engine: the "just use code" ceiling.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from experiments.moe.tasks import DIGITS, LETTERS, L

PAD_OUT = "0"

# ----------------------------------------------------------------------------------------------- base parameters
COUNTRIES = ["us", "ca", "mx", "br", "ar", "gb", "fr", "de", "it", "es", "nl", "be", "se", "no", "pl", "ch", "at",
             "ie", "pt", "gr", "tr", "ru", "ua", "ir", "sy", "kp", "cu", "ve", "cn", "jp", "kr", "in", "pk", "sg",
             "my", "th", "vn", "au", "nz", "za"]

BASE_PARAMS = {
    # R0 tax rate. x = income (6 digits) + status (s single | m married) + dependents (1 digit). y = rate % (2 digits)
    "tax": {"brackets": [(0, 10), (11600, 12), (47150, 22), (100525, 24), (191950, 32), (243725, 35), (609350, 37)],
            "married_mult": 2, "dep_min": 3, "dep_cut": 2},
    # R1 volume discount. x = qty (5 digits) + region (a-e) + tier (g s p) + channel (w web | r retail).
    #    y = discount % (2 digits) = qty tier + tier bonus (+ web bonus), capped for region e.
    "discount": {"qty_tiers": [(0, 0), (100, 5), (500, 10), (2000, 15), (10000, 20)],
                 "tier_bonus": {"g": 2, "s": 0, "p": 5}, "web_bonus": 1, "cap_region": "e", "cap": 10},
    # R2 export screening. x = country (2 letters) + sku (3 letters) + party (3 letters). y = b (block) | a (allow)
    "screen": {"countries": ["ir", "kp", "sy", "cu", "ru"], "skus": ["qzx", "vvk", "jxa", "mpt"],
               "parties": ["zed", "kol", "fyr"]},
    # R3 shipping eligibility. x = weight kg (3 digits) + longest side cm (3 digits) + zone (1-9) + hazmat (y | n).
    #    y = y | n
    "ship": {"max_kg": 70, "max_cm": 150, "max_zone": 6, "hazmat_zone": 4},
    # R4 late fee. x = days overdue (3 digits) + invoice amount (5 digits). y = fee (3 digits)
    "latefee": {"steps": [(0, 0), (16, 25), (31, 50), (61, 100), (91, 200)], "big_amount": 50000, "big_mult": 2},
}
BASE_TAGS = {0: "tax", 1: "discount", 2: "screen", 3: "ship", 4: "latefee"}

# Rules that patches add on free tags
NEW_PARAMS = {
    # R5 return eligibility. x = days since purchase (3 digits) + category (a-e) + condition (n new | u used |
    #    d damaged) + receipt (y | n) + member (y | n). y = y | n
    "returns": {"window": {"a": 30, "b": 30, "c": 14, "d": 90, "e": 0}, "member_extra": 15, "need_receipt": True,
                "damaged_ok": False},
    # R6 free-shipping threshold. x = order total (5 digits) + zone (1-9) + member (y | n) + promo (y | n).
    #    y = y | n
    "freeship": {"threshold": {1: 5000, 2: 5000, 3: 7500, 4: 7500, 5: 10000, 6: 10000, 7: 15000, 8: 15000,
                               9: 20000}, "member_cut": 2500, "promo_free": True},
}


def _step(v: int, steps: list[tuple[int, int]]) -> int:
    out = steps[0][1]
    for lo, r in steps:
        if v >= lo:
            out = r
    return out


def _pad(s: str) -> list[str]:
    return list(s.rjust(L, PAD_OUT))


def evaluate_rule(name: str, p: dict, x: list[str]) -> list[str]:
    s = "".join(x)
    if name == "tax":
        inc, status, dep = int(s[:6]), s[6], int(s[7])
        m = p["married_mult"] if status == "m" else 1
        r = _step(inc, [(lo * m, r) for lo, r in p["brackets"]])
        if dep >= p["dep_min"] and r > 10:
            r -= p["dep_cut"]
        return _pad(f"{r:02d}")
    if name == "discount":
        qty, region, tier, chan = int(s[:5]), s[5], s[6], s[7]
        d = _step(qty, p["qty_tiers"]) + p["tier_bonus"][tier] + (p["web_bonus"] if chan == "w" else 0)
        if region == p["cap_region"]:
            d = min(d, p["cap"])
        return _pad(f"{d:02d}")
    if name == "screen":
        c, sku, party = s[:2], s[2:5], s[5:8]
        return _pad("b" if c in p["countries"] or sku in p["skus"] or party in p["parties"] else "a")
    if name == "ship":
        kg, cm, zone, haz = int(s[:3]), int(s[3:6]), int(s[6]), s[7]
        ok = kg <= p["max_kg"] and cm <= p["max_cm"] and 1 <= zone <= p["max_zone"] and \
            not (haz == "y" and zone >= p["hazmat_zone"])
        return _pad("y" if ok else "n")
    if name == "latefee":
        days, amt = int(s[:3]), int(s[3:8])
        fee = _step(days, p["steps"])
        if amt >= p["big_amount"]:
            fee *= p["big_mult"]
        return _pad(f"{fee:03d}")
    if name == "returns":
        days, cat, cond, rec, mem = int(s[:3]), s[3], s[4], s[5], s[6]
        win = p["window"][cat] + (p["member_extra"] if mem == "y" and p["window"][cat] > 0 else 0)
        ok = days <= win and (rec == "y" or not p["need_receipt"]) and (cond != "d" or p["damaged_ok"])
        return _pad("y" if ok else "n")
    if name == "freeship":
        tot, zone, mem, promo = int(s[:5]), int(s[5]), s[6], s[7]
        thr = p["threshold"][zone] - (p["member_cut"] if mem == "y" else 0)
        return _pad("y" if tot >= thr or (promo == "y" and p["promo_free"]) else "n")
    raise KeyError(name)


# ----------------------------------------------------------------------------------------------- input sampler
def sample_record(name: str, rng: np.random.Generator) -> list[str]:
    d = lambda n, hi=None: f"{rng.integers(0, hi if hi else 10 ** n):0{n}d}"          # noqa: E731
    ch = lambda opts: opts[rng.integers(0, len(opts))]                                 # noqa: E731
    let3 = lambda: "".join(LETTERS[i] for i in rng.integers(0, 26, 3))                 # noqa: E731
    if name == "tax":            # incomes log-uniform-ish so every bracket is populated
        inc = int(min(999999, 10 ** rng.uniform(3, 6)))
        s = f"{inc:06d}" + ch("sm") + d(1, 6)
    elif name == "discount":
        qty = int(min(99999, 10 ** rng.uniform(0, 5)))
        s = f"{qty:05d}" + ch("abcde") + ch("gsp") + ch("wr")
    elif name == "screen":       # listed entries are over-sampled so blocks are not vanishingly rare
        c = ch(COUNTRIES)
        sku = ch(["qzx", "vvk", "jxa", "mpt", "zqx", "zqy", "hhb"]) if rng.random() < 0.25 else let3()
        party = ch(["zed", "kol", "fyr", "brn", "tov"]) if rng.random() < 0.25 else let3()
        s = c + sku + party
    elif name == "ship":
        s = d(3, 150) + d(3, 250) + str(rng.integers(1, 10)) + ch("yn")
    elif name == "latefee":
        s = d(3, 200) + f"{int(min(99999, 10 ** rng.uniform(2, 5))):05d}"
    elif name == "returns":
        s = d(3, 150) + ch("abcde") + ch("nud") + ch("yn") + ch("yn") + "0"
    elif name == "freeship":
        s = f"{int(min(99999, 10 ** rng.uniform(3, 5))):05d}" + str(rng.integers(1, 10)) + ch("yn") + ch("yn")
    else:
        raise KeyError(name)
    assert len(s) == L, (name, s)
    return list(s)


# ----------------------------------------------------------------------------------------------- patch stream
@dataclass
class Patch:
    pid: str
    tag: int
    rule: str
    kind: str                      # "change" | "add"
    spec: str                      # the one-line instruction a user would type
    apply: callable = field(repr=False)


def _set(rule, fn):
    def go(params):
        fn(params[rule])
    return go


def _add(rule):
    def go(params):
        params[rule] = copy.deepcopy(NEW_PARAMS[rule])
    return go


def _brk(p, old_lo, new_lo):
    p["brackets"] = [(new_lo if lo == old_lo else lo, r) for lo, r in p["brackets"]]


PATCHES = [
    Patch("P01", 0, "tax", "change", "tax: the 22% bracket now starts at income 48475 (single; married = 2x).",
          _set("tax", lambda p: _brk(p, 47150, 48475))),
    Patch("P02", 2, "screen", "change", "screen: add country 've' to the blocked countries.",
          _set("screen", lambda p: p["countries"].append("ve"))),
    Patch("P03", 1, "discount", "change", "discount: add a quantity tier: qty >= 5000 gives 18% base discount.",
          _set("discount", lambda p: p.update(qty_tiers=sorted(p["qty_tiers"] + [(5000, 18)])))),
    Patch("P04", 3, "ship", "change", "ship: maximum weight lowered from 70 kg to 68 kg.",
          _set("ship", lambda p: p.update(max_kg=68))),
    Patch("P05", 4, "latefee", "change", "latefee: the 61-90 days overdue fee becomes 120 (was 100).",
          _set("latefee", lambda p: p.update(steps=[(lo, 120 if lo == 61 else f) for lo, f in p["steps"]]))),
    Patch("P06", 2, "screen", "change", "screen: add skus 'zqx' and 'zqy' to the blocked skus.",
          _set("screen", lambda p: p["skus"].extend(["zqx", "zqy"]))),
    Patch("P07", 0, "tax", "change", "tax: the dependents reduction now applies from 2 dependents (was 3).",
          _set("tax", lambda p: p.update(dep_min=2))),
    Patch("P08", 5, "returns", "add",
          "returns (new rule, tag T5): x = days since purchase (3 digits), category a-e, condition (n new, u used, "
          "d damaged), receipt y/n, member y/n, then '0'. Answer y if days <= window and receipt = y and condition "
          "!= d, else n. Window: a 30, b 30, c 14, d 90, e 0 (never returnable); members get +15 days on "
          "categories with a nonzero window.", _add("returns")),
    Patch("P09", 1, "discount", "change", "discount: the region 'e' cap rises from 10% to 12%.",
          _set("discount", lambda p: p.update(cap=12))),
    Patch("P10", 2, "screen", "change", "screen: remove country 'cu' from the blocked countries.",
          _set("screen", lambda p: p["countries"].remove("cu"))),
    Patch("P11", 3, "ship", "change", "ship: hazmat items are now refused from zone 3 upward (was zone 4).",
          _set("ship", lambda p: p.update(hazmat_zone=3))),
    Patch("P12", 0, "tax", "change",
          "tax: new top bracket, 39% from income 800000 (single only; the married threshold 1600000 is out of "
          "range).", _set("tax", lambda p: p["brackets"].append((800000, 39)))),
    Patch("P13", 4, "latefee", "change", "latefee: fees double from invoice amount 40000 (was 50000).",
          _set("latefee", lambda p: p.update(big_amount=40000))),
    Patch("P14", 6, "freeship", "add",
          "freeship (new rule, tag T6): x = order total (5 digits), zone 1-9, member y/n, promo y/n. Answer y if "
          "total >= threshold(zone) - (2500 if member) or promo = y, else n. Threshold: zones 1-2 5000, 3-4 7500, "
          "5-6 10000, 7-8 15000, 9 20000.", _add("freeship")),
    Patch("P15", 5, "returns", "change", "returns: category c window extended from 14 to 21 days.",
          _set("returns", lambda p: p["window"].update(c=21))),
    Patch("P16", 2, "screen", "change", "screen: add party 'brn' to the blocked parties.",
          _set("screen", lambda p: p["parties"].append("brn"))),
    Patch("P17", 1, "discount", "change", "discount: platinum tier bonus rises from +5 to +6.",
          _set("discount", lambda p: p["tier_bonus"].update(p=6))),
    Patch("P18", 6, "freeship", "change", "freeship: member reduction rises from 2500 to 4000.",
          _set("freeship", lambda p: p.update(member_cut=4000))),
    Patch("P19", 3, "ship", "change", "ship: zone 7 becomes serviceable (max zone 6 -> 7).",
          _set("ship", lambda p: p.update(max_zone=7))),
    Patch("P20", 4, "latefee", "change", "latefee: new step, more than 180 days overdue costs 300.",
          _set("latefee", lambda p: p.update(steps=p["steps"] + [(181, 300)]))),
]


class RuleBook:
    """The Python rule engine (ceiling). state = {tag: rule name}, params = {rule name: params}."""

    def __init__(self):
        self.tags = dict(BASE_TAGS)
        self.params = copy.deepcopy(BASE_PARAMS)

    def apply(self, patch: Patch) -> "RuleBook":
        nb = copy.deepcopy(self)
        patch.apply(nb.params)
        nb.tags[patch.tag] = patch.rule
        return nb

    def __call__(self, tag: int, x: list[str]) -> list[str]:
        name = self.tags[tag]
        return evaluate_rule(name, self.params[name], x)


def book_after(n: int) -> RuleBook:
    b = RuleBook()
    for p in PATCHES[:n]:
        b = b.apply(p)
    return b


# ----------------------------------------------------------------------------------------------- splits
# Seeds fixed and pre-registered. Test sets never leave the parent process.
FEWSHOT_SEED, TEST_SEED, AFFECT_SEED, TRAIN_SEED, VAL_SEED = 101, 999, 333, 555, 777


def _ex(tag, x, book):
    return {"tag": tag, "x": x, "y": book(tag, x)}


def records(name: str, n: int, seed: int, exclude: set | None = None, accept=None, max_tries: int = 2_000_000):
    rng, out, seen, tries = np.random.default_rng(seed), [], set(exclude or ()), 0
    while len(out) < n and tries < max_tries:
        tries += 1
        x = sample_record(name, rng)
        if tuple(x) in seen or (accept and not accept(x)):
            continue
        seen.add(tuple(x))
        out.append(x)
    return out


def build_fewshot(tag: int, book: RuleBook, k: int = 8) -> list[dict]:
    """Initial build: k random records per base rule."""
    return [_ex(tag, x, book) for x in records(book.tags[tag], k, FEWSHOT_SEED * 100 + tag)]


def patch_fewshot(pi: int, k: int = 8, n_affected: int = 6) -> list[dict]:
    """Patch pi (0-based): n_affected records whose answer changes (all records for an added rule) + the rest random,
    labelled by the rule book after the patch."""
    p, before, after = PATCHES[pi], book_after(pi), book_after(pi + 1)
    seed = FEWSHOT_SEED * 100 + 50 + pi
    if p.kind == "add":
        xs = records(p.rule, k, seed)
    else:
        aff = lambda x: before(p.tag, x) != after(p.tag, x)                     # noqa: E731
        xs = records(p.rule, n_affected, seed, accept=aff)
        xs += records(p.rule, k - n_affected, seed + 7, exclude={tuple(x) for x in xs})
    return [_ex(p.tag, x, after) for x in xs]


def _all_fewshot_inputs(tag: int) -> set:
    s = {tuple(e["x"]) for e in build_fewshot(tag, RuleBook())} if tag in BASE_TAGS else set()
    for i, p in enumerate(PATCHES):
        if p.tag == tag:
            s |= {tuple(e["x"]) for e in patch_fewshot(i)}
    return s


def test_inputs(tag: int, name: str, n: int = 1000) -> list[list[str]]:
    """General held-out inputs for a tag (labels come from whichever rule book is current)."""
    return records(name, n, TEST_SEED * 100 + tag, exclude=_all_fewshot_inputs(tag))


def affected_inputs(pi: int, n: int = 300) -> list[list[str]]:
    """Held-out inputs whose answer the patch changes (for an added rule: general inputs)."""
    p = PATCHES[pi]
    if p.kind == "add":
        return test_inputs(p.tag, p.rule, n)
    before, after = book_after(pi), book_after(pi + 1)
    excl = _all_fewshot_inputs(p.tag)
    return records(p.rule, n, AFFECT_SEED * 100 + pi, exclude=excl,
                   accept=lambda x: before(p.tag, x) != after(p.tag, x))


def train_inputs(tag: int, name: str, n: int, seed_offset: int = 0) -> list[list[str]]:
    """Training pool for gradient baselines, disjoint from test and affected sets."""
    excl = {tuple(x) for x in test_inputs(tag, name)}
    for i, p in enumerate(PATCHES):
        if p.tag == tag:
            excl |= {tuple(x) for x in affected_inputs(i)}
    return records(name, n, TRAIN_SEED * 100 + tag + seed_offset, exclude=excl)


def fmt(ex: dict) -> str:
    return f"T{ex['tag']} {' '.join(ex['x'])} > {' '.join(ex['y'])}"


def as_text(tag: int, name: str, x: list[str]) -> str:
    """field=value form for the LLM baselines."""
    s = "".join(x)
    f = {"tax": lambda: f"income={int(s[:6])} status={'married' if s[6] == 'm' else 'single'} dependents={s[7]}",
         "discount": lambda: f"qty={int(s[:5])} region={s[5]} tier={ {'g': 'gold', 's': 'silver', 'p': 'platinum'}[s[6]]} "
                             f"channel={'web' if s[7] == 'w' else 'retail'}",
         "screen": lambda: f"country={s[:2]} sku={s[2:5]} party={s[5:8]}",
         "ship": lambda: f"weight_kg={int(s[:3])} longest_side_cm={int(s[3:6])} zone={s[6]} hazmat={s[7]}",
         "latefee": lambda: f"days_overdue={int(s[:3])} invoice_amount={int(s[3:8])}",
         "returns": lambda: f"days_since_purchase={int(s[:3])} category={s[3]} condition="
                            f"{ {'n': 'new', 'u': 'used', 'd': 'damaged'}[s[4]]} receipt={s[5]} member={s[6]}",
         "freeship": lambda: f"order_total={int(s[:5])} zone={s[5]} member={s[6]} promo={s[7]}"}[name]()
    return f"rule={name} {f}"


def answer_text(name: str, y: list[str]) -> str:
    s = "".join(y).lstrip("0") or "0"
    return {"screen": {"b": "block", "a": "allow"}, "ship": {"y": "yes", "n": "no"},
            "returns": {"y": "yes", "n": "no"}, "freeship": {"y": "yes", "n": "no"}}.get(name, {}).get(s, s)
