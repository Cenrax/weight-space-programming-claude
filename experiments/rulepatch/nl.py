"""RulePatch-NL: free-text versions of the RulePatch records (idea #1: rules applied to messy customer requests).

Each request is rendered from a structured record, so its gold answer is exact. 12 phrasing templates per rule:
templates 0-5 are used for every example shown to a method (prompts, fine-tuning, extractor demos); templates
6-11 only for held-out test requests. Numbers appear in varied surface forms (commas, $, words for small counts),
countries by name, codes as codes.
"""
from __future__ import annotations

import zlib

import numpy as np

COUNTRY_NAME = {"us": "the United States", "ca": "Canada", "mx": "Mexico", "br": "Brazil", "ar": "Argentina",
                "gb": "the UK", "fr": "France", "de": "Germany", "it": "Italy", "es": "Spain", "nl": "the Netherlands",
                "be": "Belgium", "se": "Sweden", "no": "Norway", "pl": "Poland", "ch": "Switzerland", "at": "Austria",
                "ie": "Ireland", "pt": "Portugal", "gr": "Greece", "tr": "Turkey", "ru": "Russia", "ua": "Ukraine",
                "ir": "Iran", "sy": "Syria", "kp": "North Korea", "cu": "Cuba", "ve": "Venezuela", "cn": "China",
                "jp": "Japan", "kr": "South Korea", "in": "India", "pk": "Pakistan", "sg": "Singapore",
                "my": "Malaysia", "th": "Thailand", "vn": "Vietnam", "au": "Australia", "nz": "New Zealand",
                "za": "South Africa"}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TIER = {"g": "gold", "s": "silver", "p": "platinum"}
CAT = {"a": "electronics", "b": "apparel", "c": "cosmetics", "d": "furniture", "e": "gift cards"}
COND = {"n": "unopened", "u": "used", "d": "damaged"}


def _num(v: int, rng, money=False) -> str:
    style = rng.integers(0, 3)
    if style == 0:
        s = f"{v:,}"
    elif style == 1:
        s = str(v)
    else:
        s = f"{v:,}".replace(",", " ") if v >= 1000 else str(v)
    return ("$" + s) if money and rng.random() < 0.6 else s


def _small(v: int, rng) -> str:
    return WORDS[v] if rng.random() < 0.5 else str(v)


def render(name: str, x: list[str], tpl: int, rng: np.random.Generator) -> str:
    s = "".join(x)
    if name == "tax":
        inc, st, dep = int(s[:6]), s[6], int(s[7])
        I, D = _num(inc, rng, money=True), _small(dep, rng)
        mar = "married filing jointly" if st == "m" else "single"
        kid = "kids" if dep != 1 else "kid"
        T = [f"What tax rate applies to me? I'm {mar}, income {I}, {D} dependents.",
             f"Income: {I}. Filing status: {mar}. Dependents: {D}. Rate?",
             f"hey, {mar} here with {D} {kid}, made {I} this year - which rate do I pay?",
             f"Please tell me my tax rate. Status {mar}; {D} dependents; annual income {I}.",
             f"I earn {I} a year, I'm {mar} and support {D} dependents. What's my percentage?",
             f"Customer ({mar}, dependents={D}) reports income of {I}. Applicable rate?",
             f"My income last year was {I}. I file as {mar} and have {D} dependents. What rate am I charged?",
             f"rate check pls: {I} income, {mar}, {D} {kid}",
             f"Could you confirm the tax rate for a {mar} filer earning {I} with {D} dependents?",
             f"{mar.capitalize()} taxpayer, {D} dependents, gross income {I} - what percentage applies?",
             f"We have a client who is {mar} with {D} dependents and an income of {I}. What is their rate?",
             f"Tax question: {D} dependents, {mar}, and I made {I}. Which rate?"]
    elif name == "discount":
        q, reg, tier, ch = int(s[:5]), s[5], TIER[s[6]], "online" if s[7] == "w" else "in store"
        Q = _num(q, rng)
        T = [f"What discount do I get on {Q} units? I'm a {tier} customer in region {reg.upper()}, ordering {ch}.",
             f"Quote request: qty {Q}, region {reg.upper()}, {tier} tier, buying {ch}. Discount %?",
             f"hi, {tier} member from region {reg.upper()}, want {Q} pcs {ch} - what's my discount",
             f"Please compute the discount: quantity {Q}, customer tier {tier}, sales region {reg.upper()}, channel {ch}.",
             f"Ordering {Q} items {ch}. Account tier: {tier}. Region: {reg.upper()}. How much off?",
             f"Region {reg.upper()} {tier} account placing an order of {Q} units {ch}. Discount?",
             f"I'd like {Q} units. I'm in region {reg.upper()}, {tier} status, and I'm ordering {ch}. What percent off?",
             f"discount for {Q} pieces? {tier} customer, region {reg.upper()}, purchase made {ch}",
             f"Can you tell me the discount for a {tier} customer in region {reg.upper()} buying {Q} units {ch}?",
             f"Bulk order of {Q} ({ch}), customer is {tier}, located in region {reg.upper()}. Discount rate please.",
             f"A {tier}-tier buyer from region {reg.upper()} wants {Q} units, ordering {ch}. What's the discount?",
             f"Order details - units: {Q}; channel: {ch}; tier: {tier}; region: {reg.upper()}. Discount?"]
    elif name == "screen":
        c, sku, party = COUNTRY_NAME[s[:2]], s[2:5].upper(), s[5:8].upper()
        T = [f"Can we ship SKU {sku} to {c}? The buyer's party code is {party}.",
             f"Export check: destination {c}, item {sku}, counterparty {party}. Block or allow?",
             f"new order from {c} for {sku}, party {party} - are we allowed to sell?",
             f"Please screen this order. Country: {c}. SKU: {sku}. Party: {party}.",
             f"Customer {party} in {c} wants to buy {sku}. Is this permitted?",
             f"Compliance question: {sku} going to party {party} located in {c}?",
             f"We received an order for {sku} from party {party}, shipping to {c}. Can we fulfil it?",
             f"screening req - {c} / {sku} / {party}",
             f"Is it OK to export item {sku} to {c} for the counterparty {party}?",
             f"Party {party} ({c}) is asking for SKU {sku}. Allowed or blocked?",
             f"Before we ship {sku} to {c}, can you check party {party} against our rules?",
             f"Order screening: item {sku}, buyer {party}, destination country {c}. Decision?"]
    elif name == "ship":
        kg, cm, z, hz = int(s[:3]), int(s[3:6]), int(s[6]), s[7] == "y"
        H = rng.choice(["it's hazardous material", "contains hazmat", "classified as hazmat"]) if hz else \
            rng.choice(["no hazardous materials", "non-hazmat", "nothing dangerous"])
        T = [f"Can you ship a {kg} kg parcel, longest side {cm} cm, to zone {z}? {H.capitalize()}.",
             f"Shipping eligibility: weight {kg}kg, max dimension {cm}cm, zone {z}, {H}.",
             f"package is {kg} kilos and {cm} cm long, going to zone {z}, {H} - can it go?",
             f"Please check if this ships: {kg} kg, {cm} cm longest side, delivery zone {z}, {H}.",
             f"I have a box weighing {kg} kg with a longest side of {cm} cm for zone {z}; {H}. Eligible?",
             f"Zone {z} delivery, {kg} kg, {cm} cm, {H}. Can we take it?",
             f"Is a {cm} cm long, {kg} kg package to zone {z} shippable? It's {H}.",
             f"ship ok? zone {z}, {kg}kg, longest {cm}cm, {H}",
             f"We need to send {kg} kg (longest dimension {cm} cm) to zone {z}. {H.capitalize()}. Allowed?",
             f"Parcel: {kg} kilograms, {cm} centimetres on its longest side, destination zone {z}; {H}. Yes or no?",
             f"Can our courier take a {kg}kg item measuring {cm}cm to zone {z}? {H.capitalize()}.",
             f"Eligibility check for zone {z}: {kg} kg / {cm} cm / {H}."]
    elif name == "latefee":
        d, amt = int(s[:3]), int(s[3:8])
        A, Dd = _num(amt, rng, money=True), str(d)
        T = [f"My invoice of {A} is {Dd} days overdue. What's the late fee?",
             f"Late fee check: amount {A}, {Dd} days past due.",
             f"invoice {A}, paying {Dd} days late - how much is the fee?",
             f"Please calculate the late fee for an invoice of {A} that is {Dd} days overdue.",
             f"We're {Dd} days late on a {A} invoice. Fee?",
             f"Customer invoice ({A}) overdue by {Dd} days. Late charge?",
             f"An invoice for {A} went unpaid for {Dd} days past the due date. What fee applies?",
             f"late fee? {Dd} days, invoice total {A}",
             f"How much do I owe in late fees if my {A} bill is {Dd} days overdue?",
             f"Overdue: {Dd} days. Invoice value: {A}. Late fee amount please.",
             f"Our client is {Dd} days behind on an invoice of {A}. What is the penalty fee?",
             f"Fee calculation - days overdue {Dd}, invoice {A}."]
    elif name == "returns":
        d, cat, cond, rec, mem = int(s[:3]), CAT[s[3]], COND[s[4]], s[5] == "y", s[6] == "y"
        R = "I have the receipt" if rec else "I lost the receipt"
        Mm = "I'm a member" if mem else "I'm not a member"
        T = [f"Can I return {cat} I bought {d} days ago? It's {cond}. {R}, and {Mm.lower()}.",
             f"Return request: {cat}, purchased {d} days ago, condition {cond}, receipt {'yes' if rec else 'no'}, member {'yes' if mem else 'no'}.",
             f"bought {cat} {d} days back, item is {cond}, {R.lower()}, {Mm.lower()} - can i return it?",
             f"Please check return eligibility: category {cat}; {d} days since purchase; {cond}; {R.lower()}; {Mm.lower()}.",
             f"{Mm}. I want to return {cond} {cat} from {d} days ago and {R.lower()}. Allowed?",
             f"Customer wants to return {cat} ({cond}) after {d} days. {R}. {Mm}. Eligible?",
             f"It's been {d} days since I bought some {cat}. They're {cond}. {R} and {Mm.lower()}. Can I return them?",
             f"return ok? {cat}, {cond}, {d} days, receipt={'y' if rec else 'n'}, member={'y' if mem else 'n'}",
             f"Is a {cond} {cat} purchase from {d} days ago returnable? {R}; {Mm.lower()}.",
             f"Return eligibility for {cat}: {d} days old, {cond}, {R.lower()}, {Mm.lower()}.",
             f"{R}. {Mm}. The {cat} were bought {d} days ago and are {cond}. Can they come back?",
             f"Returns desk: {d}-day-old {cond} {cat}; {R.lower()}; {Mm.lower()}."]
    elif name == "freeship":
        tot, z, mem, promo = int(s[:5]), int(s[5]), s[6] == "y", s[7] == "y"
        Tt = _num(tot, rng, money=True)
        Mm = "member" if mem else "non-member"
        P = "with a promo code" if promo else "no promo code"
        T = [f"Do I get free shipping? Order total {Tt}, zone {z}, I'm a {Mm}, {P}.",
             f"Free shipping check: total {Tt}, delivery zone {z}, {Mm}, {P}.",
             f"order is {Tt} to zone {z}, {Mm}, {P} - free delivery?",
             f"Please check free-shipping eligibility: {Tt}; zone {z}; {Mm}; {P}.",
             f"{Mm.capitalize()} ordering {Tt} for zone {z}, {P}. Is shipping free?",
             f"Zone {z} order worth {Tt} from a {Mm} ({P}). Free shipping?",
             f"My basket comes to {Tt}. I'm a {Mm} in zone {z}, {P}. Do I qualify for free shipping?",
             f"free ship? {Tt}, z{z}, {Mm}, {P}",
             f"Will an order of {Tt} to zone {z} ship free for a {Mm}, {P}?",
             f"Customer is a {Mm}, zone {z}, cart {Tt}, {P}. Free shipping yes or no?",
             f"Shipping fee waived? {Tt} order, {Mm}, delivery to zone {z}, {P}.",
             f"Free-delivery eligibility - total {Tt}, zone {z}, {Mm}, {P}."]
    else:
        raise KeyError(name)
    return T[tpl]


def request(name: str, x: list[str], split: str, seed: int) -> str:
    """split 'shown' -> templates 0-5; 'test' -> templates 6-11. Deterministic per (record, seed)."""
    rng = np.random.default_rng([seed, zlib.crc32(("".join(x) + name).encode())])
    tpl = int(rng.integers(0, 6)) + (6 if split == "test" else 0)
    return render(name, x, tpl, rng)
