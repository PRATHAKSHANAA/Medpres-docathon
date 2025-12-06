# generate_seq2seq_pairs.py
import random
import json
import argparse
from pathlib import Path

#  pip install faker
try:
    from faker import Faker
    FA = Faker()
except Exception:
    FA = None


# Config: canonical seeds

# Each canonical entry is a dict: drug, dose_value, dose_unit, route, frequency, duration, form (caps/tab)
SEED_CANONICAL = [
    {"drug":"Azithromycin", "dose":"500 mg", "route":"PO", "frequency":"once daily", "duration":"3 days", "form":"tablet"},
    {"drug":"Amoxicillin", "dose":"500 mg", "route":"PO", "frequency":"three times daily", "duration":"5 days", "form":"capsule"},
    {"drug":"Cefixime", "dose":"400 mg", "route":"PO", "frequency":"twice daily", "duration":"7 days", "form":"tablet"},
    {"drug":"Paracetamol", "dose":"500 mg", "route":"PO", "frequency":"two times daily", "duration":"5 days", "form":"tablet"},
    {"drug":"Ciprofloxacin", "dose":"500 mg", "route":"PO", "frequency":"twice daily", "duration":"7 days", "form":"tablet"},
    {"drug":"Nitrofurantoin", "dose":"100 mg", "route":"PO", "frequency":"twice daily", "duration":"5 days", "form":"capsule"},
    {"drug":"Azithromycin", "dose":"250 mg", "route":"PO", "frequency":"once daily", "duration":"5 days", "form":"tablet"},
    {"drug":"Doxycycline", "dose":"100 mg", "route":"PO", "frequency":"twice daily", "duration":"7 days", "form":"capsule"},
    {"drug":"Metronidazole", "dose":"400 mg", "route":"PO", "frequency":"three times daily", "duration":"5 days", "form":"tablet"},
    {"drug":"Amoxicillin-clavulanate", "dose":"625 mg", "route":"PO", "frequency":"twice daily", "duration":"5 days", "form":"tablet"},
]


# Helpers: transformations

abbr_map = {
    "once daily": ["OD","od","once daily","qd","q.d."],
    "twice daily": ["BD","bd","twice daily","bid","b.i.d."],
    "three times daily": ["TDS","tds","three times daily","tid","t.i.d."],
    "two times daily": ["BID","bid","2x/day"],
    "every 8 hours": ["q8h","every 8 hrs","q8"],
}

unit_map = {
    "mg": ["mg","milligram","milligrams","m g","milli g"],
    "g": ["g","gram","grams"],
    "mcg": ["mcg","microgram","mcg","µg"]
}

route_map = {
    "PO": ["PO","oral","by mouth","p.o."],
    "IV": ["IV","intravenous","i.v."],
}

form_map = {
    "tablet": ["tablet","tab","tabs","tablet(s)","tab(s)"],
    "capsule": ["capsule","cap","caps","cap(s)"]
}

def random_typo(s):
    # simple typo generator: swap two adjacent chars or remove a char
    if len(s) < 4:
        return s
    r = random.random()
    if r < 0.4:
        # swap adjacent
        i = random.randint(0, len(s)-2)
        lst = list(s)
        lst[i], lst[i+1] = lst[i+1], lst[i]
        return "".join(lst)
    elif r < 0.7:
        # remove char
        i = random.randint(0, len(s)-1)
        return s[:i] + s[i+1:]
    else:
        # replace char with nearby letter
        i = random.randint(0, len(s)-1)
        return s[:i] + random.choice("abcdefghijklmnopqrstuvwxyz") + s[i+1:]

def pick_abbr(freq):
    return random.choice(abbr_map.get(freq, [freq]))

def pick_unit(unit):
    return random.choice(unit_map.get(unit, [unit]))

def pick_route(rt):
    return random.choice(route_map.get(rt, [rt]))

def pick_form(f):
    return random.choice(form_map.get(f, [f]))

def shuffle_order(parts):
    # sometimes clinicians write: dose + drug, or drug + dose, or route at end etc.
    orders = [
        ["drug","dose","form","freq","dur"],
        ["drug","form","dose","freq","dur"],
        ["dose","drug","freq","dur"],
        ["drug","freq","dose","dur"],
        ["form","drug","dose","freq","dur"],
    ]
    order = random.choice(orders)
    out = []
    for k in order:
        if k in parts and parts[k]:
            out.append(parts[k])
    return " ".join(out)

def random_spacing_punct(s):
    choices = [s, s.replace(" ", ""), s.replace(" ", "  "), s.replace(" ", " / ")]
    return random.choice(choices)

def maybe_add_note(s):
    # add a small note or instruction sometimes
    notes = ["after food", "before food", "with water", "empty stomach", "if required", "prn"]
    if random.random() < 0.25:
        return s + " " + random.choice(notes)
    return s

def generate_noisy_variant(canon):
    # Build canonical string
    canonical = f"{canon['drug']} {canon['dose']} {canon['route']} {canon['frequency']} for {canon['duration']}"
    # Build components dict for permutations
    parts = {
        "drug": canon['drug'],
        "dose": canon['dose'],
        "form": pick_form(canon.get("form","")),
        "freq": pick_abbr(canon['frequency']),
        "dur": canon['duration'],
        "route": pick_route(canon['route']),
    }

    # Randomly apply typos to drug name
    if random.random() < 0.12:
        parts["drug"] = random_typo(parts["drug"])

    # Randomly abbreviate dose unit (e.g., 500 mg -> 500mg or 0.5 g)
    if random.random() < 0.12:
        # try unit change between mg <-> g
        if "mg" in parts["dose"]:
            val = parts["dose"].split()[0]
            try:
                mg = float(val)
                if mg >= 1000 and random.random() < 0.5:
                    parts["dose"] = f"{mg/1000} g"
                else:
                    parts["dose"] = parts["dose"].replace(" ", "")
            except Exception:
                pass
    # Randomly insert slash or dots in frequency
    if random.random() < 0.2:
        parts["freq"] = parts["freq"].replace(" ", "")

    # With some prob change hyphenation / punctuation
    noisy = shuffle_order(parts)
    noisy = random_spacing_punct(noisy)
    noisy = maybe_add_note(noisy)
    # Sometimes prepend prescriber shorthand
    if FA and random.random() < 0.15:
        noisy = FA.first_name() + " Rx: " + noisy
    # Slight chance to add numeric shorthand like "x3" or "×3"
    if random.random() < 0.18:
        noisy = noisy + f" x{random.choice([3,5,7])}"
    # whitespace trim
    noisy = " ".join(noisy.split())
    return noisy, canonical


# Main generator

def generate(output_path: Path, n_samples: int = 20000, seed: int = 42, extra_seeds_path: Path = None):
    random.seed(seed)
    pairs = []
    # load extra canonical seeds if given
    extra_seeds = []
    if extra_seeds_path and extra_seeds_path.exists():
        with open(extra_seeds_path, "r", encoding="utf-8") as f:
            extra_seeds = json.load(f)
    pool = SEED_CANONICAL + extra_seeds
    for i in range(n_samples):
        canon = random.choice(pool)
        noisy, canonical = generate_noisy_variant(canon)
        pairs.append({"input": noisy, "target": canonical})
    # write jsonl
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fw:
        for p in pairs:
            fw.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} pairs to {output_path}")

# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="seq2seq_pairs.jsonl")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra", type=str, default=None, help="path to extra canonical seeds JSON (list of dicts)")
    args = parser.parse_args()
    generate(Path(args.out), args.n, args.seed, Path(args.extra) if args.extra else None)