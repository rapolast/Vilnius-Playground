#!/usr/bin/env python3
"""Ask the local Gemma (LM Studio, vision) what each flattened street facade looks like.

Reads data\\lithuania\\city\\facade_photos\\fronts.json and its pictures, writes gemma_answers_2.json beside them after
every facade, so it can be stopped and started again. Nothing leaves this PC.

    python BeamNG.Earth\\scripts\\vilnius_facade_recipes_gemma.py [--limit 3] [--url http://127.0.0.1:1234] [--model KEY]
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request

from vilnius_facade_progress import Progress

ROOT = os.environ.get("BNE_VILNIUS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(ROOT, "data", "lithuania", "city", "facade_photos")
OUT = os.path.join(DIR, "gemma_answers_2.json")


def one(*v):
    return {"type": "string", "enum": [*v, "unknown"]}


YES_NO = one("yes", "no")
SEEN = {"type": "string", "enum": ["fully visible", "partly hidden", "mostly hidden"]}     # (always answerable)
COLOUR = {"type": "string", "pattern": "^(#[0-9A-Fa-f]{6}|unknown)$"}
FIELDS = {                                        # what hides the ground floor is asked before what stands there
    "ground_floor_hidden_by": {"type": "array", "items": one("nothing", "tree", "car", "umbrella or terrace", "people",
                                                              "scaffolding", "other"), "minItems": 1, "maxItems": 5},
    "ground_floor_visibility": SEEN,
    "upper_floors_visibility": SEEN,
    "floors_above_ground_floor": one("0", "1", "2", "3", "4", "5"),
    "wall_colour": COLOUR,
    "wall_finish": one("smooth plaster", "plaster with horizontal grooves", "red brick", "stone", "mixed"),
    "ground_floor_has_its_own_colour": YES_NO,
    "ground_floor_colour": COLOUR,
    "upper_window_top": one("square", "round arch", "shallow arch"),
    "ground_window_top": one("square", "round arch", "shallow arch"),
    "window_frame_colour": one("white", "cream", "brown", "dark grey", "green"),
    "window_surround": one("none", "plain flat frame", "frame with ledge above", "frame with triangle pediment above"),
    "surround_colour": COLOUR,
    "ground_floor_left_to_right": {"type": "array", "maxItems": 16,
                                   "items": one("shop window", "window", "house door", "shop door", "gate or passage",
                                                "blank wall")},
    "balcony": YES_NO,
    "shutters": YES_NO,
    "corner_stones_or_pilasters": YES_NO,
    "cornice": one("none", "simple", "rich with small blocks"),
}
SCHEMA = {"type": "object", "properties": FIELDS, "required": list(FIELDS), "additionalProperties": False}
ASK = ("The pictures show the same facade of an old house in Vilnius, straightened from street photos. The facade is the "
       "part in the MIDDLE; a narrow strip of the neighbours may show at the left and right edges: ignore it. It is "
       "{w:.0f} m wide and about {h:.0f} m high to the roof edge.\n"
       "Report only what you can actually see. NEVER guess what stands behind a tree, a parked car, an umbrella, a "
       "terrace or people: use \"unknown\" for that stretch only. Most facades are partly visible: always describe the "
       "visible part, and do not answer \"unknown\" for things you can see. ground_floor_visibility is \"mostly hidden\" "
       "only when less than a third of the ground floor shows. In ground_floor_left_to_right give one entry for each opening from "
       "left to right, and one \"unknown\" for each stretch that is hidden. \"shop window\" only when large display "
       "glass itself is visible; a sign, an awning or a terrace alone is not one. Colours: the paint as it would look on "
       "a cloudy day, #RRGGBB, or \"unknown\".")


def problems(a):
    """What in an answer breaks the form (LM Studio enforces it, this makes sure)."""
    out = [f"missing {k}" for k in FIELDS if k not in a] + [f"extra {k}" for k in a if k not in FIELDS]
    for k, v in a.items():
        f = FIELDS.get(k, {})
        for x, g in [(y, f["items"]) for y in v] if f.get("type") == "array" and isinstance(v, list) else [(v, f)]:
            if not isinstance(x, str) or ("enum" in g and x not in g["enum"]) or (
                    "pattern" in g and not re.match(g["pattern"], x)):
                out.append(f"{k}: {x!r}")
    return out


def cautious(a):
    """A mostly hidden ground floor says nothing sure, whatever the model wrote."""
    if a["ground_floor_visibility"] == "mostly hidden":
        a["ground_floor_left_to_right"] = ["unknown"]
        for k in ("ground_window_top", "ground_floor_has_its_own_colour", "ground_floor_colour"):
            a[k] = "unknown"
    return a


def post(url, body, timeout=300):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def ask(url, model, f):
    parts = [{"type": "text", "text": ASK.format(w=f["length_m"], h=f["height_m"])}]
    for n in f["images"]:
        with open(os.path.join(DIR, n), "rb") as im:
            parts.append({"type": "image_url",
                          "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im.read()).decode()}})
    d = post(url + "/v1/chat/completions", {
        "model": model, "temperature": 0, "seed": 1, "max_tokens": 1500, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": parts}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "facade", "strict": True, "schema": SCHEMA}}})
    t = d["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError("no JSON in the answer: " + t[:120])
    a = json.loads(m.group(0))
    bad = problems(a)
    if bad:
        raise ValueError("not in the asked form: " + "; ".join(bad[:3]))
    return cautious(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:1234")
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    try:
        with urllib.request.urlopen(a.url + "/v1/models", timeout=10) as r:
            ids = [m["id"] for m in json.load(r)["data"]]
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"LM Studio does not answer on {a.url} ({e}). Load Gemma and start its server, then run this again.")
    model = a.model or next((i for i in ids if "gemma" in i.lower()), None)
    if not model:
        sys.exit(f"No Gemma model in LM Studio's list: {ids}")
    with open(os.path.join(DIR, "fronts.json"), encoding="utf-8") as f:
        fronts = json.load(f)["fronts"]
    done = {}
    if os.path.isfile(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = json.load(f)["answers"]
    todo = [f for f in fronts if f["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"Model {model}. {len(done)} facades done before, {len(todo)} to go.", flush=True)
    bad = 0
    with Progress(len(todo)) as bar:
        for i, f in enumerate(todo, 1):
            bar.start(f["id"])
            try:
                done[f["id"]] = ask(a.url, model, f)
            except (OSError, ValueError, KeyError) as e:
                msg = e.read().decode("utf-8", "replace")[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
                bar.done(f"{f['id']} failed: {msg}")
                bad += 1
                if bad >= 3 and bad == i:
                    sys.exit("The first three all failed. Is the loaded Gemma one that can see pictures?")
                continue
            with open(OUT + ".tmp", "w", encoding="utf-8") as o:
                json.dump({"model": model, "answers": done}, o, indent=1, ensure_ascii=False)
            os.replace(OUT + ".tmp", OUT)
            q = done[f["id"]]
            bar.done(f"{f['id']}: {q['floors_above_ground_floor']} upper floors, {q['wall_colour']}, "
                     f"ground floor {q['ground_floor_visibility']}")
    print(f"Done: {len(done)} of {len(fronts)} facades in {OUT}")


if __name__ == "__main__":
    main()
