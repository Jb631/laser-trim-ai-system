"""What the shop knows about a model's NAME and its process -- in one place.

MODEL_ALIASES (James, 2026-10-02: "yea you can mearge 7953A with 7953-A. and 7953B with 7953-B"):
the same parts, named both ways by their files -- the only two such twins in the fleet (checked on
the 30 Sep work copy: no other pair of names differs only by a hyphen). Every name a parser reads
and every name a save writes goes through `canonical_model`, so the glued spelling is never stored
again; the rows stored before are renamed once at start-up (database/migrations.py,
`_merge_model_aliases`).

HAND_TRIM_MODELS (James: 8232-1 and 8340-1 are hand-trimmed after the laser; 2026-10-02: "yes
those are hand trim models and we should use 20X"): on these, a laser-stage linearity error up to
20x the spec band is a REAL error -- their ordinary tracks run up to 5-10x -- not a scale fault, so
a file is only "suspect" for its size beyond 20x (`suspect_error_factor`). Add a model here when
James names another one.

PARTS (James, 2026-12-16: "our models use -1,-2 ect not A/B/C we use that for track desination";
"that could be cup A cup B ect, because some models have multiple cups (decks)"): a letter A-E
ENDING a name is a track or a cup of the model named by the rest -- never part of the model
number. The lasers' files name each part as if it were a model (`8508-A`, `7953-1B`, `8506A`);
final test files it under the model and writes the letter after the shop number (`sn12B`). The
stored name is never rewritten -- it is what the file said, and a part keeps its own spec and
its own control charts -- so `split_part` / `model_of` are how anything that counts by MODEL
reads a stored name. 27 trim names are 12 models on the work data of Dec 2026.

TRACKS_ON_ONE_ELEMENT (James, 2026-12-15: "8508 has 4 tracks on the element a,b,c,d"): the
models whose lettered tracks are cut on ONE element in one visit to the laser, so a unit is the
element and passes only when every track does. Measured on the work data: 8508's letters share a
shop number and a day on 92% of unit-days; no other lettered model does on more than 7% -- there
each letter is an element of its own, trimmed under its own shop numbers. Add a model here when
James names another one.
"""
import re
from typing import Optional, Tuple

MODEL_ALIASES = {
    "7953A": "7953-A",
    "7953B": "7953-B",
}

HAND_TRIM_MODELS = frozenset({"8232-1", "8340-1"})

TRACKS_ON_ONE_ELEMENT = frozenset({"8508"})

# A digit, an optional hyphen, ONE letter A-E, the end. "7302-CT" (two letters) and "8711-S" (a
# letter outside A-E) are something else and are left alone.
_PART_RE = re.compile(r"^(.*\d)-?([A-Ea-e])$")
# Final test writes a dash-number variant with a leading zero ("2475-08" for the lasers'
# "2475-8"); the final-test matcher has read the two as one model since 2026-07.
_LEADING_ZERO_RE = re.compile(r"-0+(\d)")

# How many times the spec band a linearity error may be before the file is "suspect" (a scale or
# unit fault, not a measurement -- core/processor.py, `_validate_track_data`).
SUSPECT_ERROR_FACTOR = 10.0
HAND_TRIM_SUSPECT_ERROR_FACTOR = 20.0


def canonical_model(name: Optional[str]) -> Optional[str]:
    """The one stored spelling of a model name (unchanged unless it is a known alias)."""
    if not name:
        return name
    return MODEL_ALIASES.get(name, name)


def split_part(name: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(model, part letter) for a stored name: ("8508", "A") for "8508-A", ("7953-1", "B") for
    "7953-1B", ("6607", None) for "6607". The letter comes back in capitals."""
    if not name:
        return name, None
    name = _LEADING_ZERO_RE.sub(r"-\1", canonical_model(name))
    m = _PART_RE.match(name)
    if m:
        return m.group(1), m.group(2).upper()
    return name, None


def model_of(name: Optional[str]) -> Optional[str]:
    """The model a stored name belongs to: the name without its track or cup letter."""
    return split_part(name)[0]


def part_label(model: Optional[str], letter: Optional[str]) -> str:
    """How a part is called on screen: "track A" where the letters are known to be tracks of one
    element, the bare letter elsewhere (a cup or a track -- the files do not say which)."""
    if not letter:
        return ""
    return f"track {letter}" if model in TRACKS_ON_ONE_ELEMENT else letter


def suspect_error_factor(model: Optional[str]) -> float:
    """The multiple of the spec band beyond which a linearity error marks its file suspect."""
    if canonical_model(model) in HAND_TRIM_MODELS:
        return HAND_TRIM_SUSPECT_ERROR_FACTOR
    return SUSPECT_ERROR_FACTOR
