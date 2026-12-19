"""Myanmar text helpers: canonical ordering, Zawgyi detection, safe prep.

Pure stdlib (no new runtime dependencies). This module is deliberately NOT a
Zawgyi converter: converting Zawgyi to Unicode correctly needs a font/legacy
mapping table, and a half-right conversion silently corrupts a lecture. It
only

  * reorders combining marks of *Unicode* Myanmar text into the canonical
    storage order fonts expect (normalize_myanmar),
  * flags text that looks like legacy Zawgyi encoding (is_zawgyi), and
  * optionally runs the external ``zg2uni`` command when it is installed
    (prepare_text), always reporting what it did in ``meta``.

Zawgyi detection heuristic
--------------------------
Zawgyi and Unicode Burmese share most codepoints, so detection counts the
patterns where the two encodings differ (see ``zawgyi_score``):

  * U+1031 (vowel E) *before* its consonant, minus consonant-then-U+1031:
    Zawgyi types E first ("ေန"), Unicode types it after ("နေ").  Weight 3.
  * U+1031 at a word/line start followed by a consonant: a Unicode syllable
    never starts with E, so this is strong Zawgyi evidence.  Weight 3 extra.
  * virama U+1039 directly before a medial U+103B-U+103E: Zawgyi encodes
    medials as virama+letter, Unicode never does.  Weight 3.
  * double virama U+1039 U+1039: weight 5.
  * stacked consonant U+1039 between two consonants: weight 2 (Pali loan
    words such as "ဗုဒ္ဓ" legitimately contain one, so a single stack does
    not trigger detection on its own).
  * characters in U+1050-U+106F (Zawgyi repurposes these slots): weight 2.
  * U+1064: weight 2.

Text is Zawgyi when ``score >= max(3, myanmar_chars // 10)``. Texts whose
non-space characters are less than half Myanmar (mostly ASCII/Latin) are
never flagged, and 0-1 Myanmar characters are never flagged. The heuristic
is conservative: a short string with only stacked consonants ("ျမန္မာ") is
ambiguous and may not be flagged; the E-vowel-before-consonant pattern of
running prose is the strongest signal.

Canonical order implemented by normalize_myanmar
------------------------------------------------
For each cluster (base + following marks):

    base [medials U+103B ya, U+103C ra, U+103D wa, U+103E ha]
         [vowels U+1031, U+102D, U+102E, U+102F, U+1030, U+102B, U+102C,
          U+1032-U+1035, U+1057, U+1062-U+1064]
         [U+1036 anusvara, U+1037 dot below, U+103A asat, U+1038 visarga]

Medials use codepoint order (the rendering order fonts expect); the vowel
order is the one seen in normal text ("တော်" = U+1031 U+102C U+103A), and
asat sorts before visarga because "င်း" is stored U+103A U+1038. ZWSP
U+200B is dropped; ZWNJ U+200C / ZWJ U+200D are kept in place (they end a
mark run, so a cluster joined by them is never reordered across the joiner).
Non-Myanmar text is copied untouched, and the function is idempotent.
"""
import re
import shutil
import subprocess

ZWSP = "\u200b"
ZWNJ = "\u200c"
ZWJ = "\u200d"

# Base characters that start a cluster: Burmese consonants + independent
# vowels U+1000-U+102A, great sa U+103F, and the letters of the extended
# blocks (Mon/Shan/Karen) that can carry the same marks.
_BASE_RANGES = ((0x1000, 0x102A), (0x103F, 0x103F), (0x1050, 0x1055),
                (0x105A, 0x105D), (0x1061, 0x1061), (0x1065, 0x1066),
                (0x106E, 0x1070), (0x1075, 0x1081), (0x108E, 0x108E),
                (0xA9E0, 0xA9E4), (0xAA60, 0xAA6F), (0xAA71, 0xAA76))

_MARK_RANKS = {}
for _cp, _rank in {
        0x103B: 10, 0x103C: 20, 0x103D: 30, 0x103E: 40,      # medials
        0x1031: 10, 0x102D: 20, 0x102E: 30, 0x102F: 40,      # vowels
        0x1030: 50, 0x102B: 60, 0x102C: 70, 0x1032: 80,
        0x1033: 85, 0x1034: 86, 0x1035: 87, 0x1057: 90,
        0x1062: 91, 0x1063: 92, 0x1064: 93,
        0x1036: 10, 0x1037: 20, 0x103A: 30, 0x1038: 40,      # trailing marks
}.items():
    # Group 0 = medials, 1 = vowels, 2 = trailing marks.
    _group = 0 if _cp in (0x103B, 0x103C, 0x103D, 0x103E) else (
        1 if _cp in (0x1031, 0x102D, 0x102E, 0x102F, 0x1030, 0x102B, 0x102C,
                     0x1032, 0x1033, 0x1034, 0x1035, 0x1057, 0x1062, 0x1063,
                     0x1064) else 2)
    _MARK_RANKS[_cp] = (_group, _rank)


def _is_base(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _BASE_RANGES)


def _mark_rank(ch):
    return _MARK_RANKS.get(ord(ch))


def normalize_myanmar(text):
    """Reorder Unicode Myanmar combining marks canonically (idempotent).

    NOT a Zawgyi converter: legacy Zawgyi ordering is left as it is (it is
    reported by is_zawgyi/prepare_text instead). ZWSP is dropped; ZWJ/ZWNJ
    are preserved.
    """
    if not text:
        return text
    text = text.replace(ZWSP, "")
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        out.append(ch)
        i += 1
        if not _is_base(ch):
            continue
        run = []
        while i < n and _mark_rank(text[i]) is not None:
            run.append(text[i])
            i += 1
        if len(run) > 1:
            run.sort(key=_mark_rank)  # stable: equal ranks keep their order
        out.extend(run)
    return "".join(out)


# ----------------------------------------------------------------- detection
_MYANMAR_CHAR = re.compile("[\u1000-\u109F\uA9E0-\uA9FF\uAA60-\uAA7F]")
_E_BEFORE_CONSONANT = re.compile("\u1031(?=[\u1000-\u1021])")
# Consonant, optionally with medials, before E: in Unicode E always follows
# its base, so every legitimate E is counted here.
_CONSONANT_BEFORE_E = re.compile("[\u1000-\u1021][\u103B-\u103E]?\u1031")
_E_AT_WORD_START = re.compile("(?:^|\\s)\u1031(?=[\u1000-\u1021])")
_STACKED_CONSONANT = re.compile("[\u1000-\u1021]\u1039[\u1000-\u1021]")
_VIRAMA_MEDIAL = re.compile("\u1039[\u103B-\u103E]")
_EXTENDED_A = re.compile("[\u1050-\u106F]")


def myanmar_char_count(text):
    return len(_MYANMAR_CHAR.findall(text or ""))


def zawgyi_score(text):
    """Weighted count of Zawgyi-typical patterns (see the module docstring)."""
    text = text or ""
    e_net = max(0, len(_E_BEFORE_CONSONANT.findall(text))
                - len(_CONSONANT_BEFORE_E.findall(text)))
    score = 3 * e_net
    score += 3 * len(_E_AT_WORD_START.findall(text))
    score += 3 * len(_VIRAMA_MEDIAL.findall(text))
    score += 5 * text.count("\u1039\u1039")
    score += 2 * len(_STACKED_CONSONANT.findall(text))
    score += 2 * len(_EXTENDED_A.findall(text))
    score += 2 * text.count("\u1064")
    return score


def is_zawgyi(text):
    """True when text looks like legacy Zawgyi-encoded Burmese.

    False for empty text, text with fewer than two Myanmar characters, and
    mostly-ASCII/Latin text. See the module docstring for the signals and
    threshold.
    """
    if not text:
        return False
    mm = myanmar_char_count(text)
    if mm < 2:
        return False
    visible = sum(1 for ch in text if not ch.isspace())
    if visible and mm * 2 < visible:  # mostly ASCII/Latin
        return False
    return zawgyi_score(text) >= max(3, mm // 10)


# ------------------------------------------------------------------- prepare
def prepare_text(text):
    """Normalize text and report what was found.

    Returns ``(prepared_text, meta)`` with
    ``meta = {"zawgyi_suspected": bool, "changed": bool}`` and, when an
    external converter ran, ``meta["converted_with"] = "zg2uni"``.

    Zawgyi text is never converted silently: it is flagged, and only if a
    ``zg2uni`` executable is on PATH is it run (10 s timeout) and its output
    normalized. On any converter failure the normalized original is kept.
    """
    original = text or ""
    suspected = is_zawgyi(original)
    normalized = normalize_myanmar(original)
    meta = {"zawgyi_suspected": suspected, "changed": normalized != original}
    if not suspected:
        return normalized, meta
    converter = shutil.which("zg2uni")
    if not converter:
        return normalized, meta
    try:
        proc = subprocess.run([converter], input=original, capture_output=True,
                              text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return normalized, meta
    if proc.returncode != 0 or not proc.stdout.strip():
        return normalized, meta
    converted = normalize_myanmar(proc.stdout.rstrip("\r\n"))
    meta["changed"] = converted != original
    meta["converted_with"] = "zg2uni"
    return converted, meta
