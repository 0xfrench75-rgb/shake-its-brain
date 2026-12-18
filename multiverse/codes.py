"""Universe Codes: a short, typeable name for one universe, like ``UNI-7K3QM-X2D9A``.

A code holds everything needed to rebuild a universe exactly (decoding is greedy, so the
same model, noise size and seed always give the same answers):

* a format version (1 bit, currently 0)
* the model, as an 8-bit tag (CRC-32 of the lower-cased model id, low byte). A tag can be
  shared by two models, so ``decode`` takes the list of model ids an app knows and
  names the one that matches.
* the noise size, as an index into ``SIGMA_BUCKETS`` (4 bits). Only those sizes have codes.
* the seed (32 bits)

That is 45 bits, nine characters of Crockford base32 (no I, L, O or U, case ignored), plus
one Luhn mod 32 check character, which catches every single mistyped character and most
swaps of two neighbours.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Iterable

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32
_VALUE = {c: i for i, c in enumerate(ALPHABET)}
_VALUE.update({"O": 0, "I": 1, "L": 1})  # common misreadings
SIGMA_BUCKETS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
VERSION = 0
PREFIX = "UNI"


@dataclass(frozen=True)
class Universe:
    model_tag: int
    model_id: str | None  # filled in by decode when a known model has this tag
    sigma: float
    seed: int


def model_tag(model_id: str) -> int:
    return zlib.crc32(model_id.strip().lower().encode()) & 0xFF


def sigma_index(sigma: float) -> int:
    for i, s in enumerate(SIGMA_BUCKETS):
        if abs(s - sigma) < 1e-9:
            return i
    raise ValueError(f"sigma {sigma} has no code; use one of {SIGMA_BUCKETS}")


def _luhn_check(values: list[int]) -> int:
    """Luhn mod N check value for a list of base-32 digits."""
    n = len(ALPHABET)
    total, factor = 0, 2
    for v in reversed(values):
        addend = factor * v
        total += addend // n + addend % n
        factor = 1 if factor == 2 else 2
    return (n - total % n) % n


def encode(model_id: str, sigma: float, seed: int) -> str:
    if not 0 <= seed < 2**32:
        raise ValueError("seed must fit in 32 bits")
    bits = (VERSION << 44) | (model_tag(model_id) << 36) | (sigma_index(sigma) << 32) | seed
    digits = [(bits >> (5 * k)) & 31 for k in range(8, -1, -1)]
    digits.append(_luhn_check(digits))
    s = "".join(ALPHABET[d] for d in digits)
    return f"{PREFIX}-{s[:5]}-{s[5:]}"


def decode(code: str, known_models: Iterable[str] = ()) -> Universe:
    """Parse a code. Dashes, spaces, case and the UNI prefix are optional."""
    s = code.strip().upper().replace("-", "").replace(" ", "")
    if s.startswith(PREFIX):
        s = s[len(PREFIX):]
    if len(s) != 10:
        raise ValueError("a Universe Code has 10 characters after UNI")
    try:
        digits = [_VALUE[c] for c in s]
    except KeyError as e:
        raise ValueError(f"{e.args[0]!r} is not a Universe Code character") from None
    if _luhn_check(digits[:9]) != digits[9]:
        raise ValueError("check character doesn't match: the code was mistyped")
    bits = 0
    for d in digits[:9]:
        bits = (bits << 5) | d
    if bits >> 44 != VERSION:
        raise ValueError("unknown Universe Code version")
    tag = (bits >> 36) & 0xFF
    matches = [m for m in known_models if model_tag(m) == tag]
    return Universe(
        model_tag=tag,
        model_id=matches[0] if len(matches) == 1 else None,
        sigma=SIGMA_BUCKETS[(bits >> 32) & 0xF],
        seed=bits & 0xFFFFFFFF,
    )
