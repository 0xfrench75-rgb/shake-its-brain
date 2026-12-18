"""Universe Codes: round trip, typo detection, model matching (pure Python)."""

import random

import pytest

from multiverse import codes

MODEL = "Qwen/Qwen3.5-2B"


def test_round_trip_many_seeds_and_sizes():
    rnd = random.Random(0)
    for _ in range(500):
        seed = rnd.randrange(2**32)
        sigma = rnd.choice(codes.SIGMA_BUCKETS)
        code = codes.encode(MODEL, sigma, seed)
        assert len(code) == len("UNI-XXXXX-XXXXX")
        u = codes.decode(code, known_models=[MODEL, "Qwen/Qwen3-0.6B"])
        assert (u.model_id, u.sigma, u.seed) == (MODEL, sigma, seed)


def test_edge_seeds():
    for seed in (0, 1, 2**32 - 1):
        assert codes.decode(codes.encode(MODEL, 0.1, seed)).seed == seed


def test_loose_typing_is_accepted():
    code = codes.encode(MODEL, 0.1, 123456789)
    loose = code.lower().replace("-", " ").replace("uni", "")
    assert codes.decode(loose).seed == 123456789
    # Letters people confuse with digits read as those digits.
    body = code[4:].replace("-", "")
    if "0" in body or "1" in body:
        swapped = body.replace("0", "O").replace("1", "l")
        assert codes.decode(swapped).seed == 123456789


def test_every_single_character_typo_is_caught():
    code = codes.encode(MODEL, 0.15, 987654321).replace("-", "")[3:]
    for i in range(len(code)):
        for c in codes.ALPHABET:
            if c == code[i]:
                continue
            with pytest.raises(ValueError):
                codes.decode(code[:i] + c + code[i + 1:])


def test_unknown_model_and_bad_input():
    u = codes.decode(codes.encode("someone/other-model", 0.05, 7), known_models=[MODEL])
    assert u.model_id is None and u.model_tag == codes.model_tag("someone/other-model")
    with pytest.raises(ValueError):
        codes.encode(MODEL, 0.07, 1)  # not a bucket
    with pytest.raises(ValueError):
        codes.encode(MODEL, 0.1, 2**32)
    with pytest.raises(ValueError):
        codes.decode("UNI-123")
    with pytest.raises(ValueError):
        codes.decode("UNI-UUUUU-UUUUU")


def test_calibration_sizes_all_have_codes():
    from multiverse.calibrate import parse_args

    for sigma in parse_args(["run"]).sigmas:
        codes.sigma_index(sigma)
