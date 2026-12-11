"""Compare every occupied and empty native shortcut slot with exhaustive BPE replay."""

import ctypes
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache

from halo.data.pipeline import byte_bpe, native_library
from tests.common.models import QWEN3_4B_INSTRUCT


@pytest.fixture(scope="module")
def compare_shortcuts():
    source = Path(__file__).with_name("bpe_shortcuts.c")
    with native_library._build_directory() as directory:
        library = Path(directory) / "shortcuts.so"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O1",
                "-march=native",
                "-pthread",
                "-shared",
                "-fPIC",
                "-I",
                Path(byte_bpe.__file__).parent,
                source,
                "-o",
                library,
            ],
            check=True,
            env={**os.environ, "TMPDIR": directory},
        )
        compare = ctypes.CDLL(str(library)).shortcuts_match
    compare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    compare.restype = ctypes.c_int
    return compare


def test_shortcut_tables_match_replay_on_adversarial_ranks(compare_shortcuts):
    rng = random.Random(98432)
    for seed in range(1024):
        alphabet = np.asarray(rng.sample(range(256), 256), dtype=np.int32)
        # Frequent equal pairs, alternate splits of one spelling and conflicting boundary merges.
        ids = {bytes([b]): int(alphabet[b]) for b in range(256)}
        words = [b"a", b"b", b"c"]
        rules = []
        # xxx merges xx on its left. yyy cannot use the same rank on its right first.
        for char in (b"x", b"y"):
            ids[char * 2] = len(ids)
            ids[char * 3] = len(ids)
            halves = (char * 2, char) if char == b"x" else (char, char * 2)
            rules.extend([(ids[char], ids[char], ids[char * 2]), (ids[halves[0]], ids[halves[1]], ids[char * 3])])
        for _ in range(150):
            a, b = rng.choices(words, k=2)
            word = a + b
            if len(word) > 32:
                continue
            if word not in ids:
                ids[word] = len(ids)
                words.append(word)
            rules.append((ids[a], ids[b], ids[word]))
        rules += rng.choices(rules, k=25)
        if seed % 2:
            rng.shuffle(rules)
        # The production index is only enabled on models with at least 4096 merges.
        merges = np.empty((4096, 3), dtype=np.int32)
        merges[: len(rules)] = rules
        extra = np.arange(len(merges) - len(rules))
        merges[len(rules) :, 0] = alphabet[extra // 64]
        merges[len(rules) :, 1] = alphabet[extra % 64]
        merges[len(rules) :, 2] = len(ids) + extra
        assert compare_shortcuts(alphabet.ctypes.data, merges.ctypes.data, len(merges)) == 1, seed


def test_qwen3_shortcut_tables_match_replay(compare_shortcuts):
    ref_root = os.environ.get("REF_ROOT")
    path = Path(ref_root) / "tokenizers/qwen3-4b/tokenizer.json" if ref_root else None
    if path is None or not path.is_file():
        cached = try_to_load_from_cache(QWEN3_4B_INSTRUCT, "tokenizer.json")
        if not isinstance(cached, str):
            pytest.skip("needs cached Qwen3-4B tokenizer or REF_ROOT")
        path = Path(cached)
    alphabet, merges = byte_bpe._bpe_tables(json.loads(path.read_bytes())["model"])
    assert compare_shortcuts(alphabet.ctypes.data, merges.ctypes.data, len(merges)) == 1
