import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_anonymity import content_text, name_finder

FIND = name_finder({"Jane", "Żółwińska"})


@pytest.mark.parametrize("text", [
    "by Jane.", "Report_B_jane.txt", "author_Jane = 1", "Żółwińska", "zolwinska_1", "ŻÓŁWIŃSKA"])
def test_names_are_found(text):
    assert FIND(text)


@pytest.mark.parametrize("text", ["trojane", "nothing here", ""])
def test_other_words_are_not_flagged(text):
    assert not FIND(text)


def test_compressed_files_are_read():
    assert FIND(content_text("data.csv.gz", gzip.compress(b"a,Jane\n")))
