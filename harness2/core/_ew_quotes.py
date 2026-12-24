# Copied unchanged from evidence-wiki, workspace-template/scripts/_core_quotes.py at 81307d1:
# `normalize_quote_text` and the two constants it uses.
#
# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2026 EvidenceWiki contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Fold a quote and its source to one form, so typographic differences do not matter."""

from __future__ import annotations

import re
import unicodedata

_QUOTE_NORMALIZATION_TRANSLATION = str.maketrans(
    {
        "‘": "'",  # left single quotation mark
        "’": "'",  # right single quotation mark / apostrophe
        "‚": "'",  # single low-9 quotation mark
        "‛": "'",  # single high-reversed-9 quotation mark
        "“": '"',  # left double quotation mark
        "”": '"',  # right double quotation mark
        "„": '"',  # double low-9 quotation mark
        "‟": '"',  # double high-reversed-9 quotation mark
        "­": "",  # soft hyphen
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
    }
)
_LINE_BREAK_HYPHEN_RE = re.compile(r"-[ \t]*\n[ \t]*")


def normalize_quote_text(value: str, *, dehyphenate_line_breaks: bool = False) -> str:
    """Normalize whitespace, case, and common PDF/Unicode extraction artifacts.

    NFKC folds compatibility variants (ligatures, full-width forms); curly
    quotes/apostrophes, dashes, and the soft hyphen are mapped to plain ASCII.
    Callers evaluate both retained-hyphen and dehyphenated line-break variants so
    legitimate compound words and extraction-wrapped words remain distinguishable.
    """
    text = unicodedata.normalize("NFKC", value)
    text = text.translate(_QUOTE_NORMALIZATION_TRANSLATION)
    text = _LINE_BREAK_HYPHEN_RE.sub("" if dehyphenate_line_breaks else "-", text)
    return " ".join(text.split()).casefold()
