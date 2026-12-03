# Copyright 2021-2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for transformer_grammars.data.sp_utils."""

import io
import unittest

from transformer_grammars.data import sp_utils

# A synthetic SentencePiece vocabulary mimicking the layout produced by
# `example/prepare_data.sh`: the meta symbols and the learned (terminal) pieces
# come first, followed by the user_defined_symbols, i.e. the treebank
# non-terminals.  The latter contain annotated labels such as `NP-SBJ`,
# `WHNP-1` or `(:` which a plain `[A-Z]+` pattern would fail to recognise.
_VOCAB_WITH_ANNOTATED_NTS = """\
<pad>	0
<s>	0
</s>	0
<unk>	0
▁	0
▁the	0
▁cat	0
▁dog	0
(ADJP	0
(ADJP-1	0
(ADJP-ADV	0
(ADVP	0
(NP	0
(NP-SBJ	0
(WHNP-1	0
(:	0
ADJP)	0
ADJP-1)	0
ADVP)	0
NP)	0
NP-SBJ)	0
WHNP-1)	0
:)	0
"""


def _interval_from_list(l):
  """Checks that `l` is a contiguous interval, as required downstream."""
  minval, maxval = min(l), max(l)
  if len(set(l)) != len(l):
    raise ValueError("The list contains duplicated elements.")
  if set(range(minval, maxval + 1)) == set(l):
    return (minval, maxval + 1)
  raise ValueError(
      "The values in the list do not exactly correspond to an interval."
  )


def _load_vocab(vocab_str):
  return sp_utils.SentencePieceVocab.from_vocab_file(io.StringIO(vocab_str))


class SentencePieceVocabTest(unittest.TestCase):

  def test_annotated_non_terminals_are_classified_as_non_terminals(self):
    vocab = _load_vocab(_VOCAB_WITH_ANNOTATED_NTS)
    opening_tokens = [vocab.dictionary[idx] for idx in vocab.opening_nts]
    closing_tokens = [vocab.dictionary[idx] for idx in vocab.closing_nts]
    self.assertIn("(NP-SBJ", opening_tokens)
    self.assertIn("(WHNP-1", opening_tokens)
    self.assertIn("(ADJP-1", opening_tokens)
    self.assertIn("(:", opening_tokens)
    self.assertIn("NP-SBJ)", closing_tokens)
    self.assertIn("WHNP-1)", closing_tokens)
    self.assertIn("ADJP-1)", closing_tokens)
    self.assertIn(":)", closing_tokens)
    # Annotated non-terminals must not leak into the terminal list.
    for token in ("(ADJP-1", "(WHNP-1", "NP-SBJ)"):
      self.assertNotIn(vocab.dictionary[token], vocab.terminals)

  def test_opening_and_closing_nts_form_contiguous_intervals(self):
    vocab = _load_vocab(_VOCAB_WITH_ANNOTATED_NTS)
    # `TokenTypeRanges.from_sentencepiece_vocab` requires the opening and
    # closing non-terminal ID lists to be contiguous intervals.  A single
    # mis-classified annotated non-terminal (e.g. `(NP-SBJ`) would otherwise
    # raise a ValueError during training.
    _interval_from_list(vocab.opening_nts)
    _interval_from_list(vocab.closing_nts)
    _interval_from_list(vocab.terminals + [vocab.whitespace])

  def test_terminals_and_whitespace_unchanged(self):
    vocab = _load_vocab(_VOCAB_WITH_ANNOTATED_NTS)
    self.assertEqual(vocab.whitespace, 4)
    for terminal in ("▁the", "▁cat", "▁dog"):
      idx = vocab.dictionary[terminal]
      self.assertIn(idx, vocab.terminals)
      self.assertIn(idx, vocab.whitespace_prefixed_terminals)

  def test_lone_parens_are_terminals(self):
    vocab = _load_vocab(
        "<pad>\t0\n<s>\t0\n</s>\t0\n<unk>\t0\n▁\t0\n(\t0\n)\t0\n"
    )
    self.assertEqual(vocab.opening_nts, [])
    self.assertEqual(vocab.closing_nts, [])
    self.assertEqual(vocab.terminals, [5, 6])


if __name__ == "__main__":
  unittest.main()
