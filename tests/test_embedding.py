"""Compile the C embedding lookup and check it against fixed Python rows."""

import ctypes
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


# Use distinct, exactly representable FP32 coordinates in the tiny 16 x 8 table.
VOCAB_SIZE = 16
WIDTH = 8
ROWS = [[(token - 8) + col / WIDTH for col in range(WIDTH)]
        for token in range(VOCAB_SIZE)]


class EmbeddingTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind the two buffers and three platform-sized integers used by C."""
        super().setUpClass()
        cls.lookup = cls.library.manti_embedding_f32
        cls.lookup.argtypes = [FLOAT_PTR, FLOAT_PTR, ctypes.c_size_t,
                               ctypes.c_size_t, ctypes.c_size_t]
        cls.lookup.restype = ctypes.c_int

    def setUp(self):
        """Give each test its own flat copy of the shared weight table."""
        self.table = (ctypes.c_float * (VOCAB_SIZE * WIDTH))(
            *(value for row in ROWS for value in row)
        )

    def embed(self, token_id):
        """Check the whole row exactly because lookup performs no arithmetic."""
        output = (ctypes.c_float * WIDTH)(*([float("nan")] * WIDTH))
        self.assertEqual(self.lookup(output, self.table, VOCAB_SIZE, WIDTH, token_id), 0)
        self.assertEqual(list(output), ROWS[token_id])
        return output

    def test_first_and_last_rows(self):
        self.embed(0)
        self.embed(15)

    def test_fixed_prompt(self):
        prompt = [1, 4, 7]
        self.assertEqual([list(self.embed(i)) for i in prompt], [ROWS[i] for i in prompt])

    def test_spider_man_bank(self):
        """Both senses of bank start from the same row in this toy vocabulary."""
        # Lowercase and strip final periods only for this example. A trained
        # tokenizer will supply the actual IDs when the decoder processes text.
        words = "spider-man stood on a bank in west river side stopped doc octopus robbing"
        vocab = {word: i for i, word in enumerate(words.split())}
        sentences = [
            "Spider-Man stood on a Bank in West River Side.",
            "Spider-Man stopped Doc Octopus robbing a bank.",
        ]
        bank_vectors = []
        for sentence in sentences:
            tokens = sentence.lower().rstrip(".").split()
            vectors = [list(self.embed(vocab[word])) for word in tokens]
            bank_vectors.append(vectors[tokens.index("bank")])

        # The context differs, but lookup only sees token ID 4.
        self.assertEqual(bank_vectors, [ROWS[4], ROWS[4]])

    def test_working_vector_preserves_tied_weights(self):
        # Simulate an in-place decoder update and look up the same token again.
        before = bytes(self.table)
        hidden = self.embed(4)
        hidden[0] = 99
        self.assertEqual(bytes(self.table), before)
        self.embed(4)

    def test_invalid_ids_and_dimensions(self):
        """Reject impossible sizes before pointer arithmetic or output writes."""
        maximum = ctypes.c_size_t(-1).value
        limit = maximum // ctypes.sizeof(ctypes.c_float)
        cases = [(16, 8, 16), (16, 8, 9999), (16, 8, maximum),
                 (0, 8, 0), (16, 0, 0), (limit, 2, 0), (1, limit + 1, 0)]
        for vocab, width, token in cases:
            with self.subTest(vocab=vocab, width=width, token=token):
                output = (ctypes.c_float * WIDTH)(*([42] * WIDTH))
                self.assertEqual(self.lookup(output, self.table, vocab, width, token), -1)
                self.assertEqual(list(output), [42] * WIDTH)

    def test_missing_pointers(self):
        output = (ctypes.c_float * WIDTH)()
        self.assertEqual(self.lookup(None, self.table, VOCAB_SIZE, WIDTH, 0), -1)
        self.assertEqual(self.lookup(output, None, VOCAB_SIZE, WIDTH, 0), -1)


if __name__ == "__main__":
    unittest.main()
