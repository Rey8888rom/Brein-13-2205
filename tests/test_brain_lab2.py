import os
import tempfile
import unittest

import numpy as np
from PIL import Image

import brain_lab2 as bl


class EncodingTests(unittest.TestCase):
    def test_text_encoding_is_deterministic(self):
        first = bl.encode_text("Привет, мир!")
        second = bl.encode_text("Привет, мир!")

        self.assertEqual(first.shape, (bl.D,))
        np.testing.assert_array_equal(first, second)
        self.assertIn(set(np.unique(first).tolist()), ({-1.0, 1.0}, {-1.0}, {1.0}))

    def test_image_encoding_has_vector_and_thumbnail(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            path = tmp.name
        try:
            Image.new("L", (64, 32), 128).save(path)
            vector, thumb = bl.encode_image(path)
            self.assertEqual(vector.shape, (bl.D,))
            self.assertEqual(thumb.shape, (bl.THUMB, bl.THUMB))
            self.assertTrue(set(np.unique(vector)).issubset({-1.0, 1.0}))
        finally:
            os.unlink(path)

    def test_silence_is_not_encoded_as_audio_pictures(self):
        silent = np.zeros(bl.SR_WORK, np.float32)
        xs, tabs = bl.encode_audio(silent, bl.SR_WORK)
        self.assertEqual(xs, [])
        self.assertEqual(tabs, [])


class StorageTests(unittest.TestCase):
    def test_block_round_trip(self):
        tissue = bl.Tissue(seed=5)
        ok, result = tissue.learn_item(
            "text",
            bl.TXT,
            "тестовый образ",
            [bl.encode_text("тестовый образ")],
        )
        self.assertTrue(ok, result)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "test_block.npz")
            bl.save_tissue(tissue, path)

            loaded = bl.load_tissue(path)
            self.assertEqual(loaded.n, tissue.n)
            self.assertEqual(len(loaded.items), 1)
            self.assertEqual(loaded.items[0]["label"], "тестовый образ")
            self.assertTrue(os.path.isfile(path + ".bak") or os.path.isfile(path))

    def test_block_store_creates_and_reopens_block(self):
        with tempfile.TemporaryDirectory() as folder:
            store = bl.BlockStore(folder)
            bid = store.start()
            if isinstance(bid, str):
                bid = store.current_id

            store.save_current()
            reopened = bl.BlockStore(folder)
            reopened.start()

            self.assertEqual(reopened.current_id, store.current_id)
            self.assertGreaterEqual(len(reopened.blocks), 1)


if __name__ == "__main__":
    unittest.main()
