"""
Pin the hand-written C2PA reader to a real OpenAI manifest.

assets/openai_sample.c2pa is the caBX payload cut out of a gpt-image-2.5-flare
PNG generated on 2026-11-27. If OpenAI changes what it writes, regenerate an
image with example 07, cut a fresh sample, and update these expectations. Don't
loosen them until they pass.

Run it:  python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multimodal import provenance  # noqa: E402

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def _read(name: str) -> bytes:
    with open(os.path.join(ASSETS, name), "rb") as f:
        return f.read()


class TestRecordedManifest(unittest.TestCase):
    def setUp(self):
        self.store = _read("openai_sample.c2pa")

    def test_box_tree(self):
        labels = [line.strip() for line in provenance.jumbf_labels(self.store)]
        self.assertEqual(labels[0], "c2pa")
        self.assertTrue(labels[1].startswith("urn:c2pa:"))
        for label in ("c2pa.actions.v2", "c2pa.hash.data", "c2pa.claim.v2", "c2pa.signature"):
            self.assertIn(label, labels)

    def test_summary(self):
        s = provenance.summarize(self.store)
        self.assertEqual(s["claim_generator"], "OpenAI Media Service API")
        actions = [a["action"] for a in s["actions"]]
        self.assertEqual(actions, ["c2pa.created", "c2pa.converted", "c2pa.watermarked.unbound"])
        created = s["actions"][0]
        self.assertTrue(created["digital_source_type"].endswith("/trainedAlgorithmicMedia"))
        self.assertIn("gpt-image", created["software_agent"])


class TestStripping(unittest.TestCase):
    def test_strip_keeps_pixels_and_drops_record(self):
        png = provenance.attach_manifest(_read("chart.png"), _read("openai_sample.c2pa"))
        self.assertIsNotNone(provenance.find_manifest(png))
        stripped = provenance.strip_ancillary(png)
        self.assertIsNone(provenance.find_manifest(stripped))
        idat = lambda d: [p for t, p in provenance.png_chunks(d) if t == b"IDAT"]  # noqa: E731
        self.assertEqual(idat(png), idat(stripped))
        # Without the record, the file is the original chart again, byte for byte.
        self.assertEqual(stripped, _read("chart.png"))

    def test_plain_asset_has_no_record(self):
        self.assertIsNone(provenance.find_manifest(_read("receipt.png")))


class TestCbor(unittest.TestCase):
    def test_small_values(self):
        # {"a": [1, -2, "x"], "b": true} encoded by hand
        data = bytes.fromhex("a2616183012161786162f5")
        self.assertEqual(provenance.cbor_decode(data), {"a": [1, -2, "x"], "b": True})


if __name__ == "__main__":
    unittest.main()
