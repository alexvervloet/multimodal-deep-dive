"""
Example 11: the "made by AI" record inside a generated image (offline, no key).

Since 2 August 2026, EU AI Act Article 50(2) requires the PROVIDER of a system
that generates images, audio, video, or text to mark the output in a
machine-readable way. For gpt-image, the provider is OpenAI, and OpenAI does it:
its PNGs carry a signed C2PA record (Content Credentials) in a `caBX` chunk.

This example opens that record by hand, then shows how easily it disappears.

  1. Find the caBX chunk among the PNG's chunks.
  2. Walk the JUMBF box tree inside it and print the labels.
  3. Decode the CBOR that says who made the file and how.
  4. Re-save the PNG with only the chunks needed to draw it. The pixels are
     byte-for-byte the same. The record is gone.
  5. If Pillow happens to be installed, re-save with Pillow too (optional).

Which image it reads:

  * If you ran example 07, `out/generated.png` is a real, untouched API output,
    and this example reads it.
  * Otherwise it uses `assets/openai_sample.c2pa`. That is the real manifest
    store cut out of a gpt-image-2.5-flare PNG generated on 2026-11-27. It gets
    attached to the repo's self-made chart.png so there is a PNG to work on.
    The record's hash was computed over the ORIGINAL picture, so a real C2PA
    validator would report a mismatch on this demo file. That is correct
    behaviour, and this example never validates anything. It only reads labels.

What this example cannot show offline: whether the signature is valid (use a
validator such as `c2patool`), and the invisible SynthID watermark OpenAI says
it also adds. The watermark lives in the pixels and has no public offline
detector. OpenAI's checker is at openai.com/verify.

Run it:

    python examples/11_content_provenance.py
    python examples/11_content_provenance.py path/to/any.png
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multimodal import provenance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
REAL_OUTPUT = os.path.join(ROOT, "out", "generated.png")


def load_subject() -> tuple[bytes, str]:
    """Pick the PNG to inspect and say honestly where it came from."""
    if len(sys.argv) > 1:
        path = sys.argv[1]
        with open(path, "rb") as f:
            return f.read(), f"{path} (your file)"
    if os.path.exists(REAL_OUTPUT):
        with open(REAL_OUTPUT, "rb") as f:
            data = f.read()
        if provenance.find_manifest(data):
            return data, "out/generated.png (a real, untouched output from example 07)"
    with open(os.path.join(ASSETS, "chart.png"), "rb") as f:
        chart = f.read()
    with open(os.path.join(ASSETS, "openai_sample.c2pa"), "rb") as f:
        store = f.read()
    return provenance.attach_manifest(chart, store), (
        "assets/chart.png + the real manifest from assets/openai_sample.c2pa\n"
        "  (demo file: the record was made for a different picture, so a validator\n"
        "   would flag the hash. We only read labels here.)"
    )


def show_chunks(png: bytes) -> None:
    for ctype, payload in provenance.png_chunks(png):
        note = "  <- the C2PA record" if ctype == b"caBX" else ""
        print(f"    {ctype.decode('latin-1'):5} {len(payload):>9,} bytes{note}")


png, source = load_subject()
print(f"Inspecting: {source}\n")

print("1. The PNG's chunks")
show_chunks(png)

store = provenance.find_manifest(png)
if store is None:
    print(
        "\nNo caBX chunk, so no C2PA record in this file. Either nothing added one,\n"
        "or something stripped it. A missing record proves nothing either way."
    )
    sys.exit(0)

print("\n2. The JUMBF box tree inside caBX (labels only)")
for line in provenance.jumbf_labels(store):
    print(f"    {line}")

print("\n3. What the record claims")
summary = provenance.summarize(store)
print(f"    claim generator: {summary['claim_generator']}")
for a in summary["actions"]:
    print(f"    action: {a['action']}")
    if a["software_agent"]:
        print(f"      software agent: {a['software_agent']}")
    if a["digital_source_type"]:
        print(f"      digital source type: {a['digital_source_type'].rsplit('/', 1)[-1]}")
print(
    "    'trainedAlgorithmicMedia' is the IPTC term for content made by a trained model.\n"
    "    A 'c2pa.watermarked...' action records that an invisible watermark was added."
)

print("\n4. Re-save with only the chunks a decoder needs")
stripped = provenance.strip_ancillary(png)
show_chunks(stripped)
same_pixels = [p for t, p in provenance.png_chunks(png) if t == b"IDAT"] == [
    p for t, p in provenance.png_chunks(stripped) if t == b"IDAT"
]
print(f"    pixel data (IDAT) byte-identical: {same_pixels}")
print(f"    C2PA record still present:        {provenance.find_manifest(stripped) is not None}")

print("\n5. Re-save with Pillow (optional)")
try:
    import io

    from PIL import Image  # type: ignore[import-not-found]

    buf = io.BytesIO()
    Image.open(io.BytesIO(png)).save(buf, format="PNG")
    kept = provenance.find_manifest(buf.getvalue()) is not None
    print(f"    Pillow open() then save(): C2PA record still present: {kept}")
except ImportError:
    print("    Pillow is not installed, so this step is skipped. It is not a")
    print("    dependency of this repo. The README records what it did when measured.")

print(
    "\nThe picture is the same. The 'made by AI' record is not. That is why the\n"
    "Code of Practice asks providers for a second layer, a watermark in the pixels,\n"
    "and why Article 50(4) puts a separate, visible duty on you, the deployer:\n"
    "if your app shows a deepfake, label it where people see it. The provider's\n"
    "metadata does not do that job for you."
)
