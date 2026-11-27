"""
multimodal/provenance.py: read C2PA content credentials by hand.

When OpenAI's image API returns a PNG, the file carries a signed record that
says "an AI made this". The standard is C2PA (Content Credentials). In a PNG
the record sits in its own chunk, `caBX`, next to the pixels. Inside that chunk
is a JUMBF box tree, and inside the boxes are small CBOR documents.

This module reads all three layers with the standard library only:

  png_chunks(data)          -> [(type, payload), ...]
  find_manifest(png)        -> the caBX payload, or None
  jumbf_labels(store)       -> the box tree as indented labels
  summarize(store)          -> who made it, with what, and which actions
  strip_ancillary(png)      -> the PNG with only the chunks needed to draw it
  attach_manifest(png, m)   -> the PNG with a caBX chunk inserted after IHDR

What it does NOT do: check the signature or the hash that binds the record to
the pixels. That needs X.509 and COSE code. Use a real validator for that,
such as the open-source `c2patool`. Reading the labels tells you what the file
claims. Only a validator tells you whether the claim is intact.
"""

import struct
import zlib

PNG_SIG = b"\x89PNG\r\n\x1a\n"

# The four chunk types a decoder needs to draw the picture. Everything else is
# "ancillary": a decoder may skip it, and many tools drop it when they re-save.
CRITICAL = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}


# ---------------------------------------------------------------------------
# PNG chunks
# ---------------------------------------------------------------------------
def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Split a PNG into (type, payload) pairs. Each chunk is length + type + data + CRC."""
    if data[:8] != PNG_SIG:
        raise ValueError("Not a PNG file.")
    chunks, i = [], 8
    while i < len(data):
        (length,) = struct.unpack(">I", data[i : i + 4])
        ctype = data[i + 4 : i + 8]
        chunks.append((ctype, data[i + 8 : i + 8 + length]))
        i += 12 + length
    return chunks


def _chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def build_png(chunks: list[tuple[bytes, bytes]]) -> bytes:
    return PNG_SIG + b"".join(_chunk(t, p) for t, p in chunks)


def find_manifest(png: bytes) -> bytes | None:
    """Return the C2PA manifest store (the caBX payload), or None if there isn't one."""
    for ctype, payload in png_chunks(png):
        if ctype == b"caBX":
            return payload
    return None


def strip_ancillary(png: bytes) -> bytes:
    """Keep only the chunks needed to draw the image. The pixels are untouched."""
    return build_png([(t, p) for t, p in png_chunks(png) if t in CRITICAL])


def attach_manifest(png: bytes, store: bytes) -> bytes:
    """Insert a caBX chunk right after IHDR, where OpenAI's files put it."""
    chunks = [(t, p) for t, p in png_chunks(png) if t != b"caBX"]
    return build_png(chunks[:1] + [(b"caBX", store)] + chunks[1:])


# ---------------------------------------------------------------------------
# JUMBF boxes (ISO 19566-5). A box is: 4-byte size, 4-byte type, payload.
# A 'jumb' superbox holds a 'jumd' description box (which carries the label)
# followed by content boxes such as 'cbor', 'json', or more 'jumb' boxes.
# ---------------------------------------------------------------------------
def _boxes(data: bytes):
    i = 0
    while i + 8 <= len(data):
        size, btype = struct.unpack(">I4s", data[i : i + 8])
        header = 8
        if size == 1:  # 64-bit size follows
            (size,) = struct.unpack(">Q", data[i + 8 : i + 16])
            header = 16
        elif size == 0:  # box runs to the end
            size = len(data) - i
        yield btype, data[i + header : i + size]
        i += size


def _jumd_label(payload: bytes) -> str:
    # 16-byte type UUID, 1 toggle byte, then a NUL-terminated label if bit 0x02 is set.
    toggles = payload[16]
    if not toggles & 0x02:
        return "(no label)"
    end = payload.index(b"\x00", 17)
    return payload[17:end].decode("utf-8", "replace")


def _walk(data: bytes, path: tuple[str, ...]):
    """Yield (path, content_type, content) for every non-jumb content box."""
    for btype, payload in _boxes(data):
        if btype != b"jumb":
            continue
        inner = list(_boxes(payload))
        label = _jumd_label(inner[0][1]) if inner and inner[0][0] == b"jumd" else "?"
        here = path + (label,)
        yield here, "jumb", b""
        for ctype, content in inner[1:]:
            if ctype == b"jumb":
                yield from _walk(_chunk_box(ctype, content), here)
            else:
                yield here, ctype.decode("latin-1"), content


def _chunk_box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload) + 8) + btype + payload


def jumbf_labels(store: bytes) -> list[str]:
    """The box tree as indented labels, one line per superbox."""
    return ["  " * (len(p) - 1) + p[-1] for p, kind, _ in _walk(store, ()) if kind == "jumb"]


def content_box(store: bytes, label: str, kind: str = "cbor") -> bytes | None:
    """The first content box of type `kind` under the superbox called `label`."""
    for p, k, content in _walk(store, ()):
        if p[-1] == label and k == kind:
            return content
    return None


# ---------------------------------------------------------------------------
# CBOR (RFC 8949), just enough to read C2PA assertions.
# The first byte's top 3 bits are the major type, the low 5 bits the length.
# ---------------------------------------------------------------------------
def cbor_decode(data: bytes):
    value, _ = _cbor(data, 0)
    return value


def _cbor(d: bytes, i: int):
    major, info = d[i] >> 5, d[i] & 0x1F
    i += 1
    if info < 24:
        arg = info
    elif info in (24, 25, 26, 27):
        n = 1 << (info - 24)
        if major == 7 and info >= 25:  # floats
            fmt = {2: ">e", 4: ">f", 8: ">d"}[n]
            return struct.unpack(fmt, d[i : i + n])[0], i + n
        arg = int.from_bytes(d[i : i + n], "big")
        i += n
    else:
        raise ValueError("Indefinite-length CBOR is not needed here and not supported.")
    if major == 0:
        return arg, i
    if major == 1:
        return -1 - arg, i
    if major == 2:
        return d[i : i + arg], i + arg
    if major == 3:
        return d[i : i + arg].decode("utf-8", "replace"), i + arg
    if major == 4:
        out = []
        for _ in range(arg):
            v, i = _cbor(d, i)
            out.append(v)
        return out, i
    if major == 5:
        out = {}
        for _ in range(arg):
            k, i = _cbor(d, i)
            v, i = _cbor(d, i)
            out[k] = v
        return out, i
    if major == 6:  # a tag wraps one value; keep the value
        return _cbor(d, i)
    return {20: False, 21: True, 22: None}.get(arg, arg), i


# ---------------------------------------------------------------------------
# The human-readable summary
# ---------------------------------------------------------------------------
def summarize(store: bytes) -> dict:
    """Pull out who signed the claim, which tool made the file, and the actions."""
    summary = {"claim_generator": None, "actions": []}
    claim = content_box(store, "c2pa.claim.v2") or content_box(store, "c2pa.claim")
    if claim:
        info = cbor_decode(claim).get("claim_generator_info")
        if isinstance(info, list) and info:
            info = info[0]
        if isinstance(info, dict):
            summary["claim_generator"] = info.get("name")
    actions = content_box(store, "c2pa.actions.v2") or content_box(store, "c2pa.actions")
    if actions:
        for a in cbor_decode(actions).get("actions", []):
            agent = a.get("softwareAgent")
            if isinstance(agent, dict):
                agent = ", ".join(f"{k}={v}" for k, v in agent.items())
            summary["actions"].append(
                {
                    "action": a.get("action"),
                    "when": a.get("when"),
                    "software_agent": agent,
                    "digital_source_type": a.get("digitalSourceType"),
                }
            )
    return summary
