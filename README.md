# Multimodal: A Guided Deep Dive

A hands-on playground for learning how multimodal LLMs actually work, by feeding them more
than text. You'll send images and audio to a model from scratch and understand every moving
part. The content-block shape for images, structured extraction from a screenshot, comparing
multiple images, speech-to-text and text-to-speech, image generation, multimodal RAG, and
the surprisingly large token cost of an image. No framework magic, just enough code to see
how each modality rides into the model's context.

This repo is standalone and teaches everything it needs on its own. It builds naturally on
ideas from the sibling repos, the API calls
([OpenAI](https://github.com/alexvervloet/openai-api-deep-dive),
[Claude](https://github.com/alexvervloet/claude-api-deep-dive)) and especially
[RAG](https://github.com/alexvervloet/rag-deep-dive), where Section 9 here is RAG over
images. Its code depends on none of them.

Like its siblings, walk through it. Each section ends with something to run, and the first
two run offline and free, as does Section 12. [EXERCISES.md](EXERCISES.md) has a
predict-then-run prompt for each section.

---

## 0. The one big idea

> **A multimodal model takes images and audio in its context as well as text. The skill is
> putting the right modality in the right slot, and paying attention to what each one
> costs.**

That's the whole repo. A text request sends a string. A multimodal request sends a list of
typed content blocks: a text block and an image block, side by side in one user turn. Audio
gets its own slot, a transcription endpoint. Everything below, from extraction and
multi-image comparison to audio, generation, and multimodal RAG, is a variation on which
modality goes in which slot. And because an image isn't free, since it gets tokenized by its
pixels, the second half of the skill is knowing what each slot costs. Hold onto that and
none of this feels complicated.

---

## 1. Setup (5 minutes)

```bash
# 1. Create an isolated Python environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Choose your provider (set PROVIDER in .env); your key loads separately
cp .env.example .env
#    Your API key does NOT go in .env. Store it in your OS keychain and run
#    lessons with `secrun`: 2-minute setup in ../docs/SECRETS.md.

# 4. Confirm everything is wired up (makes no API call, costs nothing)
secrun python check_setup.py       # secrun injects your key so the check can see it
```

Unlike the other repos in this series, the providers here genuinely differ in capability
rather than only in request shape, so the `PROVIDER` choice matters.

| `PROVIDER` | Vision (image in) | Audio (STT / TTS) | Image generation | Key needed |
|------------|:-----------------:|:-----------------:|:----------------:|------------|
| `openai` (default) | yes, `gpt-6-luna` | yes, transcription and TTS | yes, `gpt-image-2.5-flare` | `OPENAI_API_KEY` |
| `claude` | yes, `claude-haiku-4-5` | no native audio API | no, vision in only | `ANTHROPIC_API_KEY` |

Vision works on both. Audio and image generation are OpenAI-only, because Claude has no
native audio API and doesn't generate images. The single file that knows all of this is
[multimodal/providers.py](multimodal/providers.py). Where a feature is single-provider, the
example says so and skips the call with a clear message instead of crashing. The default is
`openai`, because it exercises every section.

> **Start before spending anything.** Example 01, an offline vision mock, example 09,
> the image token math, and example 11, the AI-content record, run with no key and no cost. The rest make small, cheap calls.

---

## 2. Image input, and the content-block shape

A multimodal message isn't a string. It's a list of typed content blocks. The foundational
move is building that list: a text block holding your question and an image block holding
your picture, in one user turn.

```bash
python examples/01_vision_offline.py        # offline, no key, no cost
```

This one is fully offline. It builds the real content-block list for your provider and
hands it to a tiny in-process mock vision model that reads the image's bytes, parsing the
PNG header, to prove the picture actually rode along. You see the exact request shape, and
that the image is base64 bytes in a block, before spending anything. The only thing that
differs across providers is the envelope around those bytes, which
[providers.image_block](multimodal/providers.py) builds. The rest of your code never
cares.

---

## 3. Vision: describe an image

Swap the mock for a real model and the same content-block list now gets a real
description back. Vision works on **both** providers, so this runs either way.

```bash
secrun python examples/02_vision_describe.py
secrun python examples/02_vision_describe.py assets/chart.png "How many bars are there?"
```

This is the hello world of multimodality. Hand the model a picture and a question in one
turn, get prose back. The image rode in the same message as the question, and that's the
slot. See [examples/02_vision_describe.py](examples/02_vision_describe.py). It's a dozen
lines around `providers.chat()`.

---

## 4. Document understanding, from screenshot to structured JSON

Describing an image is nice. Extracting it is useful. The real workhorse of business
multimodality is turning a picture of a document, a receipt, invoice, form, or screenshot,
into clean JSON your code can use.

```bash
secrun python examples/03_structured_extraction.py
```

The technique is pure prompting. Send the image, and in the system prompt demand a specific
JSON shape and "return ONLY JSON." The example then `json.loads` the reply to prove it's
real machine-usable data, and strips the ` ```json ` fences a model sometimes adds anyway.
The bundled `receipt.png` becomes `{merchant, date, items, subtotal, tax, total}`. That's a
screenshot-to-database pipeline in about 30 lines, and the capstone wraps exactly this into
a CLI.

---

## 5. Multiple images and comparison

Nothing says a user turn has only one image. Put several image blocks in one message and ask
the model to relate them. What changed? Do these match? The content-block list gets
longer.

```bash
secrun python examples/04_multiple_images.py
```

The example sends the receipt and the bar chart in one turn and asks the model to compare
them. A small prompt trick helps: label each image with a text block before it, "Image A:",
"Image B:", so the model keeps them straight. The slot holds more than one image, and the
model attends to all of them together. More images means more image tokens, and Section 10
does that math.

---

## 6. Audio in, or speech-to-text

A new modality, a new slot. Audio doesn't go in a chat content block. It goes to a
dedicated transcription endpoint. You hand it audio bytes and get back text, which can then
flow into any text or vision prompt.

The model is `gpt-transcribe`, at $0.0045 per minute. It replaced `whisper-1`, which is
deprecated and shuts down on 2027-02-26. The swap isn't a pure upgrade, which is the part
worth knowing: `gpt-transcribe` is more accurate and cheaper, but it drops word-level
timestamps, SRT and VTT subtitle export, and the translate-to-English endpoint. If you
need any of those, you need them from somewhere other than OpenAI before that date.

```bash
secrun python examples/05_transcribe_audio.py
secrun python examples/05_transcribe_audio.py path/to/your/voice.mp3
```

> **OpenAI-only.** Claude has no native audio API. With `PROVIDER=claude` this
> example explains that and exits cleanly. It doesn't crash.

The bundled `note.wav` is a self-made 440 Hz tone rather than real speech, because we don't
ship a recording of a person, so a perfect transcript is empty. The point is the request
shape and the round-trip. Point it at a real voice file to see real text.

---

## 7. Audio out, or text-to-speech

The mirror image of Section 6. Text in, audio out. Hand the TTS endpoint a string and a
voice, and get back audio bytes you save and play.

```bash
secrun python examples/06_text_to_speech.py
secrun python examples/06_text_to_speech.py "Hello from the multimodal deep dive."
```

> **OpenAI-only**, like transcription. Claude has no TTS API; the example skips
> cleanly on `claude`.

> **This model has a shutdown date.** `gpt-4o-mini-tts` was deprecated on 2026-10-01
> and stops working on 2027-01-06, along with `tts-1` and `tts-1-hd`. The replacement
> OpenAI names, `gpt-realtime-2.1-mini`, only works over the Realtime API, a streaming
> WebSocket session rather than this one request-and-response call. As of 2026-10-06
> there's no successor on the simple speech endpoint, so this example stays as it is
> until there is one or the date gets close.

The result gets written to `out/spoken.mp3`, which is git-ignored. Open it in any audio
player. Combine Sections 6 and 7 and you have a full voice loop: speak a question,
transcribe it, answer it, speak the answer back.

---

## 8. Image generation and editing

So far every example put an image into the model. This one gets an image out. A text prompt
becomes a brand-new picture, via `gpt-image-2.5-flare`. The code asks for `quality="low"`
on purpose: the API's default lets the model choose, the levels run up to `"max"`, and a
1024x1024 image cost about $0.006 at low and $0.013 at medium when measured.

```bash
secrun python examples/07_image_generation.py
secrun python examples/07_image_generation.py "a watercolor fox reading a book"
```

> **OpenAI-only, and this is the biggest capability gap in the repo. Claude
> does NOT generate images.** Claude is vision-**in** only: it can describe,
> compare, and extract from images you give it, but it can't create one. There's
> no Anthropic image-generation endpoint. With `PROVIDER=claude` the example says
> so and exits cleanly.

The generated PNG gets saved to `out/generated.png`. Remember the asymmetry. Every provider
here can read images. Only OpenAI can write one. Pick your provider around what your app
actually needs.

---

## 9. Multimodal RAG, retrieving over images and text

RAG, from the [RAG deep dive](https://github.com/alexvervloet/rag-deep-dive), puts the right
text in the model's context. But what if your knowledge base is images: screenshots, scanned
pages, photos? You can't embed a picture with a text embedder. The most practical pattern
is caption-then-embed.

```bash
secrun python examples/08_multimodal_rag.py
secrun python examples/08_multimodal_rag.py "which image has prices on it?"
```

1. **Caption** each image with a vision model (image → a sentence).  *[vision]*
2. **Index** those captions like any text and retrieve the closest.  *[retrieval]*
3. **Answer from the original image**: feed the actual picture back to the model.  *[vision]*

So vision bookends a text-retrieval core, and it runs on either provider. To stay
from-scratch and dependency-free, the example uses a tiny bag-of-words cosine in place of a
real embedding model. Not production-grade, and enough to show the architecture. Swap in
real embeddings, or true image embeddings, from the RAG dive and the shape is identical.

Word overlap also shows you its weakness. The captions are written for search (what kind
of image, what information it holds), and a stopword list keeps "the" and "of" from
deciding the match, which they did before it existed: the default question retrieved the
chart every time. The example prints each image's score. On the claude stack, Haiku
captions the receipt as "itemized purchases", which shares no word with "prices of
items", so both images score 0 and the example tells you the pick was arbitrary. Real
embeddings know those words are related.

---

## 10. The token math of images

Here's the most surprising fact in multimodality. An image isn't free, and it isn't one
token. A model tokenizes it into many tokens based on its pixel dimensions, and a big
screenshot can cost more than a page of text.

```bash
python examples/09_image_token_math.py        # offline, no key, no cost
```

This computes that cost with pure arithmetic and no API call, using the real PNG dimensions
of the repo's assets. OpenAI bills about 1.2 tokens per 32×32 patch (measured against real
bills, pinned by `tests/test_tokens.py`), Claude uses roughly area divided by 750. The two
numbers differ, and the stable lesson is the shape. Tokens scale with pixels, so downscaling
before you send is your cheapest optimization. The example proves it by pricing a phone
screenshot at full size and at half size, where halving each side saves about 1,900 of
2,851 tokens. It also prices each image with `detail` left at its default. On `gpt-6-luna`
that default doesn't shrink anything, and a 4K screen grab costs 9,792 tokens instead of
2,930. Set `detail` yourself. For billing, trust the `usage` field in the real response.

---

## 11. Native PDF, handing the model the document instead of a screenshot

Section 4 extracted a document by turning it into a picture and using vision. That's the
workaround everyone starts with. It throws away the real text and the page structure, and
it struggles past one page. What enterprise document pipelines actually reach for is native
PDF input. Pass the PDF bytes as their own content block and the model reads the document
itself.

```bash
secrun python examples/10_native_pdf.py
secrun python examples/10_native_pdf.py path/to/your.pdf
```

It's the same one big idea: the right modality in the right slot. A PDF is another slot.
`providers.pdf_block(bytes)` rides in the same user turn as your question, exactly like an
image block, and only the envelope differs per provider: OpenAI takes a `file` part, Claude
takes a `document` block. The example runs the same JSON-extraction discipline as §4 but
over the bundled `invoice.pdf`, a real document rather than a screenshot of one, and
`json.loads` the reply to prove it's machine-usable. Native PDF is the default for
document work. The §4 screenshot route is the fallback for a model that can't take a PDF,
not the other way around. Native PDF support is model-specific, and the example exits
cleanly if the active model refuses it.

---

## 12. Marking AI-generated content, and who owes what

Sections 7 and 8 make content. In the EU, content made by AI now has to be marked, and
the duty is split between two parties. The model provider marks the file. You, the app
builder, label what people see. This section shows the provider's mark inside a real
generated PNG, and how easily it falls off.

```bash
python examples/11_content_provenance.py     # offline, no key, no cost
```

> **Dated 2026-11-27. Not legal advice.** The dates and duties below come from the
> official sources linked at the end of this section, read on that date. Guidance and
> codes in this area change. Re-check them before you rely on this, and get a real
> opinion if you ship into the EU.

### Two duties, two parties

| | Who | What | From |
|---|---|---|---|
| **Article 50(2)** | The **provider** of the system that generates the content. For `gpt-image-2.5-flare` and the TTS model, that's OpenAI. | Mark the output in a machine-readable way, so it can be detected as AI-generated or manipulated. | 2 August 2026. Systems already on the market before then have until 2 December 2026. |
| **Article 50(4)** | The **deployer**: whoever uses the system under their own authority, other than for personal, non-professional use. If you put this repo's image or speech output in front of people, that's you. | Disclose that a deepfake image, audio, or video was AI-generated or manipulated. Also disclose AI-generated text published to inform the public on matters of public interest, unless a person reviewed it and someone holds editorial responsibility. | 2 August 2026 |

A deepfake, in the Act's definition (Article 3(60)), is AI-generated or manipulated
content that resembles real people, objects, places, or events and would falsely appear
authentic. Example 07's flat-design robot isn't one. A photo-real picture of a real
politician is. A TTS clip in a real person's voice is an audio deepfake. Article 50(5)
adds that the disclosure must be clear, given at the latest at first exposure, and
accessible.

The Commission's FAQ says it directly: deployers "cannot simply rely on the
machine-readable marking embedded in the content by the provider." The provider's mark
doesn't do your job. And if you run your own generator, such as an open-weight image
model inside your product, you may be the provider as well. That depends on how you
place it on the market, so check rather than assume.

### What OpenAI already puts in the file

OpenAI's help article on C2PA and SynthID (read 2026-11-27) says images from the API
carry two signals: **C2PA metadata** (Content Credentials, a signed record attached to
the file) and a **SynthID watermark** (invisible, in the pixels). Audio from the API,
which includes TTS, carries the SynthID watermark only, with no C2PA record. The article
excludes "models planned for imminent deprecation" and names `gpt-image-1`,
`gpt-image-1.5`, and `sora-2`. It doesn't say whether `gpt-4o-mini-tts`, which shuts
down on 2027-01-06, is covered. Treat that as unknown.

You can see the C2PA half for yourself. Example 11 reads it with the standard library
only, in three layers:

1. **PNG chunks.** The record is its own chunk, `caBX`, next to the pixels in `IDAT`.
2. **JUMBF boxes** inside that chunk, a labelled tree: `c2pa.actions.v2`,
   `c2pa.hash.data`, `c2pa.claim.v2`, `c2pa.signature`.
3. **CBOR** inside the boxes. A real `gpt-image-2.5-flare` output generated on 2026-11-27 says:
   claim generator `OpenAI Media Service API`, action `c2pa.created` by `gpt-image`
   with source type `trainedAlgorithmicMedia` (the IPTC term for content made by a
   trained model), and an action `c2pa.watermarked.unbound`, which records that an
   invisible watermark was added.

If you've run example 07, example 11 reads your real `out/generated.png`. If not, it
uses `assets/openai_sample.c2pa`, the real manifest cut out of that 2026-11-27 image,
attached to the repo's own `chart.png`. The record's hash was computed over the original
picture, so a real validator would report a mismatch on the demo file. That's correct.
The example only reads labels. It never checks the signature or the hash, which needs a
real validator such as the open-source `c2patool`. It can't see the SynthID watermark
either. There's no public offline detector; OpenAI's checker is at openai.com/verify.

### What strips the record

Example 11 re-saves the PNG with only the chunks a decoder needs. The pixel data comes
out byte-for-byte identical, and the record is gone. The picture looks the same. The
proof that AI made it doesn't survive.

Ordinary tools do the same. Measured on 2026-11-27 against a real API output:

| Operation | C2PA record after |
|---|---|
| Plain file copy | kept |
| Resize with macOS `sips -Z 512` | gone |
| Convert to JPEG with `sips` | gone |
| Pillow 12.3.0 `Image.open(...).save(...)` | gone |
| Screenshot | gone, since a screenshot is new pixels with no record (OpenAI's article says the same) |

Example 11 runs the Pillow row too if Pillow happens to be installed. It isn't a
dependency of this repo. This is why the Code of Practice (below) asks providers for a
second layer in the pixels. OpenAI's article says the watermark can still be defeated by
heavy cropping or compression, so neither layer is a guarantee.

### The Code of Practice, briefly

The Commission published a voluntary Code of Practice on Transparency of AI-generated
Content on 10 June 2026. The Commission and the AI Board have assessed it as adequate.
Signing it is one way to show compliance. Not signing isn't a breach; you then show
compliance some other way. The law is Article 50 itself. From the Code's text:

- **Providers (Section 1):** at least two layers of marking for audio, images, video,
  and containerised text. One is metadata recording that the content is AI-generated,
  digitally signed and time-stamped. The other is an imperceptible watermark, except for
  "very short text", which the Code currently defines as under 200 tokens.
  Fingerprinting or logging is optional. Signatories won't offer or promote tools whose
  purpose is to get around the marks. Signatories will make their detection tools
  interoperable, to a minimum level, by 2 February 2027.
- **Deployers (Section 2):** an optional EU icon built around the capitalised letters
  "AI" (Annex 1 of the Code), placed where nothing covers it, for example the top right
  corner of an image. For audio-only deepfakes, a short spoken disclaimer at the start.

### What you still have to do

1. **Keep the provider's record when you can.** Store the original bytes. If your
   pipeline resizes or converts, know that the record is gone afterwards. The Code
   encourages platforms that host content to preserve these records.
2. **Label deepfakes where people see them.** Put the label in your UI next to the image,
   or in the image's corner, from first exposure. For a voice clip of a real person, say
   it out loud at the start.
3. **Label public-interest text** you publish without human editorial review.
4. **Don't treat a missing record as proof.** As example 11 shows, a missing record
   means nothing on its own. A present record says what the file claims. Only a
   validator says whether that claim is intact.

Sources, read 2026-11-27:
[Article 50 FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)
(the Commission, last updated 24 July 2026),
[Code of Practice page](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
and [Code text (PDF)](https://ec.europa.eu/newsroom/dae/redirection/document/129555),
[signing FAQ](https://digital-strategy.ec.europa.eu/en/faqs/signing-code-practice-transparency-ai-generated-content),
[the AI Act, Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng),
[Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng)
(the Digital Omnibus on AI, whose new Article 111(4) sets the 2 December 2026 date), and
[OpenAI on C2PA and SynthID](https://help.openai.com/en/articles/8912793-c2pa-and-synthid-in-openai-generated-images).
The wider picture, including the deferred high-risk dates, is in the series'
[RESPONSIBILITY.md](../docs/RESPONSIBILITY.md#the-rules-stopped-being-hypothetical).

---

## The capstone: `extract.py`

Everything assembled into a CLI you can actually use. It takes an image of a document and
returns clean JSON, with the schema either a built-in default or something you describe in
plain English. It can print the image's token cost first, offline, and speak a summary of
the result aloud on OpenAI.

```bash
# Extract a receipt to JSON (default schema):
secrun python hands_on/extract.py assets/receipt.png

# See the token cost before sending, and pretty-print:
secrun python hands_on/extract.py assets/receipt.png --token-cost

# Describe your own schema in plain English:
secrun python hands_on/extract.py assets/chart.png --schema "a list of bars, each with a height number"

# Speak a summary aloud (OpenAI only; skips gracefully on claude):
secrun python hands_on/extract.py assets/receipt.png --voice

# Save the JSON to a file:
secrun python hands_on/extract.py assets/receipt.png -o out/receipt.json
```

Read [hands_on/extract.py](hands_on/extract.py). It's the library wired to a CLI:
`image_block` and `chat` for extraction, `tokens.estimate` for the cost, `speak` for the
voice. **Suggested exercise:** point it at your own screenshot with a `--schema` you
invent, whether an invoice, a form, or a nutrition label. When it returns JSON you can
`json.loads`, the screenshot-to-database idea has clicked.

---

## Which provider should I use?

Because capability differs here and not just request shape, provider choice is a real
decision. It comes straight from the one big idea. Every provider can put an image in a
slot. Not all of them fill every slot.

| What you need | Reach for | Why |
|---------------|-----------|-----|
| Read / describe / compare images | **Either** | Vision (image input) works on both providers |
| Extract structured data from screenshots | **Either** | It's a vision call + a JSON-shaped prompt, so provider-agnostic |
| Transcribe audio (speech-to-text) | **OpenAI** | Claude has no native audio API |
| Synthesize speech (text-to-speech) | **OpenAI** | Same: audio out is OpenAI-only |
| Generate or edit an image | **OpenAI** | Claude is vision-in only; it can't create images |
| One key, the whole repo | **OpenAI** | It exercises every section; `claude` covers the vision half |

Rule of thumb. If your app is vision-only, doing analysis, extraction, and comparison,
either provider works and you can stay provider-agnostic. If it touches audio or image
generation, you need OpenAI, or a specialist audio or image vendor, for that piece, and you
can still use Claude for the vision parts. Don't pick a provider on vibes. Pick it on which
slots your app fills.

---

## Where to go next

You've fed a model every modality it accepts. What comes next is more of the same idea,
with more fidelity and more modalities.

- **Real-time and streaming audio.** Low-latency voice agents: turn detection, interruption
  (barge-in), and speech-to-speech against the transcribe, LLM, synthesize pipeline. The
  [Realtime Voice dive](https://github.com/alexvervloet/realtime-voice-deep-dive) builds a
  from-scratch simulator of exactly this.
- **Video.** Sampling frames as images, which is multi-image RAG over time, or true native
  video inputs as they roll out.
- **True image embeddings.** Embedding pictures directly, CLIP-style, instead of
  caption-then-embed, for retrieval that doesn't lose detail to a caption.
- **Structured outputs and JSON mode.** Provider features that guarantee valid JSON from a
  vision call, replacing the fence-stripping in Section 4.
- **Image editing and inpainting.** Masks and reference images rather than text-to-image
  alone.
- **Multi-page and scanned PDFs.** §11 does native PDF input on a one-page invoice. Real
  pipelines handle long, multi-page, and scanned documents, where you may still fall back
  to page-image vision, plus citations back to the source page.
- **Higher-resolution vision.** Newer models accept larger images at pixel-accurate
  coordinates, which is good for computer-use and dense screenshots, at higher token cost.

Every one of these sits on top of the idea you started with. The right modality in the
right slot, mindful of the cost.

---

## From teaching code to production

The "Where to go next" section is about adding modalities. This one is about the
operational layer any multimodal app needs once people rely on it. It's independent of
which modality you send, and the same for any LLM app.

| This repo's teaching shortcut | In production |
|-------------------------------|---------------|
| Send images at their original size | **Downscale to a budget**: Section 10's tokens scale with pixels, so resize before sending and cap dimensions |
| Token cost is estimated offline (Section 10) | A **cost budget** enforced per request from the *actual* `usage`, since one big image can dwarf the text |
| `chat()` / `transcribe()` / `speak()` called bare | The calls wrapped in **retries + backoff** so a flaky provider doesn't fail the request |
| Extraction trusts the model's JSON (fence-stripping) | **Schema validation**, through structured outputs or a validator, so a malformed extraction gets caught instead of used |
| Uploaded images and audio are trusted input | **Guardrails**: user-supplied media is untrusted; images can carry injected text, audio can carry injected speech |
| One provider hard-wired per modality | A **capability router** that sends each modality to a provider that supports it, with fallbacks |
| Output (generated images, TTS) written to a local file | A **storage + CDN** path, with retention and access control on user media |

The general ops machinery (observability, cost, reliability, caching, guardrails, prompt
versioning, eval gates) gets built from scratch and wired into one running app in
[Production](https://github.com/alexvervloet/ai-in-production-deep-dive), which is #8 in
the series. It runs offline on a mock provider, so you can see the whole thing with no
key and no cost.

---

## File map

```
check_setup.py              ← run first: Python, packages, provider, key, assets, capabilities
README.md                   ← this guide
EXERCISES.md                ← predict-then-run prompts, one per section
multimodal/                 ← the from-scratch library (read it!)
  providers.py              ← the ONLY provider-specific file: vision chat + audio/image-gen
  media.py                  ← dependency-free load/save + PNG-size helpers
  tokens.py                 ← estimate an image's token cost offline (Section 10)
  provenance.py             ← read a C2PA record from a PNG by hand (Section 12)
assets/                     ← tiny, self-made sample media (no downloads)
  make_assets.py            ← regenerates the assets with the standard library only
  receipt.png               ← a "receipt" for the extraction demo
  chart.png                 ← a bar chart for the multi-image demo
  note.wav                  ← a 1-second tone, a stand-in audio clip
  invoice.pdf               ← a one-page invoice PDF for the native-PDF demo
  openai_sample.c2pa        ← a real C2PA record cut from a gpt-image output (recorded, not generated)
hands_on/
  extract.py                ← capstone: screenshot -> JSON CLI (+ token cost, + voice)
examples/
  01_vision_offline.py      ← the content-block shape, via an offline mock (no key)
  02_vision_describe.py     ← describe an image (real vision call; both providers)
  03_structured_extraction.py ← receipt image -> structured JSON
  04_multiple_images.py     ← two images in one turn; compare them
  05_transcribe_audio.py    ← speech-to-text (OpenAI; skips on claude)
  06_text_to_speech.py      ← text-to-speech (OpenAI; skips on claude)
  07_image_generation.py    ← text -> image (OpenAI; claude can't generate images)
  08_multimodal_rag.py      ← caption-then-embed RAG over images (both providers)
  09_image_token_math.py    ← how images become tokens (offline, no key)
  10_native_pdf.py          ← native PDF input: extract an invoice PDF to JSON (both providers)
  11_content_provenance.py  ← the "made by AI" record in a generated PNG, and what strips it (offline)
```

(`out/` is created by the image-generation and text-to-speech examples and is
git-ignored.)

---

## Troubleshooting

Run `secrun python check_setup.py` first; it catches most problems. Then, by symptom:

| What you see | What it means / the fix |
|--------------|-------------------------|
| `PROVIDER=... needs ... in the environment` | Set `PROVIDER` in `.env`, then load the key from your keychain by running under `secrun`. See [SECRETS.md](../docs/SECRETS.md). |
| `PROVIDER=claude has no speech-to-text / text-to-speech API` | Working as intended; Claude has no native audio. Use `PROVIDER=openai` for audio, or run the vision examples on `claude`. |
| `PROVIDER=claude cannot generate images` | Working as intended; Claude is vision-in only. Use `PROVIDER=openai` for image generation. |
| `ModuleNotFoundError` (openai / anthropic / rich) | Dependencies aren't installed or the venv isn't active. `source .venv/bin/activate` then `pip install -r requirements.txt`. |
| Sample assets MISSING | Regenerate them offline: `python assets/make_assets.py`. |
| Extraction returns prose, not JSON / a parse error | The model didn't follow the JSON instruction. Tighten the schema in the prompt, or try a stronger model. The examples strip ` ```json ` fences for you. |
| The transcript is empty | The bundled `note.wav` is a tone, not speech, so there's nothing to transcribe. Point it at a real voice recording. |
| An image "costs" thousands of tokens | That's real: images are tokenized by pixels (Section 10). Downscale before sending. |
| `SyntaxError` / odd type errors on startup | You're likely on Python 3.10 or older; this repo needs 3.11+. `check_setup.py` confirms your version. |

Still stuck? Every file is small and self-contained. Open it, read the docstring
at the top, and run it directly. [multimodal/providers.py](multimodal/providers.py)
is the whole story.

---

## The series

This is one of the standalone, hands-on deep dives into building with LLM APIs. Eight
core dives, plus the bonus ones listed below. Each one stands on its own, with its own
setup, examples, and capstone, and they all share one house style. Provider-agnostic
where it makes sense, built from scratch with no frameworks, offline-first examples, and
a real capstone at the end. Do them in any order. This sequence builds naturally.

1. [OpenAI API](https://github.com/alexvervloet/openai-api-deep-dive): the API from zero
2. [Claude API](https://github.com/alexvervloet/claude-api-deep-dive): the same ideas, the Anthropic way
3. [Prompt Engineering](https://github.com/alexvervloet/prompt-engineering-deep-dive): shape model behavior with better prompts, using zero-shot and few-shot, chain-of-thought, and roles
4. [RAG](https://github.com/alexvervloet/rag-deep-dive): answer questions over your own documents
5. [Evals](https://github.com/alexvervloet/evals-deep-dive): measure whether a change actually helps
6. [Agents](https://github.com/alexvervloet/agents-deep-dive): give a model tools and a loop so it can act
7. [Prompt Injection & Guardrails](https://github.com/alexvervloet/prompt-injection-deep-dive): attack and defend all of the above
8. [Production](https://github.com/alexvervloet/ai-in-production-deep-dive): operate one app end to end, across observability, cost, reliability, caching, guardrails, prompt versioning, and eval gates

**Bonus dives**, standalone and slotting in where they're most useful:

- [Context Engineering](https://github.com/alexvervloet/context-engineering-deep-dive): manage what's in the window, with memory, compaction, and assembly
- [AI Data Engineering](https://github.com/alexvervloet/ai-data-engineering-deep-dive): the corpus behind the index, with versions, lineage, ACLs, and deletes
- [Multimodal](https://github.com/alexvervloet/multimodal-deep-dive): images and audio as well as text
- [Fine-tuning](https://github.com/alexvervloet/fine-tuning-deep-dive): teach a model new behavior by example
- [MCP](https://github.com/alexvervloet/mcp-deep-dive): serve tools, data, and prompts to any LLM over a standard protocol
- [Local Models](https://github.com/alexvervloet/local-models-deep-dive): run open-weight models on your own machine
- [Agent Harnesses](https://github.com/alexvervloet/agent-harness-deep-dive): build on the loop, adding hooks, permissions, sandboxing, and subagents
- [Realtime Voice](https://github.com/alexvervloet/realtime-voice-deep-dive): low-latency speech-to-speech agents
- [Observability](https://github.com/alexvervloet/observability-deep-dive): watch a running app over time, covering drift, quality, alerting, and the feedback loop
- [Architecture](https://github.com/alexvervloet/architecture-deep-dive): the seams between the components, each decision measured rather than asserted
- [GenAI Security](https://github.com/alexvervloet/genai-security-deep-dive): treat the model as an untrusted principal, and put identity, supply chain, isolation, budgets, and release gates around it
- [Inference Platform Engineering](https://github.com/alexvervloet/inference-platform-deep-dive): turn finite GPU memory and a request queue into latency, throughput, and a fleet size you can defend
- [Testing & Delivery](https://github.com/alexvervloet/testing-and-delivery-deep-dive): decide whether a build is fit to promote, using evidence, gates, staged rollout, and rollback
- [Professional Tools](https://github.com/alexvervloet/professional-tools-deep-dive): rebuild each hand-written piece with the tool professionals reach for, and measure both

And the whole series lands in one codebase in the
[capstone](https://github.com/alexvervloet/deep-dive-capstone): a codebase Q&A tool
built step by step, one tag per dive.

**Multimodal is a bonus dive in the series**; it slots most naturally after the two
API dives (#1–2) and pairs with RAG (#4), whose retrieval ideas Section 9 extends to
images.
