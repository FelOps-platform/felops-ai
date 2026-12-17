"""Unit and security tests for the trafilatura-backed web URL parser."""

from __future__ import annotations

import asyncio
import gzip
import logging
import zlib
from pathlib import Path

import pytest

from felops.adapters.ingestion import TrafilaturaUrlParser, UrlParserConfig
from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    SourceType,
)
from felops.ports.ingestion import DocumentParser
from felops.services.ingestion.text import compute_content_hash


def _source(
    *,
    workspace_id: str = "ws-1",
    source_id: str = "src-url-1",
    ref: str = "https://docs.example.com/policy",
) -> IngestionSource:
    return IngestionSource(
        workspace_id=workspace_id,
        agent_id="agent-1",
        source_id=source_id,
        type=SourceType.URL,
        name="policy-page",
        ref=ref,
    )


_EN_HTML = b"""<!doctype html>
<html lang="en">
<head>
  <title>Returns &amp; Refunds Policy - Dar Nour</title>
  <style>.banner { display: none; }</style>
</head>
<body>
  <nav><a href="/">Home</a><a href="/catalog">Catalog</a></nav>
  <main>
    <article>
      <h1>Returns &amp; Refunds Policy</h1>
      <p>Unused items may be returned within 14 days of delivery for a full refund.</p>
      <h2>Eligibility Rules</h2>
      <ul>
        <li>Items must remain unopened in original packaging.</li>
        <li>Original order receipt is required.</li>
      </ul>
      <h2>Processing Windows</h2>
      <table>
        <thead><tr><th>Region</th><th>Window</th><th>Fee</th></tr></thead>
        <tbody>
          <tr><td>Cairo</td><td>3 business days</td><td>Free</td></tr>
          <tr><td>Alexandria</td><td>5 business days</td><td>50 EGP</td></tr>
        </tbody>
      </table>
      <p>Read <a href="/faq">the FAQ</a> for details.</p>
      <img src="https://cdn.example.com/diagram.png" alt="Refund Diagram" />
    </article>
  </main>
  <footer>Copyright 2026 Dar Nour. All rights reserved.</footer>
  <script>window.analytics = true;</script>
</body>
</html>"""

_AR_HTML = """<!doctype html>
<html lang="ar" dir="rtl">
<head><meta charset="utf-8"><title>سياسة الشحن والتوصيل</title></head>
<body>
  <header><nav><a href="/">الرئيسية</a></nav></header>
  <main>
    <article>
      <h1>سياسة الشحن والتوصيل</h1>
      <p>نوفر خدمة الشحن السريع إلى جميع المحافظات خلال يومين إلى خمسة أيام عمل.</p>
      <h2>مناطق التغطية</h2>
      <table>
        <thead><tr><th>المنطقة</th><th>مدة التوصيل</th></tr></thead>
        <tbody>
          <tr><td>القاهرة والجيزة</td><td>يومان عمل</td></tr>
          <tr><td>الإسكندرية</td><td>٣ أيام عمل</td></tr>
        </tbody>
      </table>
    </article>
  </main>
  <footer>جميع الحقوق محفوظة لمتجر دار نور</footer>
</body>
</html>""".encode("utf-8")


@pytest.mark.asyncio
async def test_url_parser_implements_protocol_and_extracts_en_markdown_without_boilerplate():
    parser = TrafilaturaUrlParser()
    assert isinstance(parser, DocumentParser)

    parsed = await parser.parse(_EN_HTML, source=_source())
    assert parsed.page_count is None
    assert parsed.page_routes == ()
    assert parsed.images == ()
    assert "# Returns & Refunds Policy" in parsed.text
    assert "## Eligibility Rules" in parsed.text
    assert "- Items must remain unopened in original packaging." in parsed.text
    assert "| Region | Window | Fee |" in parsed.text
    assert "| Cairo | 3 business days | Free |" in parsed.text
    # Boilerplate, scripts, images, and raw links are stripped by default.
    assert "Copyright 2026 Dar Nour" not in parsed.text
    assert "window.analytics" not in parsed.text
    assert "diagram.png" not in parsed.text
    assert "](/faq)" not in parsed.text
    assert "Read the FAQ for details." in parsed.text
    # No daily-changing YAML metadata frontmatter.
    assert not parsed.text.startswith("---")


@pytest.mark.asyncio
async def test_url_parser_extracts_arabic_utf8_and_windows_1256_html():
    parser = TrafilaturaUrlParser()

    ar_utf8 = await parser.parse(
        _AR_HTML, source=_source(ref="https://docs.example.com/ar/shipping")
    )
    assert "# سياسة الشحن والتوصيل" in ar_utf8.text
    assert "## مناطق التغطية" in ar_utf8.text
    assert "| المنطقة | مدة التوصيل |" in ar_utf8.text
    assert "جميع الحقوق محفوظة" not in ar_utf8.text

    ar_cp1256 = """<!doctype html>
    <html lang="ar">
    <head><meta charset="windows-1256"><title>سياسة الاستبدال</title></head>
    <body><main><h1>سياسة الاستبدال</h1>
    <p>يمكن استبدال المنتجات غير المستخدمة خلال 14 يوما من تاريخ الاستلام بسهولة.</p>
    </main></body></html>""".encode("windows-1256")
    ar_legacy = await parser.parse(ar_cp1256, source=_source())
    assert "# سياسة الاستبدال" in ar_legacy.text
    assert "يمكن استبدال المنتجات" in ar_legacy.text


@pytest.mark.asyncio
async def test_url_parser_title_prepend_and_toggle_options():
    no_h1_html = b"""<!doctype html>
    <html>
      <head><title>  Pricing\n  Guide  </title></head>
      <body>
        <main>
          <p>Starter plans cost $29 per month and include unlimited knowledge sources.</p>
          <p>Enterprise plans include dedicated support and custom limits.</p>
        </main>
      </body>
    </html>"""

    with_title = await TrafilaturaUrlParser(UrlParserConfig(prepend_title=True)).parse(
        no_h1_html, source=_source()
    )
    assert with_title.text.startswith("# Pricing Guide\n\n")

    without_title = await TrafilaturaUrlParser(UrlParserConfig(prepend_title=False)).parse(
        no_h1_html, source=_source()
    )
    assert not without_title.text.startswith("# Pricing Guide")

    # Does not duplicate when H1 already exists or title matches the first line.
    parsed_with_h1 = await TrafilaturaUrlParser().parse(_EN_HTML, source=_source())
    assert parsed_with_h1.text.count("# Returns & Refunds Policy") == 1

    short_matching_title = (
        b"<html><head><title>FAQ</title></head>"
        b"<body><h1>FAQ</h1><p>Open 9-5 daily.</p></body></html>"
    )
    short_parsed = await TrafilaturaUrlParser().parse(short_matching_title, source=_source())
    assert "# FAQ" in short_parsed.text
    short_lines = short_parsed.text.splitlines()
    assert short_lines.count("# FAQ") == 1

    # include_links and include_images toggles are respected.
    with_links_images = await TrafilaturaUrlParser(
        UrlParserConfig(include_links=True, include_images=True)
    ).parse(_EN_HTML, source=_source())
    assert "[the FAQ](https://docs.example.com/faq)" in with_links_images.text
    assert "diagram.png" in with_links_images.text


@pytest.mark.asyncio
async def test_url_parser_rejects_xxe_dtd_expansion_and_sanitizes_control_chars(tmp_path: Path):
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    xxe_html = (
        f'<?xml version="1.0"?>'
        f'<!DOCTYPE html [ <!ENTITY ext SYSTEM "file://{secret_file}"> ]>'
        f"<html><body><main><h1>Security</h1>"
        f"<p>Before &ext; after. This paragraph validates entity safety.</p>"
        f"</main></body></html>"
    ).encode("utf-8")
    parsed_xxe = await TrafilaturaUrlParser().parse(xxe_html, source=_source())
    assert "TOP_SECRET_VALUE" not in parsed_xxe.text

    laughs_html = (
        b'<!DOCTYPE html [ <!ENTITY a "aaaaaaaaaa">'
        b'<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"> ]>'
        b"<html><body><main><h1>Entities</h1><p>Safe body &b; end.</p></main></body></html>"
    )
    parsed_laughs = await TrafilaturaUrlParser().parse(laughs_html, source=_source())
    assert "aaaaaaaaaa" not in parsed_laughs.text

    ctrl_html = (
        b"<html><body><main><h1>Control Test</h1>"
        b"<p>Clean\x00Text\x07Here\x0cNext\x7fLine.</p>"
        b"</main></body></html>"
    )
    parsed_ctrl = await TrafilaturaUrlParser().parse(ctrl_html, source=_source())
    assert "\x00" not in parsed_ctrl.text
    assert "\x07" not in parsed_ctrl.text
    assert "\x0c" not in parsed_ctrl.text
    assert "\x7f" not in parsed_ctrl.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00",
        bytes(range(256)),
    ],
)
async def test_url_parser_rejects_non_html_binary_with_parse_failed(payload: bytes):
    secret_url = "https://docs.example.com/private?token=SECRET_REF_VALUE"
    with pytest.raises(IngestionError) as err:
        await TrafilaturaUrlParser().parse(payload, source=_source(ref=secret_url))
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is False
    assert "SECRET_REF_VALUE" not in str(err.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"   \n\t  ",
        b"<!doctype html><html><head><title>App</title></head>"
        b'<body><div id="root"></div><script src="/app.js"></script></body></html>',
    ],
)
async def test_url_parser_rejects_empty_and_spa_shell_with_empty_content(payload: bytes):
    with pytest.raises(IngestionError) as err:
        await TrafilaturaUrlParser().parse(payload, source=_source())
    assert err.value.code is IngestionErrorCode.EMPTY_CONTENT
    assert err.value.retryable is False


@pytest.mark.asyncio
async def test_url_parser_enforces_dom_and_extracted_char_caps():
    many_nodes = (
        b"<html><body><main><h1>Big</h1>"
        + (b"<p>item</p>" * 40)
        + b"</main></body></html>"
    )
    dom_capped = TrafilaturaUrlParser(UrlParserConfig(max_html_elements=25))
    with pytest.raises(IngestionError) as dom_err:
        await dom_capped.parse(many_nodes, source=_source())
    assert dom_err.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert dom_err.value.retryable is False

    char_capped = TrafilaturaUrlParser(UrlParserConfig(max_extracted_chars=50))
    with pytest.raises(IngestionError) as char_err:
        await char_capped.parse(_EN_HTML, source=_source())
    assert char_err.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert char_err.value.retryable is False


@pytest.mark.asyncio
async def test_url_parser_produces_deterministic_hashes_across_workspaces_and_runs_off_loop(
    monkeypatch: pytest.MonkeyPatch,
):
    parser = TrafilaturaUrlParser()
    first = await parser.parse(
        _EN_HTML, source=_source(workspace_id="ws-alpha", source_id="101")
    )
    second = await parser.parse(
        _EN_HTML, source=_source(workspace_id="ws-beta", source_id="202")
    )
    assert first.text == second.text
    assert compute_content_hash(first.text) == compute_content_hash(second.text)

    # Confirm parsing is offloaded via asyncio.to_thread rather than blocking the event loop.
    called_via_to_thread = False
    orig_to_thread = asyncio.to_thread

    async def tracking_to_thread(func, /, *args, **kwargs):
        nonlocal called_via_to_thread
        called_via_to_thread = True
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", tracking_to_thread)
    await parser.parse(_EN_HTML, source=_source())
    assert called_via_to_thread is True


@pytest.mark.asyncio
async def test_url_parser_rejects_raw_compressed_payloads_with_parse_failed():
    gz_html = gzip.compress(_EN_HTML)
    comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw_df = comp.compress(_EN_HTML) + comp.flush()

    parser = TrafilaturaUrlParser()
    for payload in (gz_html, raw_df):
        with pytest.raises(IngestionError) as err:
            await parser.parse(payload, source=_source())
        assert err.value.code is IngestionErrorCode.PARSE_FAILED
        assert err.value.retryable is False


@pytest.mark.asyncio
async def test_url_parser_never_leaks_url_secrets_to_trafilatura_logs(
    caplog: pytest.LogCaptureFixture,
):
    parser = TrafilaturaUrlParser()
    secret_url = "https://user:pass@docs.example.com/private?token=SECRET_REF_VALUE#frag"
    spa = (
        b"<!doctype html><html><head><title>App</title></head>"
        b'<body><div id="root"></div><script src="/app.js"></script></body></html>'
    )
    no_h1 = (
        b"<!doctype html><html><head><title>Pricing</title></head>"
        b"<body><main><p>Starter plan costs $29 monthly.</p></main></body></html>"
    )

    with caplog.at_level(logging.DEBUG, logger="trafilatura"):
        with pytest.raises(IngestionError) as spa_err:
            await parser.parse(spa, source=_source(ref=secret_url))
        assert spa_err.value.code is IngestionErrorCode.EMPTY_CONTENT
        valid = await parser.parse(no_h1, source=_source(ref=secret_url))
        assert "# Pricing" in valid.text
        with_links = await TrafilaturaUrlParser(UrlParserConfig(include_links=True)).parse(
            _EN_HTML, source=_source(ref=secret_url)
        )
        assert "[the FAQ]" in with_links.text

    assert "SECRET_REF_VALUE" not in caplog.text
    assert "user:pass" not in caplog.text


@pytest.mark.asyncio
async def test_url_parser_decodes_windows_1256_arabic_without_meta_even_when_padded():
    parser = TrafilaturaUrlParser()
    short_ar = (
        "<!doctype html><html><head><title>سياسة الاستبدال</title></head>"
        "<body><main><h1>سياسة الاستبدال</h1>"
        "<p>يمكن استبدال المنتجات غير المستخدمة خلال 14 يوما.</p>"
        "</main></body></html>"
    ).encode("windows-1256")
    parsed_short = await parser.parse(short_ar, source=_source())
    assert "# سياسة الاستبدال" in parsed_short.text
    assert "يمكن استبدال المنتجات" in parsed_short.text

    padded_ar = (
        "<!doctype html><html><head><style>"
        + ("a" * 5500)
        + "</style></head><body><main><h1>سياسة الاستبدال</h1>"
        "<p>يمكن استبدال المنتجات غير المستخدمة خلال 14 يوما من تاريخ الاستلام بسهولة.</p>"
        "</main><script>"
        + ("b" * 5500)
        + "</script></body></html>"
    ).encode("windows-1256")
    parsed_padded = await parser.parse(padded_ar, source=_source())
    assert "\ufffd" not in parsed_padded.text
    assert "سياسة الاستبدال" in parsed_padded.text
    assert "يمكن استبدال المنتجات" in parsed_padded.text


@pytest.mark.asyncio
async def test_url_parser_short_faq_strips_nav_and_handles_fences_and_h2_dedupe():
    parser = TrafilaturaUrlParser()
    short_faq = (
        b"<html><head><title>Store Hours</title></head>"
        b'<body><header><nav><a href="/">Home</a> <a href="/shop">Shop</a></nav></header>'
        b"<main><article><h1>Store Hours</h1><p>Open daily 9am to 6pm GST.</p></article></main>"
        b"<footer>Copyright 2026</footer></body></html>"
    )
    faq = await parser.parse(short_faq, source=_source())
    assert "# Store Hours" in faq.text
    assert "Home" not in faq.text
    assert "Open daily 9am to 6pm GST." in faq.text

    code_hash = (
        b"<html><head><title>API Guide</title></head><body><main>"
        b"<pre><code># Initialize client\nclient = FelOps()\n</code></pre>"
        b"<p>Follow the setup instructions above to connect safely to the API.</p>"
        b"</main></body></html>"
    )
    parsed_code = await parser.parse(code_hash, source=_source())
    assert parsed_code.text.startswith("# API Guide\n\n")

    h2_same = (
        b"<html><head><title>Shipping Policy</title></head><body><main>"
        b"<h2>Shipping Policy</h2>"
        b"<p>Orders ship within 24 business hours across all regions.</p>"
        b"</main></body></html>"
    )
    parsed_h2 = await parser.parse(h2_same, source=_source())
    assert parsed_h2.text.count("Shipping Policy") == 1


@pytest.mark.asyncio
async def test_url_parser_exact_limits_options_and_metadata_recursion(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="max_extracted_chars"):
        UrlParserConfig(max_extracted_chars=True)
    with pytest.raises(ValueError, match="max_html_elements"):
        UrlParserConfig(max_html_elements=0)
    with pytest.raises(ValueError, match="favor_recall"):
        UrlParserConfig(favor_recall=True, favor_precision=True)

    exact_html = b"<html><body><main><p>Exact boundary text body here.</p></main></body></html>"
    baseline = await TrafilaturaUrlParser().parse(exact_html, source=_source())
    exact_chars = len(baseline.text)
    assert (
        await TrafilaturaUrlParser(UrlParserConfig(max_extracted_chars=exact_chars)).parse(
            exact_html, source=_source()
        )
    ).text == baseline.text
    with pytest.raises(IngestionError) as char_err:
        await TrafilaturaUrlParser(UrlParserConfig(max_extracted_chars=exact_chars - 1)).parse(
            exact_html, source=_source()
        )
    assert char_err.value.code is IngestionErrorCode.VALIDATION_ERROR

    no_tables = await TrafilaturaUrlParser(UrlParserConfig(include_tables=False)).parse(
        _EN_HTML, source=_source()
    )
    assert "| Region |" not in no_tables.text

    recall = await TrafilaturaUrlParser(UrlParserConfig(favor_recall=True)).parse(
        _EN_HTML, source=_source()
    )
    assert "Eligibility Rules" in recall.text

    import trafilatura as _trafilatura

    def boom_metadata(*args, **kwargs):
        raise RecursionError("deep metadata")

    monkeypatch.setattr(_trafilatura, "extract_metadata", boom_metadata)
    no_h1 = (
        b"<html><head><title>T</title></head>"
        b"<body><main><p>Plain body text without heading.</p></main></body></html>"
    )
    fallback = await TrafilaturaUrlParser().parse(no_h1, source=_source())
    assert "Plain body text without heading." in fallback.text
