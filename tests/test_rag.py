"""Fast offline tests (no models, no API calls):  python -m unittest discover tests"""
import json, os, sys, tempfile, threading, unittest, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app, rag

HIT = dict(page=3, para="7", section="s", text="found each of the Charges proven", score=2.0)


class Stub:
    def __init__(self, hits): self.hits = hits
    def search(self, q, **options): return self.hits


class TextAndConfig(unittest.TestCase):
    def test_clean_tidies_whitespace_and_keeps_quotes(self):
        self.assertEqual(rag.clean("It\u2019s \u201cfine\u201d  \n\n\n\nnext"), "It\u2019s \u201cfine\u201d\n\nnext")

    def test_chunks_keep_page_and_paragraph(self):
        pages = [(7, "1) " + "alpha " * 150 + "\n2) " + "beta " * 150)]
        with mock.patch.object(rag, "load_pages", lambda: iter(pages)):
            chunks = rag.chunk_pages()
        self.assertEqual([(c["page"], c["para"]) for c in chunks], [(7, "1"), (7, "2")])
        self.assertIn("alpha", chunks[1]["text"])          # overlap carried over

    def chunks_from(self, pages):
        with mock.patch.object(rag, "load_pages", lambda: iter(pages)):
            return rag.chunk_pages()

    def test_paragraph_split_by_a_page_break_is_rejoined(self):
        chunks = self.chunks_from([(4, "7) The Club said the payment was for services that"), (5, "were never provided. Next sentence.")])
        self.assertEqual(len(chunks), 1)
        self.assertIn("services that were never provided", chunks[0]["text"])
        self.assertEqual((chunks[0]["page"], chunks[0]["page_end"], chunks[0]["para"]), (4, 5, "7"))

    def test_list_items_and_new_paragraphs_are_not_treated_as_continuations(self):
        chunks = self.chunks_from([(4, "7) First paragraph ends here."), (5, "a) A list item\n\n8) Next paragraph.")])
        self.assertEqual(chunks[0]["para_to"], "8")
        self.assertNotIn("here. a)", chunks[0]["text"])

    def test_chunks_continuing_a_paragraph_keep_its_number_and_appendix(self):
        long = "Sentence one is here. " * 80
        pages = [(9, "APPENDIX 16 MANCINI\n\n12) " + long), (10, "13) Short paragraph.")]
        chunks = self.chunks_from(pages)
        self.assertTrue(all(c["appendix"] == 16 for c in chunks))
        self.assertEqual(chunks[-1]["para"], "13")
        self.assertEqual(rag.cite(dict(chunks[0], page_end=chunks[0]["page"])), "Appendix 16, p.9, para 12")

    def test_list_numbers_inside_a_paragraph_do_not_reset_the_paragraph_number(self):
        chunks = self.chunks_from([(3, "15) The Club argued:\n\n1) first point\n\n2) second point\n\n16) Next paragraph.")])
        self.assertEqual((chunks[0]["para"], chunks[0]["para_to"]), ("15", "16"))

    def test_chunks_never_mix_two_appendices(self):
        chunks = self.chunks_from([(9, "APPENDIX 1 FIRST\n\n1) One.\n\n2) Two."), (10, "APPENDIX 2 SECOND\n\n1) Again.")])
        self.assertEqual([(c["appendix"], c["para"], c["para_to"]) for c in chunks], [(1, "1", "2"), (2, "1", "1")])

    def test_overlap_starts_at_a_sentence(self):
        text = "First sentence goes here. " * 12 + "Final sentence of the chunk."
        tail = rag.overlap_text(text)
        self.assertTrue(tail.startswith("First sentence") and tail.endswith("chunk."))
        self.assertLessEqual(len(tail), rag.OVERLAP + 50)

    def test_section_belongs_to_the_chunk_that_contains_it(self):
        body = "x" * 900
        pages = [(1, "(A) Introduction\n\n1) " + body + "\n\n(B) Later heading\n\n2) " + body)]
        chunks = self.chunks_from(pages)
        self.assertTrue(chunks[0]["section"].startswith("(A) Introduction"))
        self.assertTrue(chunks[1]["section"].startswith("(B) Later heading"))

    def test_black_bars_become_redaction_markers(self):
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Before")
        page.draw_rect(fitz.Rect(130, 88, 330, 106), color=None, fill=(0, 0, 0))
        page.insert_text((72, 140), "sitting as a Commission")
        page.draw_rect(fitz.Rect(72, 200, 300, 230), color=None, fill=(0, 0, 0))     # bar over empty space
        text = rag.page_text(page)
        self.assertIn("Before [REDACTED]", " ".join(text.split()))
        self.assertEqual(text.count("[REDACTED]"), 2)
        clean_page = doc.new_page()
        clean_page.insert_text((72, 100), "Nothing hidden here")
        self.assertNotIn("REDACTED", rag.page_text(clean_page))

    def test_appendix_title_is_kept_with_each_chunk(self):
        chunks = self.chunks_from([(9, "APPENDIX 33\nNARRATIVE OF EVENTS\n\n1) Text of the first paragraph.")])
        self.assertEqual((chunks[0]["appendix"], chunks[0]["appendix_title"]), (33, "NARRATIVE OF EVENTS"))
        self.assertEqual(rag.where(chunks[0]), "Appendix 33 - NARRATIVE OF EVENTS")

    def test_long_chunks_are_embedded_in_pieces_that_cover_all_the_text(self):
        text = " ".join(f"This is sentence number {i} of a long paragraph." for i in range(60))
        pieces = rag.windows(text)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p) <= rag.PIECE_CHARS for p in pieces))
        self.assertEqual(" ".join(pieces).split(), text.split())
        self.assertEqual(rag.windows("short."), ["short."])

    def test_stale_or_incomplete_index_is_detected(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(rag, "INDEX_DIR", Path(d) / "index"), mock.patch.object(rag, "PREBUILT", Path(d) / "pre"):
            rag.INDEX_DIR.mkdir(); rag.PREBUILT.mkdir()
            self.assertFalse(rag.index_is_current())                       # nothing built yet
            for name in ("chunks.json", "dense.faiss", "owners.json"):
                (rag.INDEX_DIR / name).write_text("x")
            self.assertFalse(rag.index_is_current())                       # an old index has no stamp
            (rag.INDEX_DIR / "stamp").write_text("abc")
            self.assertTrue(rag.index_is_current())                        # no prebuilt stamp to compare with
            (rag.PREBUILT / "chunks.sha256").write_text("abc\n")
            self.assertTrue(rag.index_is_current())
            (rag.PREBUILT / "chunks.sha256").write_text("new-code")
            self.assertFalse(rag.index_is_current())                       # built by different code

    def test_env_loader(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KEEP": "real"}):
            f = Path(d) / ".env"
            f.write_text('# note\nexport DEMO_KEY="abc"\nKEEP=file\n', encoding="utf-8-sig")
            rag.load_env(f)
            self.assertEqual((os.environ["DEMO_KEY"], os.environ["KEEP"]), ("abc", "real"))


class Download(unittest.TestCase):
    def test_pdf_is_fetched_once_and_validated(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d) / "good", Path(d) / "bad"
            good.write_bytes(b"%PDF-1.7 demo"); bad.write_bytes(b"<html>error</html>")
            with mock.patch.object(rag, "PDF", Path(d) / "data" / "decision.pdf"):
                with self.assertRaises(ValueError):
                    rag.ensure_pdf(bad.as_uri())
                self.assertFalse(rag.PDF.exists())
                rag.ensure_pdf(good.as_uri())
                rag.ensure_pdf(bad.as_uri())              # already present: no download
                self.assertEqual(rag.PDF.read_bytes(), b"%PDF-1.7 demo")


class Overview(unittest.TestCase):
    def test_only_whole_document_questions_are_routed(self):
        for q in ("give an overall summary", "Summarise the case", "What is this decision about?"):
            self.assertTrue(rag.is_overview(q), q)
        for q in ("Summarise the Mancini arrangement", "What was Mancini's overall salary?"):
            self.assertFalse(rag.is_overview(q), q)


class Answering(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(rag, "rewrite_query", return_value=None)
        p.start(); self.addCleanup(p.stop)

    def test_low_score_is_refused_without_calling_llm(self):
        with mock.patch.object(rag, "llm") as llm:
            text, _ = rag.answer("q", Stub([dict(HIT, score=-11.0)]))
        self.assertIn("couldn't find", text)
        llm.assert_not_called()

    def test_citation_markers_are_normalised(self):
        with mock.patch.object(rag, "llm", return_value="Proven【1†p.3】."):
            self.assertEqual(rag.answer("q", Stub([HIT]))[0], "Proven[1].")
        with mock.patch.object(rag, "llm", return_value="Proven [1\u2020para 7]."):
            self.assertEqual(rag.answer("q", Stub([HIT]))[0], "Proven [1].")

    def test_invented_citation_numbers_are_removed(self):
        with mock.patch.object(rag, "llm", return_value="Proven [1][36]."):
            self.assertEqual(rag.answer("q", Stub([HIT]))[0], "Proven [1].")

    def test_pinned_pages_are_always_given_to_the_model(self):
        stub = Stub([dict(HIT, id=9, page=500)])
        stub.chunks = [dict(id=1, page=rag.PINNED_PAGES[0], para="1", section="s", text="opening summary")]
        with mock.patch.object(rag, "llm", return_value="ok") as llm:
            _, hits = rag.answer("q", stub)
        self.assertEqual([h["page"] for h in hits], [500, rag.PINNED_PAGES[0]])
        self.assertIn("opening summary", llm.call_args[0][0])

    def test_rate_limit_switches_to_fallback_model(self):
        busy = urllib.error.HTTPError("u", 429, "busy", {}, None)
        ok = {"choices": [{"message": {"content": "hi"}}]}
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}), \
                mock.patch.object(rag, "_post", side_effect=[busy, ok]) as post:
            self.assertEqual(rag.llm("q"), "hi")
        self.assertEqual(post.call_args[0][1]["model"], rag.GROQ_FALLBACK)

    def test_model_can_route_to_overview(self):
        stub = Stub([])
        stub.chunks = [dict(id=1, page=rag.PINNED_PAGES[0], para="1", section="s", text="opening")]
        with mock.patch.object(rag, "rewrite_query", return_value="OVERVIEW"), \
                mock.patch.object(rag, "llm", return_value="ok"):
            _, hits = rag.answer("kya hua?", stub)
        self.assertEqual([h["id"] for h in hits], [1])

    def test_main_decision_passages_are_added_once(self):
        class Two(Stub):
            def search(self, q, max_page=None, **options):
                return [dict(HIT, id=2, page=10)] if max_page else [dict(HIT, id=9, page=500)]

        with mock.patch.object(rag, "llm", return_value="ok") as llm:
            _, hits = rag.answer("q", Two([]))
        self.assertEqual([h["id"] for h in hits], [9, 2])
        self.assertIn("(main decision, p.10", llm.call_args[0][0])
        self.assertIn("(appendix, p.500", llm.call_args[0][0])

    def test_llm_error_falls_back_without_leaking_details(self):
        with mock.patch.object(rag, "llm", side_effect=ValueError("Bearer SECRET")):
            text, _ = rag.answer("q", Stub([HIT]))
        self.assertIn("LLM call failed (ValueError)", text)
        self.assertNotIn("SECRET", text)


class AnswerCache(unittest.TestCase):
    def test_repeats_are_cached_but_failures_are_not(self):
        from streamlit.testing.v1 import AppTest
        calls = []

        def fake(q, retriever):
            calls.append(q)
            failed = "fail" in q
            return (rag.FALLBACK_START + " busy)" if failed else "ok"), [HIT]

        script = str(rag.ROOT / "streamlit_app.py")
        with mock.patch.object(rag, "answer", fake), mock.patch.object(rag, "Retriever", lambda: object()), \
                mock.patch.object(rag, "index_is_current", lambda: True):
            for q in ("Cache me?", "  cache ME ", "please fail", "please fail"):
                at = AppTest.from_file(script, default_timeout=60).run()      # a new visitor each time
                at.chat_input[0].set_value(q).run()
                self.assertEqual(len(at.exception), 0)
        self.assertEqual(calls, ["Cache me?", "please fail", "please fail"])


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"
        app.ALLOWED_HOSTS.add(f"127.0.0.1:{cls.srv.server_port}")
        app.Handler.log_message = lambda *a: None
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()

    def status(self, path, data=None, headers=None):
        try:
            req = urllib.request.Request(self.url + path, data, headers or {})
            return urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as e:
            return e.code

    def test_secrets_are_not_served(self):
        for path in ("/.env", "/../.env", "/rag.py"):
            self.assertEqual(self.status(path), 404, path)

    def test_page_loads(self):
        self.assertEqual(self.status("/"), 200)

    def test_bad_requests_rejected(self):
        js = {"Content-Type": "application/json"}
        self.assertEqual(self.status("/api/ask", b'{"question": " "}', js), 400)
        self.assertEqual(self.status("/api/ask", b"not json", js), 400)
        self.assertEqual(self.status("/api/ask", b"question=x"), 404)

    def test_foreign_host_rejected(self):
        self.assertEqual(self.status("/", headers={"Host": "evil.example"}), 404)


if __name__ == "__main__":
    unittest.main()
