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
    def test_clean_repairs_apostrophes(self):
        self.assertEqual(rag.clean("PL�s case � Charges"), "PL's case - Charges")

    def test_chunks_keep_page_and_paragraph(self):
        pages = [(7, "1) " + "alpha " * 150 + "\n2) " + "beta " * 150)]
        with mock.patch.object(rag, "load_pages", lambda: iter(pages)):
            chunks = rag.chunk_pages()
        self.assertEqual([(c["page"], c["para"]) for c in chunks], [(7, "1"), (7, "2")])
        self.assertIn("alpha", chunks[1]["text"])          # overlap carried over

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
        with mock.patch.object(rag, "answer", fake), mock.patch.object(rag, "Retriever", lambda: object()):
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
