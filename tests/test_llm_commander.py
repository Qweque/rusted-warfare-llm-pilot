import unittest

from bridge.llm_commander import LlmCommander, extract_text, parse_json_reply


class ExtractTextTests(unittest.TestCase):
    def test_first_text_block_wins(self):
        reply = {"content": [{"type": "thinking", "thinking": "..."},
                             {"type": "text", "text": "hello"}]}
        self.assertEqual(extract_text(reply), "hello")

    def test_plain_text_fallback(self):
        self.assertEqual(extract_text({"text": "hi"}), "hi")

    def test_missing_text_raises(self):
        with self.assertRaises(ValueError):
            extract_text({"content": []})


class ParseJsonReplyTests(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(parse_json_reply('{"a": 1}'), {"a": 1})

    def test_code_fence_and_prose_are_tolerated(self):
        text = 'Sure.\n```json\n{"econ_priority": ["extractor"]}\n```'
        self.assertEqual(parse_json_reply(text)["econ_priority"], ["extractor"])

    def test_no_object_raises(self):
        with self.assertRaises(ValueError):
            parse_json_reply("no json here")


class CredentialTests(unittest.TestCase):
    def test_missing_credentials_are_reported_without_values(self):
        commander = LlmCommander(token=None, base_url="http://localhost")
        commander._token = None
        with self.assertRaises(RuntimeError):
            commander.start()

    def test_api_key_goes_to_x_api_key_header(self):
        commander = LlmCommander(token="secret", base_url="http://localhost")
        headers = commander._headers()
        self.assertEqual(headers.get("x-api-key"), "secret")
        self.assertNotIn("authorization", headers)

    def test_base_url_trailing_slash_is_removed(self):
        commander = LlmCommander(token="x", base_url="http://localhost/")
        self.assertEqual(commander.base_url, "http://localhost")


if __name__ == "__main__":
    unittest.main()
