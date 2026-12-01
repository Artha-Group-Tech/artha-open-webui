"""Dependency-light tests for ask_user option limits; run: python3 -m unittest discover -s test -p test_ask_user_options.py."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest

PATH = Path(__file__).resolve().parents[1] / 'backend/open_webui/utils/ask_user.py'


def _load():
    codec = types.ModuleType('open_webui.utils.json_codec')
    codec.JSONCodec = object
    sys.modules.setdefault('open_webui', types.ModuleType('open_webui'))
    sys.modules.setdefault('open_webui.utils', types.ModuleType('open_webui.utils'))
    sys.modules['open_webui.utils.json_codec'] = codec
    spec = importlib.util.spec_from_file_location('ask_user_under_test', PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ask_user = _load()


def _request(count, allow_other=False):
    options = [{'label': f'Sagar {i}', 'description': f'Match {i}'} for i in range(count)]
    return {'questions': [{'id': 'who', 'question': 'Which Sagar?', 'options': options, 'allow_other': allow_other}]}


class AskUserOptionsTest(unittest.TestCase):
    def test_more_than_three_options_keeps_first_three_and_allows_typing(self):
        result = ask_user.normalize_ask_user_request(_request(5))
        question = result['questions'][0]
        self.assertEqual([o['label'] for o in question['options']], ['Sagar 0', 'Sagar 1', 'Sagar 2'])
        self.assertTrue(question['allow_other'])

    def test_three_options_unchanged(self):
        question = ask_user.normalize_ask_user_request(_request(3))['questions'][0]
        self.assertEqual(len(question['options']), 3)
        self.assertFalse(question['allow_other'])

    def test_fewer_than_two_options_still_rejected(self):
        with self.assertRaisesRegex(ValueError, '2-3 options'):
            ask_user.normalize_ask_user_request(_request(1))


if __name__ == '__main__':
    unittest.main()
