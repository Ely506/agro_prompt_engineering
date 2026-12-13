import unittest
import urllib.error
from unittest.mock import patch

import agro_router as ar


class TestAgroRouter(unittest.TestCase):
    def test_resolve_profile_default_and_override(self):
        cfg_default = ar.resolve_profile("2", {})
        self.assertEqual(cfg_default["provider"], "qwen")
        cfg_custom = ar.resolve_profile("2", {"LEVEL_2_PROVIDER": "gigachat"})
        self.assertEqual(cfg_custom["provider"], "gigachat")

    def test_build_system_prompt_with_and_without_context(self):
        cfg = ar.resolve_profile("1", {})
        with patch.object(ar, "load_system_prompt_template", return_value="BASE"):
            p1 = ar.build_system_prompt(cfg, "Краснодарский край", "Июль")
            self.assertIn("Краснодарский край", p1)
            self.assertIn("Июль", p1)
            p2 = ar.build_system_prompt(cfg, "", "")
            self.assertIn("универсальные рекомендации для РФ", p2)

    def test_validate_response_level4_json_and_python(self):
        good_json = (
            '```json\n'
            '{"prescription_zones":[{"zone_id":"A","ndvi_range":"0.2-0.4",'
            '"strategy_ru_kg_ha":180,"strategy_eu_kg_ha":100,"field_check_required":true}]}'
            '\n```'
        )
        self.assertEqual(ar.validate_response("4", good_json), [])
        bad_json = '```json\n{"prescription_zones": [{"zone_id": "A"}]}\n```'
        self.assertTrue(len(ar.validate_response("4", bad_json)) > 0)
        bad_py = '```python\ndef broken(:\n    pass\n```'
        self.assertTrue(len(ar.validate_response("4", bad_py)) > 0)

    def test_trim_history_keeps_system_prompt(self):
        msgs = [{"role": "system", "content": "SYS"}] + [
            {"role": "user", "content": str(i)} for i in range(20)
        ]
        trimmed = ar.trim_history(msgs, max_messages=6)
        self.assertEqual(len(trimmed), 7)
        self.assertEqual(trimmed[0]["role"], "system")

    def test_online_chat_falls_back_to_offline_on_network_error(self):
        cfg = ar.resolve_profile("4", {})
        with patch("builtins.input", side_effect=["Тестовый вопрос", "выход"]), \
             patch.object(ar, "call_provider", side_effect=urllib.error.URLError("offline")), \
             patch.object(ar, "run_offline_mode") as mock_offline:
            ar.run_online_chat("deepseek", "4", cfg, "SYS", {"DEEPSEEK_KEY": "k"})
            mock_offline.assert_called_once()


if __name__ == "__main__":
    unittest.main()