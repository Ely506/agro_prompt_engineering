import ast
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "src" else _HERE

PROVIDER_META = {
    "gigachat": {
        "model_label": "GigaChat 3.5 Ultra",
        "model_url": "https://giga.chat/",
        "env_key": "GIGACHAT_KEY",
        "api_name": "GigaChat API",
    },
    "qwen": {
        "model_label": "Qwen3-235B-A22B",
        "model_url": "https://chat.qwen.ai/",
        "env_key": "QWEN_KEY",
        "api_name": "Qwen API",
    },
    "deepseek": {
        "model_label": "DeepSeek-R1",
        "model_url": "https://chat.deepseek.com/",
        "env_key": "DEEPSEEK_KEY",
        "api_name": "DeepSeek API",
    },
}

PROFILES = {
    "1": {
        "title": "Уровень 1 — Личный огород и дача (ЛПХ)",
        "for_whom": "Для частных садоводов и пожилых пользователей: простой язык, бытовые меры, безопасность",
        "provider": "gigachat",
        "reason": "лидер эксперимента на Уровне 1 (4,63) с лучшей читаемостью (FRE_ru = 52,9)",
        "prompt_file": "level1_lph.txt",
    },
    "2": {
        "title": "Уровень 2 — Малое фермерское хозяйство (КФХ / теплицы)",
        "for_whom": "Для фермеров: расчёты на площадь, таблицы подкормок, препараты из Госкаталога РФ",
        "provider": "qwen",
        "reason": "лидер эксперимента на Уровне 2 (4,63): точнее строит таблицы фертигации и схемы IRAC",
        "prompt_file": "level2_kfh.txt",
    },
    "3": {
        "title": "Уровень 3 — Среднее сельхозпредприятие (поля, сады, виноградники)",
        "for_whom": "Для агрономов: схемы защиты BBCH/FRAC, агрохимические расчёты, документация",
        "provider": "deepseek",
        "reason": "лидер эксперимента на Уровне 3 (4,72): выше точность пошаговых расчётов (CoT) и схем BBCH/FRAC",
        "prompt_file": "level3_medium.txt",
    },
    "4": {
        "title": "Уровень 4 — Агрохолдинг и точное земледелие",
        "for_whom": "Для инженеров и аналитиков: карты NDVI, валидный JSON для ГИС, скрипты на Python",
        "provider": "deepseek",
        "reason": "лидер эксперимента на Уровне 4 (5,00): 100% валидность JSON и исполняемого Python-кода",
        "prompt_file": "level4_holding.txt",
    },
}

MAX_HISTORY_MESSAGES = 12


def line(char: str = "─", length: int = 72) -> str:
    return char * length


def load_env() -> dict:
    """Читает API-ключи и настройки из файла .env в корне проекта (сторонние библиотеки не нужны)."""
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw and not raw.startswith("#") and "=" in raw:
                k, v = raw.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def resolve_profile(level: str, env: dict) -> dict:
    """Возвращает профиль уровня с учётом переопределения провайдера в .env (LEVEL_1_PROVIDER..LEVEL_4_PROVIDER)."""
    cfg = dict(PROFILES[level])
    override = env.get(f"LEVEL_{level}_PROVIDER", "").strip().lower()
    if override in PROVIDER_META:
        cfg["provider"] = override
    meta = PROVIDER_META[cfg["provider"]]
    cfg["model_label"] = meta["model_label"]
    cfg["model_url"] = meta["model_url"]
    return cfg


def load_system_prompt_template(cfg: dict) -> str:
    """Читает системный промпт из единого источника — папки prompts/."""
    prompt_path = ROOT / "prompts" / cfg["prompt_file"]
    if not prompt_path.exists():
        raise FileNotFoundError(f"Не найден файл системного промпта: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def build_system_prompt(cfg: dict, region: str, season: str) -> str:
    """Собирает итоговый системный промпт, добавляя регион и сезон только если пользователь их указал."""
    parts = []
    if region:
        parts.append(f"Регион / климатическая зона: {region}")
    if season:
        parts.append(f"Сезон / месяц: {season}")

    if parts:
        context_note = "Условия пользователя: " + "; ".join(parts) + "."
    else:
        context_note = (
            "Регион и сезон пользователем не указаны: дай универсальные рекомендации для РФ "
            "и при необходимости вежливо уточни регион или время года."
        )
    base_prompt = load_system_prompt_template(cfg)
    return f"{base_prompt}\n\n{context_note}"


def ask_gigachat(messages: list, env: dict) -> str:
    """Запрос к GigaChat API (требуется пакет: pip install gigachat)."""
    from gigachat import GigaChat
    from gigachat.exceptions import AuthenticationError, ResponseError
    import httpx

    base_url = env.get("GIGACHAT_BASE_URL") or "https://api.giga.chat/v1"
    kwargs = {
        "base_url": base_url,
        "credentials": env["GIGACHAT_KEY"],
        "scope": env.get("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS",
        "model": env.get("GIGACHAT_MODEL") or "GigaChat-3-Ultra",
        "verify_ssl_certs": True,
        "timeout": 90,
    }
    if env.get("GIGACHAT_CA_BUNDLE"):
        kwargs["ca_bundle_file"] = env["GIGACHAT_CA_BUNDLE"]

    try:
        with GigaChat(**kwargs) as giga:
            response = giga.chat({"messages": messages, "temperature": 0.2, "top_p": 0.9})
            return response.choices[0].message.content
    except AuthenticationError as err:
        raise urllib.error.HTTPError(base_url, 401, f"Ошибка авторизации GigaChat: {err}", {}, None) from err
    except ResponseError as err:
        code = getattr(err, "status_code", None) or (
            err.args[1] if len(err.args) > 1 and isinstance(err.args[1], int) else 500
        )
        raise urllib.error.HTTPError(base_url, code, str(err), {}, None) from err
    except (httpx.HTTPError, OSError) as err:
        raise urllib.error.URLError(err) from err

def ask_openai_compatible(messages: list, url: str, api_key: str, model: str) -> str:
    """Запрос к DeepSeek или Qwen на стандартной библиотеке Python (0 дополнительных установок)."""
    body = {"model": model, "messages": messages}
    if "reasoner" not in model.lower():
        body["temperature"] = 0.2
        body["top_p"] = 0.9
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def trim_history(messages: list, max_messages: int = MAX_HISTORY_MESSAGES) -> list:
    """Оставляет системный промпт и не более max_messages последних реплик."""
    if len(messages) <= max_messages + 1:
        return messages
    return [messages[0]] + messages[-max_messages:]


def validate_response(level: str, reply: str) -> list[str]:
    """Автоматическая проверка структуры ответа (для Уровня 4: валидность JSON и синтаксис Python)."""
    warnings = []
    if level == "4":
        json_match = re.search(r"```json\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
        py_match = re.search(r"```python\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, dict) and "prescription_zones" in parsed:
                    zones = parsed.get("prescription_zones", [])
                    required = {
                        "zone_id",
                        "ndvi_range",
                        "strategy_ru_kg_ha",
                        "strategy_eu_kg_ha",
                        "field_check_required",
                    }
                    for idx, z in enumerate(zones, 1):
                        missing = required - set(z.keys()) if isinstance(z, dict) else required
                        if missing:
                            warnings.append(f"В JSON (зона {idx}) отсутствуют поля: {', '.join(sorted(missing))}.")
            except json.JSONDecodeError as err:
                warnings.append(f"Невалидный JSON в ответе: {err}.")
        elif py_match:
            try:
                ast.parse(py_match.group(1))
            except SyntaxError as err:
                warnings.append(f"Синтаксическая ошибка в Python-коде: {err}.")
        else:
            warnings.append("Для Уровня 4 ожидался блок ```json``` или ```python```, но он не обнаружен.")
    return warnings


def call_provider(provider: str, messages: list, env: dict) -> str:
    """Единая точка вызова выбранного провайдера."""
    if provider == "gigachat":
        return ask_gigachat(messages, env)
    if provider == "deepseek":
        return ask_openai_compatible(
            messages,
            "https://api.deepseek.com/chat/completions",
            env["DEEPSEEK_KEY"],
            env.get("DEEPSEEK_MODEL") or "deepseek-reasoner",
        )
    return ask_openai_compatible(
        messages,
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        env["QWEN_KEY"],
        env.get("QWEN_MODEL") or "qwen3-235b-a22b",
    )


def get_fallback_providers(current_provider: str, env: dict) -> list[str]:
    """Возвращает доступных резервных провайдеров, для которых заданы ключи в .env."""
    order = ["gigachat", "qwen", "deepseek"]
    return [p for p in order if p != current_provider and env.get(PROVIDER_META[p]["env_key"])]


def run_online_chat(provider: str, level: str, cfg: dict, system_prompt: str, env: dict) -> None:
    """Режим живого диалога с нейросетью прямо в консоли с резервным переключением."""
    messages = [{"role": "system", "content": system_prompt}]
    active_provider = provider

    print("\n" + line("═"))
    print(f"  ОНЛАЙН-ЧАТ АКТИВЕН  |  Подключение: {PROVIDER_META[active_provider]['api_name']}")
    print(line("═"))
    print("Как пользоваться чатом:")
    print("  • Просто напишите свой вопрос обычными словами и нажмите Enter.")
    print("  • Программа сама добавила скрытые правила вашего уровня — нейросеть уже настроена.")
    print("  • Введите 'промпт', чтобы посмотреть скрытую инструкцию, или 'выход', чтобы закончить.")
    print(line())

    while True:
        user_text = input("\nВаш вопрос: ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"выход", "exit", "quit"}:
            print("\nРабота чата завершена. Хорошего урожая!")
            break
        if user_text.lower() == "промпт":
            print("\n[Скрытый системный промпт, отправляемый нейросети]:")
            print(system_prompt)
            continue

        messages.append({"role": "user", "content": user_text})
        messages = trim_history(messages)
        print("Отправляю запрос нейросети, подождите...")

        reply = None
        candidates = [active_provider] + get_fallback_providers(active_provider, env)
        for idx, cand in enumerate(candidates):
            try:
                reply = call_provider(cand, messages, env)
                if idx > 0:
                    active_provider = cand
                    print(f"[Инфо] Переключено на резервный канал: {PROVIDER_META[cand]['api_name']}.")
                break
            except ImportError:
                print(f"\n[!] Для {PROVIDER_META[cand]['api_name']} не установлен пакет (pip install gigachat).")
            except urllib.error.HTTPError as err:
                if err.code in (401, 403):
                    print(f"\n[!] Ошибка авторизации {PROVIDER_META[cand]['api_name']} (HTTP {err.code}): проверьте API-ключ.")
                else:
                    print(f"\n[!] Ошибка сервера {PROVIDER_META[cand]['api_name']} (HTTP {err.code}).")
            except (urllib.error.URLError, TimeoutError) as err:
                print(f"\n[!] Сетевая ошибка при обращении к {PROVIDER_META[cand]['api_name']}: {err}.")
            except (json.JSONDecodeError, KeyError, ValueError) as err:
                print(f"\n[!] Некорректный формат ответа от {PROVIDER_META[cand]['api_name']}: {err}.")

        if reply is None:
            messages.pop()
            print("\n[!] Не удалось получить ответ ни от основного, ни от резервных API.")
            print("Переключаю в режим офлайн-генератора промптов (без локальной LLM)...")
            run_offline_mode(cfg, system_prompt, first_question=user_text)
            break

        messages.append({"role": "assistant", "content": reply})
        messages = trim_history(messages)

        print("\n" + line("─"))
        print(f"ОТВЕТ АГРО-АССИСТЕНТА ({cfg['title']}):")
        print(line("─"))
        print(reply)
        for warn in validate_response(level, reply):
            print(f"[Предупреждение валидации] {warn}")
        print(line("─"))
        print("Что делать дальше: можете задать уточняющий вопрос (контекст сохраняется)")
        print("или ввести 'выход'. Перед применением препаратов сверяйте дозировку на упаковке и в Госкаталоге РФ.")


def run_offline_mode(cfg: dict, system_prompt: str, first_question: str = "") -> None:
    """Офлайн-генератор промптов (без локальной LLM): собирает промпт и сохраняет историю запросов."""
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    print("\n" + line("═"))
    print("  ОФЛАЙН-ГЕНЕРАТОР ПРОМПТОВ (БЕЗ ЛОКАЛЬНОЙ LLM)")
    print(line("═"))
    print("Программа преобразует ваш обычный вопрос в структурированный промпт для веб-чата нейросети.")
    print("Для завершения работы введите 'выход'.")

    pending = first_question
    while True:
        if pending:
            query = pending
            pending = ""
        else:
            query = input("\nВведите ваш обычный вопрос: ").strip()

        if not query:
            continue
        if query.lower() in {"выход", "exit", "quit"}:
            print("\nРабота завершена.")
            break

        smart_prompt = f"{system_prompt}\n\nЗапрос пользователя: {query}"
        date_str = datetime.now().strftime("%Y-%m-%d")
        idx = 1
        while (out_dir / f"prompt_{date_str}_{idx}.txt").exists():
            idx += 1
        out_file = out_dir / f"prompt_{date_str}_{idx}.txt"
        out_file.write_text(smart_prompt, encoding="utf-8")

        print("\n" + line("─"))
        print("ГОТОВЫЙ «УМНЫЙ» ПРОМПТ:")
        print(line("─"))
        print(smart_prompt)
        print(line("─"))
        print("ЧТО ДЕЛАТЬ С ЭТИМ РЕЗУЛЬТАТОМ:")
        print(f"  1. Скопируйте текст выше (он также сохранён в файл: results/{out_file.name}).")
        print(f"  2. Откройте рекомендованную нейросеть: {cfg['model_label']} ({cfg['model_url']}).")
        print("  3. Вставьте этот текст в чат — модель сразу ответит в нужном формате и с учётом безопасности.")
        print("  4. Чтобы получить живой ответ прямо здесь в консоли, добавьте API-ключ в файл .env.")


def main() -> None:
    env = load_env()

    print("\n" + line("═"))
    print("  АГРО-АССИСТЕНТ: АДАПТИВНОЕ ПРОМПТ-ПРОЕКТИРОВАНИЕ ДЛЯ АПК")
    print(line("═"))
    print("Эта программа подбирает оптимальную нейросеть и настраивает её под ваш уровень хозяйства.\n")

    print("ШАГ 1. Выберите ваш технологический уровень:")
    for key, cfg in PROFILES.items():
        print(f"  [{key}] {cfg['title']}")
        print(f"      {cfg['for_whom']}")

    while True:
        level = input("\nВведите цифру от 1 до 4: ").strip()
        if level in PROFILES:
            break
        print("Пожалуйста, введите одну цифру: 1, 2, 3 или 4.")

    print("\nШАГ 2. Уточните условия (НЕОБЯЗАТЕЛЬНО — чтобы пропустить, просто нажмите Enter):")
    region = input("  • Регион или климатическая зона (например, Ростовская область / Кубань / Урал): ").strip()
    season = input("  • Текущий сезон или месяц (например, Июль / Весна): ").strip()

    cfg = resolve_profile(level, env)
    system_prompt = build_system_prompt(cfg, region, season)

    print("\n" + line("─"))
    print("ИТОГ ПОДБОРА СИСТЕМЫ:")
    print(f"  • Выбранный уровень:    {cfg['title']}")
    print(f"  • Регион / зона:        {region if region else 'не указан (универсальные рекомендации РФ)'}")
    print(f"  • Сезон / месяц:        {season if season else 'не указан'}")
    print(f"  • Рекомендуемая модель: {cfg['model_label']}")
    print(f"  • Почему эта модель:    {cfg['reason']}")
    print(line("─"))

    provider = cfg["provider"]
    has_target_key = bool(env.get(PROVIDER_META[provider]["env_key"]))
    fallbacks = get_fallback_providers(provider, env)

    if has_target_key:
        print("\nШАГ 3. Выберите режим работы:")
        print(f"  [1] Запустить живой онлайн-чат с {cfg['model_label']}")
        print("  [2] Только сформировать промпт (офлайн-генератор, без отправки в сеть)")
        mode = input("Ваш выбор: ").strip() or "1"
        if mode == "1":
            run_online_chat(provider, level, cfg, system_prompt, env)
        else:
            run_offline_mode(cfg, system_prompt)

    elif fallbacks:
        fb = fallbacks[0]
        print(
            f"\nКлюч {PROVIDER_META[provider]['env_key']} не найден в .env, "
            f"но доступен резервный {PROVIDER_META[fb]['api_name']}."
        )
        print("ШАГ 3. Выберите режим работы:")
        print(f"  [1] Запустить живой онлайн-чат через резервный {PROVIDER_META[fb]['model_label']}")
        print(f"  [2] Сформировать промпт офлайн для вставки в {cfg['model_label']}")
        mode = input("Ваш выбор: ").strip() or "1"
        if mode == "1":
            run_online_chat(fb, level, cfg, system_prompt, env)
        else:
            run_offline_mode(cfg, system_prompt)

    else:
        print("\n[Инфо] API-ключи в файле .env не указаны — запускается офлайн-генератор промптов.")
        run_offline_mode(cfg, system_prompt)


if __name__ == "__main__":
    main()