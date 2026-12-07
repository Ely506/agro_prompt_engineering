import json
import os
import urllib.error
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "src" else _HERE

PROFILES = {
    "1": {
        "title": "Уровень 1 — Личный огород и дача (ЛПХ)",
        "for_whom": "Для частных садоводов и пожилых пользователей: простой язык, бытовые меры, безопасность",
        "model_label": "GigaChat 3.5 Ultra",
        "model_url": "https://giga.chat/",
        "provider": "gigachat",
        "reason": "показывает лучшую читаемость на русском языке и точнее учитывает бытовые реалии РФ",
        "system_prompt": (
            "Ты — доброжелательный и опытный агроном-консультант, помогающий владельцу личного огорода. "
            "Пиши простыми, короткими предложениями (до 180 слов) без сложной научной терминологии. "
            "Все дозировки переводи в бытовые меры (чайные и столовые ложки на 10-литровое ведро воды). "
            "Отдавай приоритет безопасным биопрепаратам, разрешённым в РФ, и обязательно выделяй срок ожидания до сбора урожая."
        ),
    },
    "2": {
        "title": "Уровень 2 — Малое фермерское хозяйство (КФХ / теплицы)",
        "for_whom": "Для фермеров: расчёты на площадь, таблицы подкормок, препараты из Госкаталога РФ",
        "model_label": "GigaChat 3.5 Ultra",
        "model_url": "https://giga.chat/",
        "provider": "gigachat",
        "reason": "надёжно работает с российской нормативной базой и перечнем разрешённых препаратов",
        "system_prompt": (
            "Ты — прикладной агроном-консультант для малых фермерских хозяйств (КФХ) в РФ. "
            "Используй только препараты из Государственного каталога пестицидов и агрохимикатов РФ с указанием "
            "действующего вещества, классов IRAC/FRAC, сроков ожидания и совместимости удобрений. "
            "Оформляй расчёты в виде понятной таблицы или пошагового чек-листа."
        ),
    },
    "3": {
        "title": "Уровень 3 — Среднее сельхозпредприятие (поля, сады, виноградники)",
        "for_whom": "Для агрономов: схемы защиты BBCH/FRAC, агрохимические расчёты, документация",
        "model_label": "Qwen3-235B-A22B",
        "model_url": "https://chat.qwen.ai/",
        "provider": "qwen",
        "reason": "эффективно обрабатывает объёмные отчёты и пошаговые расчёты, допускает локальный запуск",
        "system_prompt": (
            "Ты — главный агроном-технолог сельскохозяйственного предприятия в РФ. "
            "Работай по стандартам BBCH и антирезистентным схемам FRAC/IRAC. "
            "Выполняй расчёты пошагово (Chain-of-Thought), явно указывай допущения при нехватке данных "
            "и используй плейсхолдеры [ВСТАВИТЬ_ЗНАЧЕНИЕ] вместо выдуманных цен."
        ),
    },
    "4": {
        "title": "Уровень 4 — Агрохолдинг и точное земледелие",
        "for_whom": "Для инженеров и аналитиков: карты NDVI, валидный JSON для ГИС, скрипты на Python",
        "model_label": "DeepSeek-R1",
        "model_url": "https://chat.deepseek.com/",
        "provider": "deepseek",
        "reason": "демонстрирует максимальную точность при генерации программного кода и структур JSON",
        "system_prompt": (
            "Ты — ведущий инженер по точному земледелию и агроаналитике данных (ГИС, NDVI, телеметрия техники). "
            "Выдавай ответ в строгом инженерном формате: валидный JSON-объект для ГИС-системы или "
            "документированный Python-код с обработкой пропусков и проверкой аномалий (в метрической UTM-проекции региона)."
        ),
    },
}


def line(char: str = "─", length: int = 72) -> str:
    return char * length


def load_env() -> dict:
    """Читает API-ключи из файла .env в корне проекта (сторонние библиотеки не нужны)."""
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw and not raw.startswith("#") and "=" in raw:
                k, v = raw.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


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
    return f"{cfg['system_prompt']}\n\n{context_note}"


def ask_gigachat(messages: list, env: dict) -> str:
    """Запрос к GigaChat API (требуется пакет: pip install gigachat)."""
    from gigachat import GigaChat

    with GigaChat(
        credentials=env["GIGACHAT_KEY"],
        scope="GIGACHAT_API_PERS",
        model=env.get("GIGACHAT_MODEL") or "GigaChat",
        verify_ssl_certs=False,
        timeout=90,
    ) as giga:
        response = giga.chat({"messages": messages, "temperature": 0.2, "top_p": 0.9})
        return response.choices[0].message.content


def ask_openai_compatible(messages: list, url: str, api_key: str, model: str) -> str:
    """Запрос к DeepSeek или Qwen на стандартной библиотеке Python (0 дополнительных установок)."""
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2, "top_p": 0.9}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def run_online_chat(provider: str, cfg: dict, system_prompt: str, env: dict) -> None:
    """Режим живого диалога с нейросетью прямо в консоли."""
    messages = [{"role": "system", "content": system_prompt}]
    provider_names = {
        "gigachat": "GigaChat API",
        "deepseek": "DeepSeek API",
        "qwen": "Qwen API",
    }

    print("\n" + line("═"))
    print(f"  ОНЛАЙН-ЧАТ АКТИВЕН  |  Подключение: {provider_names[provider]}")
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
        print("Отправляю запрос нейросети, подождите...")

        try:
            if provider == "gigachat":
                reply = ask_gigachat(messages, env)
            elif provider == "deepseek":
                reply = ask_openai_compatible(
                    messages, "https://api.deepseek.com/chat/completions", env["DEEPSEEK_KEY"], env.get("DEEPSEEK_MODEL") or "deepseek-reasoner")
            else:
                reply = ask_openai_compatible(
                    messages,
                    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
                    env["QWEN_KEY"],
                    env.get("QWEN_MODEL") or "qwen3-235b-a22b",
                )

            messages.append({"role": "assistant", "content": reply})

            print("\n" + line("─"))
            print(f"ОТВЕТ АГРО-АССИСТЕНТА ({cfg['title']}):")
            print(line("─"))
            print(reply)
            print(line("─"))
            print("Что делать дальше: можете задать уточняющий вопрос (контекст сохраняется)")
            print("или ввести 'выход'. Перед применением препаратов сверяйте дозировку на упаковке.")

        except ImportError:
            print("\n[!] Не установлена библиотека gigachat (выполните: pip install gigachat).")
            print("Переключаю вас в офлайн-режим генератора промптов...")
            run_offline_mode(cfg, system_prompt, first_question=user_text)
            break
        except (urllib.error.URLError, Exception) as err:
            print(f"\n[!] Не удалось получить ответ от API ({err}).")
            print("Совет: проверьте ключ в файле .env и интернет, либо используйте офлайн-режим.")
            messages.pop()
            run_offline_mode(cfg, system_prompt, first_question=user_text)
            break


def run_offline_mode(cfg: dict, system_prompt: str, first_question: str = "") -> None:
    """Офлайн-режим: собирает готовый умный промпт и подробно объясняет, как его применить."""
    out_file = ROOT / "results" / "result_prompt.txt"
    out_file.parent.mkdir(exist_ok=True)
    print("\n" + line("═"))
    print("  ОФЛАЙН-РЕЖИМ: ГЕНЕРАТОР УМНЫХ ПРОМПТОВ")
    print(line("═"))
    print("Программа преобразует ваш обычный вопрос в профессиональный промпт для нейросети.")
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
        out_file.write_text(smart_prompt, encoding="utf-8")

        print("\n" + line("─"))
        print("ГОТОВЫЙ «УМНЫЙ» ПРОМПТ:")
        print(line("─"))
        print(smart_prompt)
        print(line("─"))
        print("ЧТО ДЕЛАТЬ С ЭТИМ РЕЗУЛЬТАТОМ:")
        print(f"  1. Скопируйте текст выше (он также сохранён в файл: {out_file.name}).")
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

    cfg = PROFILES[level]
    system_prompt = build_system_prompt(cfg, region, season)

    print("\n" + line("─"))
    print("ИТОГ ПОДБОРА СИСТЕМЫ:")
    print(f"  • Выбранный уровень:    {cfg['title']}")
    print(f"  • Регион / зона:        {region if region else 'не указан (универсальные рекомендации РФ)'}")
    print(f"  • Сезон / месяц:        {season if season else 'не указан'}")
    print(f"  • Рекомендуемая модель: {cfg['model_label']}")
    print(f"  • Почему эта модель:    {cfg['reason']}")
    print(line("─"))

    key_map = {"gigachat": "GIGACHAT_KEY", "deepseek": "DEEPSEEK_KEY", "qwen": "QWEN_KEY"}
    provider = cfg["provider"]
    has_target_key = bool(env.get(key_map[provider]))
    has_giga_key = bool(env.get("GIGACHAT_KEY"))

    if has_target_key:
        print("\nШАГ 3. Выберите режим работы:")
        print(f"  [1] Запустить живой онлайн-чат с {cfg['model_label']}")
        print("  [2] Только сформировать умный промпт (офлайн, без отправки в сеть)")
        mode = input("Ваш выбор: ").strip() or "1"
        if mode == "1":
            run_online_chat(provider, cfg, system_prompt, env)
        else:
            run_offline_mode(cfg, system_prompt)

    elif has_giga_key:
        print(f"\nКлюч {key_map[provider]} не найден в .env, но доступен ключ GIGACHAT_KEY.")
        print("ШАГ 3. Выберите режим работы:")
        print("  [1] Запустить живой онлайн-чат через резервный GigaChat (с вашим умным промптом)")
        print(f"  [2] Сформировать умный промпт офлайн для вставки в {cfg['model_label']}")
        mode = input("Ваш выбор: ").strip() or "1"
        if mode == "1":
            run_online_chat("gigachat", cfg, system_prompt, env)
        else:
            run_offline_mode(cfg, system_prompt)

    else:
        print("\n[Инфо] API-ключи в файле .env не указаны — запускается офлайн-режим.")
        run_offline_mode(cfg, system_prompt)


if __name__ == "__main__":
    main()
