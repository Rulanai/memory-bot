import asyncio
from datetime import datetime
import logging
import os
import re
import sqlite3
from dotenv import load_dotenv
import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"].strip()
GROQ_API_KEY = os.environ["GROQ_API_KEY"].strip()
PRIMARY_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

conn = sqlite3.connect("memory.db")
conn.execute("""
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.execute("""
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    fact TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

_cached_models: list[str] | None = None


def save_message(user_id: int, role: str, content: str) -> None:
    conn.execute(
        "INSERT INTO messages (user_id, role, content) VALUES (?, ?, ?)",
        (user_id, role, content),
    )
    conn.commit()


def get_recent_messages(user_id: int, limit: int = 8) -> list[dict[str, str]]:
    rows = conn.execute(
        """
        SELECT role, content FROM messages
        WHERE user_id = ? AND role IN ('user', 'assistant')
        ORDER BY id DESC LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    rows.reverse()
    return [{"role": r[0], "content": r[1]} for r in rows]


def add_fact(user_id: int, fact: str) -> str:
    cleaned = " ".join(fact.strip().split()).rstrip(".!?")
    lower = cleaned.lower()

    if re.search(r"\b(меня зовут|моё имя|мое имя|зови меня)\b", lower):
        conn.execute(
            """
            DELETE FROM facts
            WHERE user_id = ?
              AND (lower(fact) LIKE '%зовут%' OR lower(fact) LIKE '%имя%')
            """,
            (user_id,),
        )

    existing = conn.execute(
        "SELECT id FROM facts WHERE user_id = ? AND lower(fact) = ?",
        (user_id, lower),
    ).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO facts (user_id, fact) VALUES (?, ?)",
            (user_id, cleaned),
        )
    conn.commit()
    return cleaned


def extract_fact(text: str) -> str | None:
    t = text.strip()
    if "?" in t:
        return None

    patterns = [
        r"^(?:запомни|сохрани|запиши)(?:,?\s+что|\s+факт:?|\s+инфо:?)?\s+(.+)$",
        r"^(?:меня зовут|моё имя|мое имя|зови меня)\s+(.+)$",
        r"^(?:мой|моя|моё|мои)\s+.+$",
        r"^(?:я\s+(?:работаю|учусь|живу|люблю|предпочитаю|использую|занимаюсь))\s+.+$",
    ]
    for i, pat in enumerate(patterns):
        m = re.match(pat, t, flags=re.IGNORECASE)
        if not m:
            continue
        if i == 0:
            return m.group(1).strip()
        if i == 1:
            return f"Имя пользователя: {m.group(1).strip()}"
        return t
    return None


def list_facts(user_id: int) -> list[tuple[int, str]]:
    rows = conn.execute(
        "SELECT id, fact FROM facts WHERE user_id = ? ORDER BY id ASC",
        (user_id,),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def delete_fact_by_index(user_id: int, index_1based: int) -> str | None:
    facts = list_facts(user_id)
    if index_1based < 1 or index_1based > len(facts):
        return None
    fact_id, fact_text = facts[index_1based - 1]
    conn.execute("DELETE FROM facts WHERE id = ? AND user_id = ?", (fact_id, user_id))
    conn.commit()
    return fact_text


def delete_facts_by_text(user_id: int, query: str) -> list[str]:
    rows = list_facts(user_id)
    stop_words = {
        "удали", "удалить", "забудь", "сотри", "убери", "очисти",
        "хочу", "пожалуйста", "всё", "все", "факт", "факты", "проект",
        "проекты", "про", "из", "памяти", "данные", "инфу", "блять",
    }
    words = [
        w.lower()
        for w in re.findall(r"[а-яёa-z0-9]{2,}", query, flags=re.IGNORECASE)
        if w.lower() not in stop_words
    ]
    if not words:
        return []

    deleted: list[str] = []
    for fact_id, fact_text in rows:
        fl = fact_text.lower()
        if any(w in fl for w in words):
            conn.execute("DELETE FROM facts WHERE id = ? AND user_id = ?", (fact_id, user_id))
            deleted.append(fact_text)
    conn.commit()
    return deleted


def clear_facts(user_id: int) -> int:
    cur = conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
    conn.commit()
    return cur.rowcount


def search_facts(user_id: int, query: str, limit: int = 10) -> list[str]:
    rows = conn.execute(
        "SELECT fact FROM facts WHERE user_id = ? ORDER BY id DESC",
        (user_id,),
    ).fetchall()
    all_facts = [r[0] for r in rows]
    if not all_facts:
        return []

    words = {w.lower() for w in re.findall(r"[а-яёa-z0-9]{2,}", query, flags=re.IGNORECASE)}
    scored = []
    for fact in all_facts:
        f_words = {w.lower() for w in re.findall(r"[а-яёa-z0-9]{2,}", fact, flags=re.IGNORECASE)}
        score = len(words & f_words)
        scored.append((score, fact))

    scored.sort(key=lambda x: x[0], reverse=True)
    matched = [fact for score, fact in scored if score > 0]
    name_facts = [f for f in all_facts if "имя" in f.lower() or "зовут" in f.lower()]
    combined = list(dict.fromkeys(name_facts + matched + all_facts))
    return combined[:limit]


async def get_available_groq_models(client: httpx.AsyncClient, headers: dict[str, str]) -> list[str]:
    global _cached_models
    if _cached_models is not None:
        return _cached_models

    models: list[str] = []
    for m in (PRIMARY_MODEL, "llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        if m and m not in models:
            models.append(m)

    try:
        resp = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            for item in data:
                model_id = item.get("id")
                if not model_id or model_id in models:
                    continue
                lowered = model_id.lower()
                if any(skip in lowered for skip in ("whisper", "guard", "tts", "embed", "moderation")):
                    continue
                models.append(model_id)
    except Exception as exc:
        logger.warning("Failed to fetch Groq models list: %s", exc)

    _cached_models = models
    return models


async def ask_groq(user_id: int, user_text: str) -> str:
    facts = search_facts(user_id, user_text)
    facts_block = "\n".join(f"- {f}" for f in facts) if facts else "Фактов пока нет."
    history = get_recent_messages(user_id, limit=6)
    today_str = datetime.now().strftime("%d.%m.%Y")

    system_prompt = (
        f"Сегодняшняя дата: {today_str}. "
        "Ты персональный ассистент с долговременной памятью. Отвечай кратко и по делу на русском. "
        "Опирайся на сохранённые факты о пользователе и историю диалога. "
        "Никогда не придумывай служебные метки вроде 'Имя_неизвестно' или 'Факт'. "
        "Если факта нет в списке — честно скажи, что не знаешь. "
        "Для удаления записей используй только команды /facts, /del <номер> и /clear.\n"
        f"Сохранённые факты:\n{facts_block}"
    )

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    messages_payload = [{"role": "system", "content": system_prompt}, *history]
    if not messages_payload or messages_payload[-1].get("content") != user_text:
        messages_payload.append({"role": "user", "content": user_text})

    last_error = ""
    async with httpx.AsyncClient(timeout=30.0) as client:
        models_to_try = await get_available_groq_models(client, headers)
        for model_name in models_to_try:
            payload = {
                "model": model_name,
                "messages": messages_payload,
                "temperature": 0.2,
            }
            try:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code in (400, 404, 422):
                    detail = resp.text.strip().replace("\n", " ")[:180]
                    last_error = f"{resp.status_code} ({model_name}): {detail}"
                    logger.warning("Groq %s for model %s: %s", resp.status_code, model_name, detail)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                last_error = f"{model_name}: {exc}"
                logger.warning("Groq error on %s: %s", model_name, exc)

    if facts:
        return (
            "Не удалось получить ответ от Groq ("
            + (last_error or "ошибка запроса")
            + "), но по памяти помню:\n"
            + "\n".join(f"• {f}" for f in facts[:5])
        )
    return "Сервис модели сейчас недоступен, попробуй ещё раз чуть позже."


dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer("Привет!")


@dp.message(Command("facts"))
async def cmd_facts(message: Message) -> None:
    facts = list_facts(message.from_user.id)
    if not facts:
        await message.answer("Пока ничего не запомнил.")
        return
    lines = [f"{i}. {fact}" for i, (_, fact) in enumerate(facts, start=1)]
    await message.answer("Сохранённые сведения:\n" + "\n".join(lines))


@dp.message(Command("del"))
async def cmd_del(message: Message) -> None:
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip().isdigit():
        await message.answer("Используй: /del номер (например, /del 1)")
        return
    idx = int(parts[1].strip())
    removed = delete_fact_by_index(message.from_user.id, idx)
    if not removed:
        await message.answer("Факта с таким номером нет. Посмотри список через /facts.")
        return
    await message.answer(f"Удалил: {removed}")


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    count = clear_facts(message.from_user.id)
    await message.answer(f"Очистил память (удалено записей: {count}).")


@dp.message(F.text)
async def handle_text(message: Message) -> None:
    user_id = message.from_user.id
    text = message.text.strip()
    lower = text.lower()

    if any(word in lower for word in ("удали", "забудь", "сотри", "очисти память")):
        if any(w in lower for w in ("всё", "все", "память")):
            count = clear_facts(user_id)
            reply = f"Очистил память (удалено записей: {count})."
        else:
            removed = delete_facts_by_text(user_id, text)
            if removed:
                reply = "Удалил:\n" + "\n".join(f"• {f}" for f in removed)
            else:
                reply = "Не нашёл подходящих записей для удаления. Посмотри список через /facts или удали всё через /clear."
    else:
        extracted = extract_fact(text)
        if extracted:
            saved = add_fact(user_id, extracted)
            reply = f"Запомнил: {saved}"
        else:
            reply = await ask_groq(user_id, text)

    save_message(user_id, "user", text)
    save_message(user_id, "assistant", reply)
    await message.answer(reply)


async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())