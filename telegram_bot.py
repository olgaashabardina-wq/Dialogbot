import os
import logging
from collections import defaultdict, deque
from typing import Deque, Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message

from pinecone_manager import PineconeManager


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Не найден TELEGRAM_BOT_TOKEN в .env")

if not OPENAI_API_KEY:
    raise ValueError("Не найден OPENAI_API_KEY в .env")


def build_openai_client() -> OpenAI:
    client_kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        client_kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**client_kwargs)


bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()
memory_manager = PineconeManager()
openai_client = build_openai_client()

# Храним последние сообщения в оперативной памяти процесса.
# Это помогает не терять тему разговора.
chat_history: Dict[str, Deque[dict]] = defaultdict(lambda: deque(maxlen=8))


def safe_user_name(message: Message) -> str:
    user = message.from_user
    if not user:
        return "Unknown User"

    first_name = user.first_name or ""
    last_name = user.last_name or ""
    username = f"@{user.username}" if user.username else ""

    full_name = f"{first_name} {last_name}".strip()

    if full_name:
        return full_name
    if username:
        return username
    return f"user_{user.id}"


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def is_memory_question(text: str) -> bool:
    text = normalize_text(text)

    triggers = [
        "что ты помнишь обо мне",
        "что ты обо мне помнишь",
        "что ты знаешь обо мне",
        "что ты помнишь",
        "напомни что ты обо мне помнишь",
        "напомни, что ты обо мне помнишь",
        "что ты обо мне знаешь",
        "что ты знаешь про меня",
        "что ты помнишь про меня",
    ]
    return any(trigger in text for trigger in triggers)


def should_store_message(text: str) -> bool:
    """
    Сохраняем только осмысленные пользовательские сообщения.
    Не сохраняем команды, пустые строки, шум и служебные вопросы о памяти.
    """
    if not text or not text.strip():
        return False

    cleaned = normalize_text(text)

    if cleaned.startswith("/"):
        return False

    if is_memory_question(cleaned):
        return False

    # Слишком короткие и малоинформативные сообщения — не сохраняем
    skip_phrases = {
        "да",
        "нет",
        "ок",
        "хорошо",
        "понятно",
        "спасибо",
        "благодарю",
        "привет",
        "здравствуйте",
        "добрый день",
        "доброе утро",
        "добрый вечер",
    }

    if cleaned in skip_phrases:
        return False

    if len(cleaned) < 4:
        return False

    return True


def build_context_block(memories: List[dict]) -> str:
    if not memories:
        return "Релевантная память не найдена."

    lines = []
    for i, item in enumerate(memories, start=1):
        text = item.get("metadata", {}).get("text", "").strip()
        score = item.get("score", 0.0)
        if text:
            lines.append(f"{i}. {text} (score={score:.3f})")

    return "\n".join(lines) if lines else "Релевантная память не найдена."


def add_to_chat_history(chat_id: str, role: str, text: str) -> None:
    if not text or not text.strip():
        return
    chat_history[chat_id].append(
        {
            "role": role,
            "content": text.strip()
        }
    )


def get_recent_chat_context(chat_id: str, limit: int = 6) -> str:
    history = list(chat_history[chat_id])[-limit:]
    if not history:
        return "Предыдущих сообщений в текущем чате нет."

    lines = []
    for item in history:
        role_label = "Пользователь" if item["role"] == "user" else "Бот"
        lines.append(f"{role_label}: {item['content']}")
    return "\n".join(lines)


def get_user_memories_for_summary(user_id: str, limit: int = 10) -> List[str]:
    return memory_manager.get_user_profile_facts(user_id=user_id, top_k=limit)
    """
    Для вопроса 'что ты обо мне помнишь?' делаем специальный запрос
    по профилю пользователя, а не по текущему тексту вопроса.
    """
    memories = memory_manager.get_context(
        query_text="имя пользователя, интересы, предпочтения, желания, факты о пользователе, цели, мечты, планы",
        user_id=user_id,
        top_k=limit,
        min_score=0.0,
    )

    facts = []
    seen = set()

    for item in memories:
        text = item.get("metadata", {}).get("text", "").strip()
        if not text:
            continue

        normalized = normalize_text(text)
        if normalized in seen:
            continue

        seen.add(normalized)
        facts.append(text)

    return facts


def generate_memory_summary_answer(user_name: str, user_id: str, chat_id: str, user_message: str) -> str:
    memory_facts = get_user_memories_for_summary(user_id=user_id, limit=10)
    recent_dialogue = get_recent_chat_context(chat_id=chat_id, limit=6)

    if memory_facts:
        memory_block = "\n".join([f"- {fact}" for fact in memory_facts])
    else:
        memory_block = "Пока в памяти нет надежно сохраненных фактов о пользователе."

    system_prompt = (
        "Ты аккуратный Telegram-ассистент с памятью. "
        "Пользователь спрашивает, что ты о нем помнишь. "
        "Отвечай только на основе переданных фактов памяти. "
        "Ничего не выдумывай. "
        "Не говори, что ты помнишь то, чего нет в списке фактов. "
        "Если фактов мало, честно скажи об этом. "
        "Ответ должен быть естественным, кратким и конкретным."
    )

    user_prompt = (
        f"Имя пользователя: {user_name}\n"
        f"ID пользователя: {user_id}\n\n"
        f"Последние сообщения в чате:\n{recent_dialogue}\n\n"
        f"Факты из памяти:\n{memory_block}\n\n"
        f"Текущий вопрос пользователя:\n{user_message}"
    )

    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )

    return response.choices[0].message.content.strip()


def generate_regular_answer(user_name: str, user_id: str, chat_id: str, user_message: str) -> str:
    memories = memory_manager.get_context(
        query_text=user_message,
        user_id=user_id,
        top_k=5,
        min_score=0.2,
    )

    memory_context = build_context_block(memories)
    recent_dialogue = get_recent_chat_context(chat_id=chat_id, limit=6)

    system_prompt = (
        "Ты полезный и аккуратный Telegram-ассистент. "
        "Отвечай строго по текущей теме диалога. "
        "Сначала опирайся на последнее сообщение пользователя и ближайший контекст чата. "
        "Память пользователя используй только как дополнительный фон, если она действительно релевантна. "
        "Не меняй тему без причины. "
        "Не задавай повторно вопрос, если пользователь уже уточнил запрос. "
        "Если пользователь просит конкретные места, названия, варианты или примеры — дай их сразу, а не уходи в общие рассуждения. "
        "Не придумывай факты. "
        "Не используй слова вроде 'снова' или 'как и раньше', если это явно не следует из диалога."
    )

    user_prompt = (
        f"Имя пользователя: {user_name}\n"
        f"ID пользователя: {user_id}\n\n"
        f"Последние сообщения текущего чата:\n{recent_dialogue}\n\n"
        f"Релевантная память пользователя:\n{memory_context}\n\n"
        f"Текущее сообщение пользователя:\n{user_message}"
    )

    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )

    return response.choices[0].message.content.strip()


def generate_answer(user_name: str, user_id: str, chat_id: str, user_message: str) -> str:
    if is_memory_question(user_message):
        return generate_memory_summary_answer(
            user_name=user_name,
            user_id=user_id,
            chat_id=chat_id,
            user_message=user_message,
        )

    return generate_regular_answer(
        user_name=user_name,
        user_id=user_id,
        chat_id=chat_id,
        user_message=user_message,
    )


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    user_name = safe_user_name(message)
    chat_id = str(message.chat.id)

    welcome_text = (
        f"Привет, {user_name}! Я бот с памятью на Pinecone.\n"
        f"Могу поддерживать диалог и запоминать важные факты о тебе."
    )

    add_to_chat_history(chat_id, "assistant", welcome_text)
    await message.answer(welcome_text)


@dp.message(F.text)
async def text_handler(message: Message) -> None:
    if not message.text or not message.text.strip():
        return

    if message.text.startswith("/"):
        return

    user = message.from_user
    user_id = str(user.id) if user else "unknown_user"
    chat_id = str(message.chat.id)
    user_name = safe_user_name(message)
    user_text = message.text.strip()

    # Сначала добавляем пользовательское сообщение в живой контекст чата
    add_to_chat_history(chat_id, "user", user_text)

    # Затем решаем, нужно ли это сообщение сохранять в долгую память
    if should_store_message(user_text):
        try:
            save_result = memory_manager.save_memory(
                text=user_text,
                user_id=user_id,
                metadata={
                    "telegram_user_name": user_name,
                    "telegram_username": user.username if user and user.username else "",
                    "source": "telegram",
                    "role": "user",
                    "chat_id": chat_id,
                }
            )
            logger.info("Memory action: %s", save_result)
        except Exception as e:
            logger.exception("Ошибка при сохранении памяти: %s", e)
    else:
        logger.info("Сообщение не сохранено в память: %s", user_text)

    try:
        answer = generate_answer(
            user_name=user_name,
            user_id=user_id,
            chat_id=chat_id,
            user_message=user_text,
        )
    except Exception as e:
        logger.exception("Ошибка при генерации ответа: %s", e)
        answer = "Извините, у меня возникла ошибка при обработке сообщения."

    # Сохраняем ответ только в оперативную историю чата, но не в Pinecone
    add_to_chat_history(chat_id, "assistant", answer)

    await message.answer(answer)


async def main() -> None:
    logger.info("Бот запущен...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())