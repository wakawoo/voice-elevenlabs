import os
import logging
import tempfile
import httpx
from openai import OpenAI
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from telegram.constants import ParseMode

# ─────────────────────────────────────────
#  НАСТРОЙКИ — вставь свои ключи сюда
# ─────────────────────────────────────────
TELEGRAM_BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN",  "ВАШ_TELEGRAM_TOKEN")
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY",      "ВАШ_OPENAI_KEY")
ELEVENLABS_API_KEY  = os.getenv("ELEVENLABS_API_KEY",  "ВАШ_ELEVENLABS_KEY")
# ─────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

openai_client = OpenAI(api_key=OPENAI_API_KEY)

SYSTEM_PROMPT = """You are a smart assistant for creating notes. You will receive transcribed text from a voice message in Russian. Analyze the text and return a structured note in Markdown format using this exact structure:

*📝 Заголовок:* [краткий заголовок 3-7 слов]

*📚 Источник*
[откуда взята информация — если упомянуто, иначе оставь пустым]

*🔗 Как я могу это использовать*
[практическое применение — если упомянуто]

*⭕️ Основные мысли*
[главная суть идеи своими словами, структурированно]

*🔆 Расшифрованный текст целиком*
[полный расшифрованный текст без изменений]

Rules: do not invent information, only use what is in the text, be concise, strictly follow the structure above, add nothing before or after it."""


async def transcribe_with_elevenlabs(audio_path: str) -> str:
    """Отправляет аудиофайл в ElevenLabs Scribe и возвращает расшифрованный текст."""
    with open(audio_path, "rb") as audio_file:
        async with httpx.AsyncClient(timeout=60.0) as http:
            response = await http.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": ELEVENLABS_API_KEY},
                files={"audio": ("voice.ogg", audio_file, "audio/ogg")},
                data={
                    "model_id": "scribe_v1",
                    "language_code": "ru",
                },
            )
            response.raise_for_status()
            result = response.json()
            return result["text"]


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обрабатывает входящее голосовое сообщение."""
    chat_id = update.message.chat_id
    logger.info(f"Получено голосовое сообщение от chat_id={chat_id}")

    await update.message.reply_text("⏳ Обрабатываю голосовое сообщение...")

    tmp_path = None
    try:
        # Шаг 1 — скачать аудиофайл из Telegram
        voice = update.message.voice
        file = await context.bot.get_file(voice.file_id)

        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            tmp_path = tmp.name

        async with httpx.AsyncClient() as http:
            response = await http.get(file.file_path)
            response.raise_for_status()
            with open(tmp_path, "wb") as f:
                f.write(response.content)

        logger.info(f"Аудио скачано: {tmp_path}")

        # Шаг 2 — транскрибировать через ElevenLabs Scribe
        transcribed_text = await transcribe_with_elevenlabs(tmp_path)
        logger.info(f"Расшифровано: {transcribed_text[:100]}...")

        # Шаг 3 — структурировать заметку через GPT
        completion = openai_client.chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": transcribed_text},
            ],
        )

        structured_note = completion.choices[0].message.content
        logger.info("Заметка структурирована успешно")

        # Шаг 4 — отправить готовую заметку в Telegram
        await update.message.reply_text(
            structured_note,
            parse_mode=ParseMode.MARKDOWN,
        )

    except httpx.HTTPStatusError as e:
        logger.error(f"Ошибка ElevenLabs API: {e.response.status_code} — {e.response.text}")
        await update.message.reply_text(
            f"❌ Ошибка при расшифровке аудио (ElevenLabs): {e.response.status_code}\n\nПопробуй ещё раз."
        )
    except Exception as e:
        logger.error(f"Ошибка: {e}", exc_info=True)
        await update.message.reply_text(
            f"❌ Произошла ошибка: {e}\n\nПопробуй ещё раз."
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


async def handle_non_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Отвечает на не-голосовые сообщения."""
    await update.message.reply_text(
        "🎙️ Пожалуйста, отправь голосовое сообщение — я расшифрую его и создам структурированную заметку."
    )


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.ALL & ~filters.VOICE, handle_non_voice))

    logger.info("Бот запущен. Ожидаю голосовые сообщения...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
