#!/usr/bin/env python
# coding: utf-8
"""
ЧАТ-БОТ ДЛЯ ПРОДАЖИ ОБУВИ
"""

import random
import nltk
import re
import logging
import os
import tempfile
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.request import HTTPXRequest

# Удаляем настройки прокси
for env in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(env, None)
os.environ['NO_PROXY'] = '*'

# ===================== РАСПОЗНАВАНИЕ ГОЛОСА =====================
VOICE_AVAILABLE = False
try:
    import speech_recognition as sr
    from gtts import gTTS
    import io
    VOICE_AVAILABLE = True
    print("✅ Голосовые функции загружены")
except ImportError as e:
    print(f"⚠️ Голосовые функции не доступны: {e}")
    print("   Установите: pip install SpeechRecognition gTTS")

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# ===================== ТОВАРЫ =====================
SHOES = {
    'sneakers': {
        'name': 'Кроссовки Air Max',
        'price': 5990,
        'description': 'Лёгкие, дышащие, с отличной амортизацией',
    },
    'boots': {
        'name': 'Ботинки Timberland',
        'price': 8990,
        'description': 'Водонепроницаемые, на толстой подошве',
    },
    'heels': {
        'name': 'Туфли на каблуке',
        'price': 4490,
        'description': 'Натуральная кожа, устойчивый каблук 7 см',
    }
}

# ===================== ДАТАСЕТ СВОБОДНЫХ ОТВЕТОВ =====================
FREE_RESPONSES = {
    'привет': ['👋 Привет! Как дела?', 'Здравствуйте! Чем могу помочь?', 'Привет! Давайте поболтаем!'],
    'как дела': ['Отлично! А у вас?', 'Хорошо! Что нового?', 'Нормально. Расскажите о себе!'],
    'как жизнь': ['Жизнь прекрасна! А у вас?', 'Неплохо. Как ваши дела?'],
    'погода': ['За окном солнечно — самое время для новых кроссовок! ☀️', 'Погода отличная для прогулки!'],
    'спасибо': ['Пожалуйста! Обращайтесь!', 'Всегда рад помочь!'],
    'пока': ['👋 До свидания! Хорошего дня!', 'Пока! Заходите ещё!'],
    'давай поговорим': ['Давайте! О чём поговорим?', 'С удовольствием! Расскажите что-нибудь!'],
    'кто ты': ['Я Шурик — бот-консультант магазина обуви!', 'Я виртуальный помощник по выбору обуви'],
    'скидки': ['На кроссовки сейчас скидка 1000₽!', 'Спросите "акции" для подробностей!'],
    'акции': ['⭐ Кроссовки Air Max — 4990₽ вместо 5990₽!', '🔥 Ботинки + бесплатная доставка!'],
}

FALLBACK_RESPONSES = [
    'Интересно! Я больше разбираюсь в обуви. Хотите посмотреть каталог?',
    'Не совсем понял. Напишите "каталог" чтобы посмотреть обувь.',
    'Я ещё учусь. Что вас интересует: кроссовки, ботинки или туфли?'
]

# ===================== НАСТРОЙКИ ИНТЕНТОВ =====================
BOT_CONFIG = {
    'intents': {
        'hello': {
            'examples': ['привет', 'добрый день', 'здравствуй', 'хай', 'здравствуйте'],
            'responses': FREE_RESPONSES['привет']
        },
        'bye': {
            'examples': ['пока', 'до свидания', 'всего хорошего', 'увидимся'],
            'responses': FREE_RESPONSES['пока']
        },
        'name': {
            'examples': ['как тебя зовут', 'ты кто', 'кто ты', 'представься'],
            'responses': FREE_RESPONSES['кто ты']
        },
        'show_shoes': {
            'examples': ['каталог', 'что есть', 'покажи товары', 'ассортимент', 'обувь'],
            'responses': [f'''📋 Наш ассортимент:

1️⃣ {SHOES['sneakers']['name']} — {SHOES['sneakers']['price']}₽
2️⃣ {SHOES['boots']['name']} — {SHOES['boots']['price']}₽
3️⃣ {SHOES['heels']['name']} — {SHOES['heels']['price']}₽

Напишите название товара!'''],
            'theme_gen': 'shopping'
        },
        'sneakers': {
            'examples': ['кроссовки', 'air max', 'спортивные', '1'],
            'responses': [f"🏃 {SHOES['sneakers']['name']}\n💰 {SHOES['sneakers']['price']}₽\n{SHOES['sneakers']['description']}\n\nХотите заказать? (да/нет)"],
            'theme_app': ['shopping', '*']
        },
        'boots': {
            'examples': ['ботинки', 'timberland', 'зимние', '2'],
            'responses': [f"🥾 {SHOES['boots']['name']}\n💰 {SHOES['boots']['price']}₽\n{SHOES['boots']['description']}\n\nХотите заказать? (да/нет)"],
            'theme_app': ['shopping', '*']
        },
        'heels': {
            'examples': ['туфли', 'каблук', 'классические', '3'],
            'responses': [f"👠 {SHOES['heels']['name']}\n💰 {SHOES['heels']['price']}₽\n{SHOES['heels']['description']}\n\nХотите заказать? (да/нет)"],
            'theme_app': ['shopping', '*']
        },
        'buy_yes': {
            'examples': ['да', 'хочу', 'куплю', 'закажи', 'давай'],
            'responses': ['🎉 Отлично! Напишите номер телефона, менеджер свяжется с вами.'],
            'theme_app': ['shopping']
        },
        'buy_no': {
            'examples': ['нет', 'не надо', 'отказ', 'передумал'],
            'responses': ['👍 Хорошо. Если передумаете, спросите "каталог"'],
            'theme_app': ['shopping']
        }
    },
    'failure_phrases': FALLBACK_RESPONSES
}

# ===================== ML МОДЕЛЬ =====================
print("📚 Загрузка ML модели...")

X_text = []
y = []

for intent, intent_data in BOT_CONFIG['intents'].items():
    for example in intent_data['examples']:
        X_text.append(example)
        y.append(intent)

vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 3))
X = vectorizer.fit_transform(X_text)
clf = LinearSVC()
clf.fit(X, y)

print(f"✅ ML модель обучена на {len(X_text)} примерах")

# ===================== ФУНКЦИИ =====================
def clear_phrase(phrase):
    phrase = phrase.lower().strip()
    phrase = re.sub(r'[^а-яёa-z0-9\s]', '', phrase)
    phrase = re.sub(r'\s+', ' ', phrase)
    return phrase.strip()

def get_free_response(text):
    text_clean = clear_phrase(text)
    for key, responses in FREE_RESPONSES.items():
        if key in text_clean:
            return random.choice(responses)
    return None

def classify_intent_by_ml(replica):
    replica = clear_phrase(replica)
    if not replica:
        return None
    try:
        return clf.predict(vectorizer.transform([replica]))[0]
    except:
        return None

# ===================== ПАМЯТЬ ПОЛЬЗОВАТЕЛЕЙ =====================
user_sessions = {}

def should_show_advert(user_id):
    if user_id not in user_sessions:
        user_sessions[user_id] = {'counter': 0, 'hist_theme': []}
    user_sessions[user_id]['counter'] += 1
    if user_sessions[user_id]['counter'] % 6 == 0:
        return True
    return False

def get_advert():
    adverts = [
        f"⭐ АКЦИЯ! {SHOES['sneakers']['name']} — всего 4990₽!",
        f"👟 {SHOES['boots']['name']} — отличный выбор для осени!",
        f"✨ {SHOES['heels']['name']} — идеально для офиса!",
    ]
    return random.choice(adverts)

def get_bot_response(replica, user_id):
    replica_lower = replica.lower().strip()
    
    if user_id not in user_sessions:
        user_sessions[user_id] = {'counter': 0, 'hist_theme': []}
    
    if should_show_advert(user_id):
        return get_advert()
    
    free_answer = get_free_response(replica_lower)
    if free_answer:
        return free_answer
    
    intent = classify_intent_by_ml(replica_lower)
    if intent and intent in BOT_CONFIG['intents']:
        responses = BOT_CONFIG['intents'][intent].get('responses', [])
        if responses:
            return random.choice(responses)
    
    return random.choice(BOT_CONFIG['failure_phrases'])

# ===================== ГОЛОСОВЫЕ ФУНКЦИИ =====================
def speech_to_text(audio_bytes):
    """Распознавание голоса через Google Speech Recognition"""
    if not VOICE_AVAILABLE:
        return None
    
    try:
        # Сохраняем во временный файл
        with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp:
            tmp.write(audio_bytes)
            ogg_file = tmp.name
        
        # Используем speech_recognition
        recognizer = sr.Recognizer()
        
        # Пытаемся прочитать OGG через AudioFile
        with sr.AudioFile(ogg_file) as source:
            audio = recognizer.record(source)
        
        # Распознаём русскую речь
        text = recognizer.recognize_google(audio, language='ru-RU')
        
        # Удаляем временный файл
        os.unlink(ogg_file)
        return text
    
    except sr.UnknownValueError:
        logger.error("Голос не распознан")
        return None
    except sr.RequestError as e:
        logger.error(f"Ошибка подключения к Google: {e}")
        return None
    except Exception as e:
        logger.error(f"Ошибка распознавания: {e}")
        return None

def text_to_speech(text):
    """Преобразование текста в голос"""
    if not VOICE_AVAILABLE:
        return None
    try:
        tts = gTTS(text=text, lang='ru')
        audio_bytes = io.BytesIO()
        tts.write_to_fp(audio_bytes)
        audio_bytes.seek(0)
        return audio_bytes
    except Exception as e:
        logger.error(f"Ошибка синтеза речи: {e}")
        return None

# ===================== TELEGRAM БОТ =====================
TOKEN = "8681847534:AAH2RlOno4of6gtIOiWkSwR7eGyb38JSyTY"

# Прокси для VPN (socks5)
request = HTTPXRequest(
    proxy='socks5://127.0.0.1:10808',
    connect_timeout=60.0,
    read_timeout=60.0
)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_sessions[user_id] = {'counter': 0, 'hist_theme': []}
    keyboard = [['📋 Каталог', '👟 Кроссовки'], ['🥾 Ботинки', '👠 Туфли']]
    reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
    
    await update.message.reply_text(
        "👋 Добро пожаловать в ShoeMaster!\n\n"
        "📋 Каталог — посмотреть товары\n"
        "👟 Кроссовки, 🥾 Ботинки, 👠 Туфли — подробнее\n\n"
        "🎤 Отправьте голосовое сообщение — я распознаю речь и отвечу!\n\n"
        "❓ Спросите меня о погоде или просто поздоровайтесь!",
        reply_markup=reply_markup
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📋 Команды:\n"
        "/start — начать заново\n"
        "/help — эта справка\n"
        "/catalog — показать каталог\n\n"
        "🎤 Или просто отправьте голосовое сообщение!"
    )

async def catalog_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = f"📋 {SHOES['sneakers']['name']} — {SHOES['sneakers']['price']}₽\n🥾 {SHOES['boots']['name']} — {SHOES['boots']['price']}₽\n👠 {SHOES['heels']['name']} — {SHOES['heels']['price']}₽"
    await update.message.reply_text(text)

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка голосовых сообщений"""
    if not VOICE_AVAILABLE:
        await update.message.reply_text("🎤 Голосовые функции не установлены. Напишите текстом.")
        return
    
    user_id = update.effective_user.id
    
    # Уведомляем о начале обработки
    await update.message.reply_text("🎤 Распознаю голос...")
    
    try:
        # Скачиваем голосовое сообщение
        voice_file = await update.message.voice.get_file()
        audio_bytes = await voice_file.download_as_bytearray()
        
        # Распознаём текст
        recognized_text = speech_to_text(audio_bytes)
        
        if recognized_text:
            # Показываем распознанный текст
            await update.message.reply_text(f"🎤 Вы сказали: *{recognized_text}*", parse_mode='Markdown')
            
            # Получаем ответ бота
            answer = get_bot_response(recognized_text, user_id)
            
            # Отправляем текстовый ответ
            await update.message.reply_text(f"🤖 {answer}")
            
            # Пробуем отправить голосовой ответ
            audio_response = text_to_speech(answer)
            if audio_response:
                await update.message.reply_voice(voice=audio_response)
        else:
            await update.message.reply_text("🎤 Не удалось распознать речь. Попробуйте говорить чётче или напишите текстом.")
    
    except Exception as e:
        logger.error(f"Ошибка обработки голоса: {e}")
        await update.message.reply_text("🎤 Ошибка при обработке голоса. Попробуйте ещё раз или напишите текстом.")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    user_id = update.effective_user.id
    
    if text == "📋 Каталог":
        answer = get_bot_response("каталог", user_id)
    elif text == "👟 Кроссовки":
        answer = get_bot_response("кроссовки", user_id)
    elif text == "🥾 Ботинки":
        answer = get_bot_response("ботинки", user_id)
    elif text == "👠 Туфли":
        answer = get_bot_response("туфли", user_id)
    else:
        answer = get_bot_response(text, user_id)
    
    await update.message.reply_text(f"🤖 {answer}")

def main():
    print("=" * 50)
    print("🤖 БОТ ДЛЯ ПРОДАЖИ ОБУВИ")
    print(f"Голосовые функции: {'✅ ДОСТУПНЫ' if VOICE_AVAILABLE else '❌ НЕ ДОСТУПНЫ'}")
    print("=" * 50)
    
    app = Application.builder().token(TOKEN).request(request).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("catalog", catalog_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    
    print("🚀 Бот запущен!")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
