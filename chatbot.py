"""
Telegram chatbot main entry.
"""

import configparser
import logging
import time

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from ChatGPT_HKBU import ChatGPT
from conversation_context import ConversationContextStore
from db_manager import db
from prompts import build_help_message, build_start_message
from recommendation_service import build_recommendation_request
from retriever import CarRetriever


gpt = None
retriever = None
chat_memory = ConversationContextStore()


def main():
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    logging.info("INIT: loading config.ini")
    config = configparser.ConfigParser()
    config.read("config.ini")

    global gpt, retriever
    gpt = ChatGPT(config)
    retriever = CarRetriever()

    # Create request_logs table if possible (safe no-op when DB not ready).
    db.ensure_request_logs_table()

    logging.info("INIT: starting Telegram application")
    app = ApplicationBuilder().token(config["TELEGRAM"]["ACCESS_TOKEN"]).build()

    app.add_handler(CommandHandler("start", start_handler))
    app.add_handler(CommandHandler("help", help_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, message_handler))

    logging.info("INIT: bot ready")
    app.run_polling()


def _resolve_username(update: Update) -> str:
    user = update.effective_user
    if not user:
        return "unknown"
    return user.username or user.first_name or "unknown"


def _resolve_user_context(update: Update):
    user_id = update.effective_user.id if update.effective_user else None
    chat_id = update.effective_chat.id if update.effective_chat else None
    username = _resolve_username(update)
    return user_id, chat_id, username


def _safe_log_to_db(**kwargs):
    try:
        db.log_request(**kwargs)
    except Exception:
        logging.exception("LOG: failed to write request log")


def _log_interaction(
    update: Update,
    request_type: str,
    user_message: str,
    bot_reply: str,
    start_time: float,
    status: str = "success",
    error_msg: str = None,
):
    user_id, chat_id, username = _resolve_user_context(update)
    response_time_ms = int((time.perf_counter() - start_time) * 1000)

    _safe_log_to_db(
        user_id=user_id,
        chat_id=chat_id,
        username=username,
        request_type=request_type,
        user_message=user_message,
        llm_response=bot_reply,
        response_time_ms=response_time_ms,
        status=status,
        error_msg=error_msg,
    )


async def _handle_internal_error(update: Update, user_message: str, start_time: float, exc: Exception):
    fallback_reply = "Sorry, something went wrong. Please try again in a moment."
    logging.exception("BOT: internal failure")

    if update.message:
        await update.message.reply_text(fallback_reply)

    _log_interaction(
        update=update,
        request_type="error",
        user_message=user_message,
        bot_reply=fallback_reply,
        start_time=start_time,
        status="error",
        error_msg=str(exc)[:1000],
    )


async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    start_time = time.perf_counter()
    user_message = "/start"

    try:
        reply_text = build_start_message()
        await update.message.reply_text(reply_text)
        _log_interaction(update, "start", user_message, reply_text, start_time)
    except Exception as exc:
        await _handle_internal_error(update, user_message, start_time, exc)


async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    start_time = time.perf_counter()
    user_message = "/help"

    try:
        reply_text = build_help_message()
        await update.message.reply_text(reply_text)
        _log_interaction(update, "help", user_message, reply_text, start_time)
    except Exception as exc:
        await _handle_internal_error(update, user_message, start_time, exc)


async def message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return

    user_message = update.message.text.strip()
    start_time = time.perf_counter()

    try:
        chat_id = update.effective_chat.id if update.effective_chat else None
        context_snapshot = chat_memory.get(chat_id)
        logging.info(
            "CTX: before processing chat_id=%s has_context=%s last_primary_model=%s",
            chat_id,
            bool(context_snapshot),
            getattr(context_snapshot, "last_primary_model", None),
        )

        route = build_recommendation_request(user_message, retriever, chat_context=context_snapshot)
        request_type = route["request_type"]
        resolved_query = route.get("resolved_query") or route.get("resolved_message") or user_message

        logging.info("UPDATE: user=%s request_type=%s", _resolve_username(update), request_type)
        logging.info("RAG: raw_user_message=%s", user_message)
        logging.info("RAG: resolved_query=%s", resolved_query)
        if route.get("used_context"):
            logging.info("UPDATE: follow-up resolved with conversation context.")

        if not route.get("llm_needed"):
            reply_text = route.get("reply_text", "")
            await update.message.reply_text(reply_text)
            _log_interaction(update, request_type, user_message, reply_text, start_time)

            if request_type == "rag_query" and route.get("context_update"):
                chat_memory.update(chat_id, route.get("context_update"))
                context_after = chat_memory.get(chat_id)
                logging.info(
                    "CTX: after update chat_id=%s last_primary_model=%s",
                    chat_id,
                    getattr(context_after, "last_primary_model", None),
                )
            return

        loading_message = await update.message.reply_text("Thinking...")
        prompt = route.get("prompt", user_message)
        llm_response = gpt.submit(prompt)

        if not llm_response or llm_response.startswith("Error:"):
            raise RuntimeError(llm_response or "Empty response from LLM")

        final_reply = llm_response
        if request_type == "rag_query" and route.get("context_update"):
            chat_memory.update(chat_id, route.get("context_update"))
            context_after = chat_memory.get(chat_id)
            logging.info(
                "CTX: after update chat_id=%s last_primary_model=%s",
                chat_id,
                getattr(context_after, "last_primary_model", None),
            )

        await loading_message.edit_text(final_reply)
        _log_interaction(update, request_type, user_message, final_reply, start_time)
    except Exception as exc:
        await _handle_internal_error(update, user_message, start_time, exc)


if __name__ == "__main__":
    main()
