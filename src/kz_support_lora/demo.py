"""Демо: агентный цикл с инструментами-заглушками и выдуманным прайсом.

    uv run --extra demo python -m kz_support_lora.demo \\
        --model Qwen/Qwen3-4B-Instruct-2507 --adapter results/train/qwen4b_lora/adapter

Модель обучена выбирать следующий шаг, а не писать ответ клиенту после вызова:
текст после вызова инструмента — шаблон, а не речь модели.
"""

import argparse
import json
from datetime import date

from kz_support_lora.cards import OTHER, PERSONAL, REPLIES
from kz_support_lora.parsing import parse
from kz_support_lora.pricing import DOCUMENT_PRICES, PAGE_RATES, quote
from kz_support_lora.prompt import system_prompt
from kz_support_lora.tools import validate_call

SAMPLE_FILES = [f"{title} ({name})" for title, name in PERSONAL.values()] + [
    f"{title} ({name})" for title, name, *_ in OTHER
]


def price_table() -> str:
    pages = "\n".join(
        f"{a}↔{b}: {s} / {m} / {c} ₸ за страницу"
        for (a, b), (s, m, c) in PAGE_RATES.items()
    )
    docs = "\n".join(f"{code}: {price} ₸" for code, price in DOCUMENT_PRICES.items())
    return f"{pages}\n\n{docs}"


class Session:
    """Состояние одного клиента: файлы, последний расчёт, заказы, переписка."""

    def __init__(self, today: date | None = None):
        self.today = today or date.today()
        self.files: list[dict] = []
        self.last_quote = None
        self.orders: list[dict] = []
        self.history: list[dict] = []

    def add_file(self, label: str) -> str:
        title = label.split(" (")[0]
        self.files.append(
            {
                "name": f"file_{len(self.files) + 1}.pdf",
                "title": title,
                "lang": "ru",
                "pages": 2,
                "complexity": "simple",
            }
        )
        self.history += [
            {"role": "user", "content": f"[файл {self.files[-1]['name']}]"},
            {"role": "assistant", "content": REPLIES["got_file"][1]},
        ]
        return REPLIES["got_file"][1]

    def messages(self) -> list[dict]:
        system = system_prompt(self.today, self.files, self.last_quote, self.orders)
        return [{"role": "system", "content": system}, *self.history[-8:]]

    def run_tool(self, call: dict) -> str:
        """Заглушка инструмента: результат и шаблонный ответ клиенту."""
        name, args = call["name"], call["arguments"]
        draft = next((o for o in self.orders if o["status"] == "draft"), None)
        if name == "calculate_quote":
            self.last_quote = quote(args, self.today)
            total, ready = self.last_quote
            return REPLIES["quote"][1].format(total=total, ready=ready.isoformat())
        if name == "get_price_list":
            return price_table()
        if name == "create_order":
            self.orders.append(
                {
                    **{k: args[k] for k in ("title", "source_lang", "target_lang")},
                    "status": "draft",
                }
            )
            return REPLIES["created"][1]
        if name == "update_order":
            if draft is None:
                return "У вас нет черновика заказа для правки."
            draft.update({k: v for k, v in args.items() if k in draft})
            return f"Обновил заказ: {json.dumps(args, ensure_ascii=False)}"
        if name == "get_order_status":
            return (
                "\n".join(f"«{o['title']}»: {o['status']}" for o in self.orders)
                or "Заказов пока нет."
            )
        return f"Передал менеджеру (причина: {args['reason']})."

    def turn(self, text: str, generate) -> tuple[str, str]:
        """Сообщение клиента → (вызов инструмента или «нет вызова», ответ клиенту)."""
        self.history.append({"role": "user", "content": text})
        raw = generate(self.messages())["raw"]
        calls = parse(raw, "hermes")
        if not calls:
            self.history.append({"role": "assistant", "content": raw})
            return "нет вызова", raw
        call = calls[0]
        errors = (
            validate_call(call["name"], call["arguments"])
            if isinstance(call["arguments"], dict)
            else ["не JSON"]
        )
        shown = json.dumps(call, ensure_ascii=False)
        if len(calls) > 1 or errors:
            reply = "Не удалось выполнить: модель выдала невалидный вызов."
            self.history.append({"role": "assistant", "content": reply})
            return f"{shown}\nОШИБКА: {errors or 'несколько вызовов'}", reply
        reply = self.run_tool(call)
        self.history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_demo",
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(
                                call["arguments"], ensure_ascii=False
                            ),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_demo", "content": reply},
            {"role": "assistant", "content": reply},
        ]
        return shown, reply


def load_generator(model_name: str, adapter: str | None):
    import torch

    from kz_support_lora.infer import hf_generator

    if torch.cuda.is_available():
        return hf_generator(model_name, adapter, compact=True)
    import peft
    import transformers

    from kz_support_lora.infer import render_prompt

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16
    ).to(device)
    model = peft.PeftModel.from_pretrained(model, adapter).eval() if adapter else model

    def generate(messages: list[dict]) -> dict:
        inputs = render_prompt(
            tokenizer, messages, compact=True, return_tensors="pt"
        ).to(device)
        output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        return {
            "raw": tokenizer.decode(
                output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
        }

    return generate


def main() -> None:
    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter")
    args = parser.parse_args()
    generate = load_generator(args.model, args.adapter)

    def context(session: Session) -> dict:
        return {
            "files": [f["title"] for f in session.files],
            "last_quote": session.last_quote
            and [session.last_quote[0], session.last_quote[1].isoformat()],
            "orders": session.orders,
        }

    def send(text, chat, session):
        call, reply = session.turn(text, generate)
        chat = [
            *chat,
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply},
        ]
        return "", chat, call, context(session), session

    def attach(label, chat, session):
        reply = session.add_file(label)
        chat = [
            *chat,
            {"role": "user", "content": f"[файл: {label}]"},
            {"role": "assistant", "content": reply},
        ]
        return chat, context(session), session

    with gr.Blocks(title="kz-support-lora") as demo:
        gr.Markdown(
            "Бюро переводов: агент выбирает **следующий шаг** (вызов инструмента или текст). "
            "Инструменты — заглушки, прайс выдуманный. Ответ после вызова — шаблон, не речь модели."
        )
        session = gr.State(Session)
        with gr.Row():
            with gr.Column():
                chat = gr.Chatbot(type="messages", height=380)
                text = gr.Textbox(
                    label="Сообщение клиента",
                    placeholder="салем, дипломды агылшыншага аудару канша турады?",
                )
                with gr.Row():
                    file = gr.Dropdown(
                        SAMPLE_FILES, value=SAMPLE_FILES[0], label="Файл клиента"
                    )
                    attach_button = gr.Button("Прислать файл")
            with gr.Column():
                call = gr.Textbox(label="Выбор модели", lines=6)
                state = gr.JSON(label="Контекст клиента")
        text.submit(send, [text, chat, session], [text, chat, call, state, session])
        attach_button.click(attach, [file, chat, session], [chat, state, session])
    demo.launch()


if __name__ == "__main__":
    main()
