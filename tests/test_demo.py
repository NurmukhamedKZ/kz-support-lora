from datetime import date

from kz_support_lora.demo import Session


def fake(*answers):
    queue = iter(answers)
    return lambda messages: {"raw": next(queue)}


def test_quote_then_order_then_update():
    session = Session(today=date(2026, 12, 4))
    session.add_file("диплом (diplom)")
    quote = (
        '<tool_call>{"name": "calculate_quote", "arguments": {"items": [{"kind": "document", '
        '"document": "diploma", "count": 1, "source_lang": "kk", "target_lang": "en"}]}}</tool_call>'
    )
    call, reply = session.turn("канша турады", fake(quote))
    assert "calculate_quote" in call and "4500" in reply
    assert session.last_quote[0] == 4500

    order = (
        '<tool_call>{"name": "create_order", "arguments": {"title": "Диплом", "source_lang": "kk", '
        '"target_lang": "en", "file_indexes": [1], "brief": ""}}</tool_call>'
    )
    session.turn("оформляйте", fake(order))
    assert session.orders[0]["status"] == "draft"

    update = '<tool_call>{"name": "update_order", "arguments": {"target_lang": "ru"}}</tool_call>'
    session.turn("на русский", fake(update))
    assert session.orders[0]["target_lang"] == "ru"
    # модель видит предыдущие вызовы и их результаты
    assert any(m.get("tool_calls") for m in session.messages())


def test_text_answer_and_invalid_call():
    session = Session(today=date(2026, 12, 4))
    call, reply = session.turn("салем", fake("Здравствуйте! Что перевести?"))
    assert call == "нет вызова" and reply.startswith("Здравств")

    bad = (
        '<tool_call>{"name": "get_price_list", "arguments": {"items": []}}</tool_call>'
    )
    call, reply = session.turn("прайс", fake(bad))
    assert "ОШИБКА" in call and "невалидный" in reply
    assert session.orders == []
