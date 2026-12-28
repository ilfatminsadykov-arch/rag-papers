"""Тесты вызова OpenAI API. Сеть не используется: ответ сервера подменён, деньги не тратятся."""
import pytest
import requests

import llm

KEY = "sk-test-secret"


class Resp:
    def __init__(self, code, body):
        self.status_code, self.body = code, body

    def json(self):
        return self.body


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)


def test_request_answer_and_cost(monkeypatch, key):
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, body=json, headers=headers)
        return Resp(200, {"output": [{"type": "reasoning"}, {"type": "message", "content": [
            {"type": "output_text", "text": "Свет мешает сну [1]."}]}],
            "usage": {"input_tokens": 1445, "output_tokens": 175}})
    monkeypatch.setattr(llm.requests, "post", post)
    answer, stats = llm.generate_openai("light and sleep", ["text A", "text B"], "gpt-6-luna")
    assert answer == "Свет мешает сну [1]."
    assert stats["cost_usd"] == pytest.approx(0.000232)
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert sent["body"]["reasoning"] == {"effort": "none"}               # платные рассуждения выключены
    assert sent["body"]["instructions"] == llm.SYSTEM                    # промпт тот же, что у Qwen
    assert "[1] text A" in sent["body"]["input"] and "[2] text B" in sent["body"]["input"]


@pytest.mark.parametrize("code, text", [(401, "ключ"), (403, "страны"), (429, "деньги"), (500, "не выполнен")])
def test_errors_are_readable(monkeypatch, key, code, text):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: Resp(code, {"error": {"message": KEY, "code": None}}))
    with pytest.raises(llm.LLMError) as e:
        llm.generate_openai("q", ["t"])
    assert text in str(e.value) and KEY not in str(e.value)


def test_no_key_and_no_network(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match=".env"):
        llm.generate_openai("q", ["t"])
    monkeypatch.setenv("OPENAI_API_KEY", KEY)

    def post(*a, **k):
        raise requests.exceptions.ConnectionError
    monkeypatch.setattr(llm.requests, "post", post)
    with pytest.raises(llm.LLMError, match="Нет связи"):
        llm.generate_openai("q", ["t"])


@pytest.mark.parametrize("exc, text", [(requests.exceptions.SSLError, "сертификата"),
                                       (requests.exceptions.ProxyError, "прокси")])
def test_network_errors_differ(monkeypatch, key, exc, text):
    def post(*a, **k):
        raise exc
    monkeypatch.setattr(llm.requests, "post", post)
    with pytest.raises(llm.LLMError, match=text):
        llm.generate_openai("q", ["t"])


def test_env_file_reads_only_openai(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "ключ-другой-программы")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    monkeypatch.delenv("SOME_OTHER", raising=False)
    f = tmp_path / ".env"
    f.write_text("\ufeff# комментарий\nSOME_OTHER=1\nOPENAI_API_KEY='abc'\nOPENAI_MODEL=\n", encoding="utf-8")
    llm.read_openai_env(f)
    assert llm.os.environ["OPENAI_API_KEY"] == "abc"
    assert llm.os.environ["OPENAI_MODEL"] == "gpt-6-luna"        # пустая строка ничего не стирает
    assert "SOME_OTHER" not in llm.os.environ
