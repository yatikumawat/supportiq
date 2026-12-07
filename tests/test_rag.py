from supportiq.rag.chatbot import FALLBACK, RAGChatbot
from supportiq.rag.evaluate import evaluate
from supportiq.rag.retriever import TfidfRetriever, load_chunks


def test_chunks_have_metadata():
    chunks = load_chunks()
    assert len(chunks) > 10
    assert all(c.doc and c.section and c.text for c in chunks)


def test_retrieval_finds_right_doc():
    r = TfidfRetriever(load_chunks())
    top, score = r.retrieve("how long do credit card refunds take", k=1)[0]
    assert top.doc == "refund_policy" and score > 0.1


def test_retrieval_quality_threshold():
    res = evaluate(k=3)
    assert res["hit_rate"] >= 0.85, res


def test_chatbot_grounded_and_guardrail():
    bot = RAGChatbot()
    ok = bot.answer("How do I reset my password?")
    assert ok["grounded"] and ok["sources"] and "account_help" == ok["sources"][0]["doc"]
    off = bot.answer("who won the cricket world cup in 2011")
    assert not off["grounded"] and off["answer"] == FALLBACK
