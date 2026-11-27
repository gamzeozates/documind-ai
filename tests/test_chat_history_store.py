
from app.chat_history_store import ChatHistoryStore


def test_chat_history_persists_after_reopening(tmp_path):
    database_path = str(tmp_path / "history.sqlite3")

    store = ChatHistoryStore(database_path)

    store.save(
        document_id="document-1",
        question="Bu belgenin konusu nedir?",
        answer="Belge yapay zekâ hakkındadır. [1]",
        sources=[
            {
                "id": 1,
                "document_name": "sample.pdf",
                "page_number": 1,
                "text": "Yapay zekâ hakkında bilgiler.",
                "similarity": 0.91,
            }
        ],
        evaluation={
            "status": "supported",
            "explanation": "Cevap kaynakla destekleniyor.",
        },
    )

    reopened_store = ChatHistoryStore(database_path)

    history = reopened_store.list_by_document(
        "document-1"
    )

    assert len(history) == 1
    assert history[0]["question"] == (
        "Bu belgenin konusu nedir?"
    )
    assert history[0]["answer"] == (
        "Belge yapay zekâ hakkındadır. [1]"
    )
    assert history[0]["sources"][0]["id"] == 1
    assert history[0]["evaluation"]["status"] == (
        "supported"
    )


def test_delete_history_preserves_other_documents(tmp_path):
    database_path = str(tmp_path / "history.sqlite3")

    store = ChatHistoryStore(database_path)

    for document_id in ("document-1", "document-2"):
        store.save(
            document_id=document_id,
            question="Örnek soru",
            answer="Örnek cevap",
            sources=[],
        )

    store.delete_by_document("document-1")

    assert store.list_by_document("document-1") == []
    assert len(store.list_by_document("document-2")) == 1
