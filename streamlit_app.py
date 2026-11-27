import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app.answer_evaluator import AnswerEvaluator
from app.chat_history_store import ChatHistoryStore
from app.document_service import DocumentService
from app.embedding_service import EmbeddingService
from app.llm_service import LLMService, LLMUnavailableError
from app.qdrant_store import QdrantStore
from app.rag_service import RAGService

logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_services():
    """Initialize and reuse application services."""

    embedding_service = EmbeddingService()

    qdrant_store = QdrantStore(
        storage_path="data/qdrant_storage",
    )

    document_service = DocumentService(
        embedding_service=embedding_service,
        qdrant_store=qdrant_store,
    )

    llm_service = LLMService()

    answer_evaluator = AnswerEvaluator(
        llm_service=llm_service,
    )

    rag_service = RAGService(
        embedding_service=embedding_service,
        qdrant_store=qdrant_store,
        llm_service=llm_service,
        answer_evaluator=answer_evaluator,
    )

    return document_service, qdrant_store, rag_service


@st.cache_resource
def get_chat_history_store() -> ChatHistoryStore:
    """Initialize the persistent chat history database."""

    return ChatHistoryStore(database_path="data/chat_history.sqlite3")


if "documents" not in st.session_state:
    st.session_state.documents = {}

    try:
        document_service, _, _ = get_services()

        stored_documents = document_service.list_documents()

        st.session_state.documents = {
            document["document_id"]: document for document in stored_documents
        }

    except Exception:
        logger.exception("Failed to restore stored documents")

        st.error("Kayıtlı belgeler yüklenemedi. Lütfen uygulamayı yeniden başlatın.")


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

    try:
        chat_store = get_chat_history_store()

        for document_id in st.session_state.documents:
            stored_history = chat_store.list_by_document(document_id)

            st.session_state.chat_history.extend(stored_history)

    except Exception:
        logger.exception("Failed to restore chat history")

        st.error("Kayıtlı sohbet geçmişi yüklenemedi. Lütfen uygulamayı yeniden başlatın.")


if "last_results" not in st.session_state:
    st.session_state.last_results = {}

    for item in st.session_state.chat_history:
        evaluation = item.get("evaluation")

        if isinstance(evaluation, dict):
            evaluation = {
                **evaluation,
                "status": evaluation.get("status", "not_evaluated"),
            }

        st.session_state.last_results[item["document_id"]] = {
            "question": item["question"],
            "answer": item["answer"],
            "sources": item["sources"],
            "evaluation": evaluation,
        }


if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None


st.title("DocuMind AI")
st.caption("Yapay zekâ destekli PDF analiz ve soru-cevap platformu")


with st.sidebar:
    st.header("Belge Yönetimi")

    uploaded_files = st.file_uploader(
        "PDF belgelerinizi yükleyin",
        type=["pdf"],
        accept_multiple_files=True,
        help="En fazla 10 MB boyutunda PDF dosyaları seçin.",
    )

    if st.button(
        "Belgeleri İşle ve Kaydet",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        try:
            document_service, _, _ = get_services()

            for uploaded_file in uploaded_files:
                file_bytes = uploaded_file.getvalue()

                if len(file_bytes) > 10 * 1024 * 1024:
                    st.error(f"{uploaded_file.name}: Dosya boyutu 10 MB sınırını aşıyor.")
                    continue

                if not file_bytes.startswith(b"%PDF-"):
                    st.error(f"{uploaded_file.name}: Geçerli PDF başlığı bulunamadı.")
                    continue

                with TemporaryDirectory() as temp_dir:
                    safe_name = Path(uploaded_file.name).name
                    temp_path = Path(temp_dir) / safe_name

                    temp_path.write_bytes(file_bytes)

                    with st.spinner(f"{safe_name} işleniyor..."):
                        result = document_service.add_document(temp_path)

                st.session_state.documents[result["document_id"]] = result

                st.success(
                    f"{result['document_name']} kaydedildi. "
                    f"{result['chunk_count']} metin parçası oluşturuldu."
                )

        except (ValueError, FileNotFoundError) as exc:
            logger.warning(
                "Document validation failed: %s",
                type(exc).__name__,
            )
            st.error("Belge işlenemedi. PDF dosyasının geçerli ve okunabilir olduğundan emin olun.")

    st.divider()

    st.subheader("Belgelerim")

    if st.session_state.documents:
        for document_id, document in list(st.session_state.documents.items()):
            with st.container(border=True):
                st.write(f"📄 {document['document_name']}")

                st.caption(
                    f"{document['page_count']} sayfa · {document['chunk_count']} metin parçası"
                )

                if st.button(
                    "Belgeyi Sil",
                    key=f"delete_{document_id}",
                    use_container_width=True,
                ):
                    st.session_state.pending_delete = document_id
                    st.rerun()

                if st.session_state.pending_delete == document_id:
                    st.warning("Bu belge ve ilişkili veriler kalıcı olarak silinecek.")

                    if st.button(
                        "Evet, Sil",
                        key=f"confirm_{document_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        document_service, _, _ = get_services()

                        try:
                            document_service.delete_document(document_id)

                        except Exception:
                            logger.exception("Document deletion failed")
                            st.error("Belge silinemedi. Lütfen tekrar deneyin.")
                        else:
                            try:
                                get_chat_history_store().delete_by_document(document_id)
                            except Exception:
                                logger.exception("Failed to delete persistent chat history")
                                st.warning(
                                    "Belge silindi ancak kalıcı sohbet geçmişi temizlenemedi."
                                )

                            del st.session_state.documents[document_id]

                            st.session_state.chat_history = [
                                item
                                for item in st.session_state.chat_history
                                if item["document_id"] != document_id
                            ]

                            st.session_state.last_results.pop(
                                document_id,
                                None,
                            )

                            st.session_state.pending_delete = None
                            st.rerun()

                    if st.button(
                        "İptal",
                        key=f"cancel_{document_id}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_delete = None
                        st.rerun()
    else:
        st.info("Henüz bu oturumda belge işlenmedi.")


tab_chat, tab_sources = st.tabs(["Soru & Cevap", "Kaynaklar"])


with tab_chat:
    st.subheader("Belgelerinize soru sorun")

    if not st.session_state.documents:
        st.info("Soru sormadan önce sol menüden en az bir PDF yükleyin.")
    else:
        document_options = {
            f"{doc['document_name']} ({doc_id[:8]})": doc_id
            for doc_id, doc in st.session_state.documents.items()
        }

        selected_document = st.selectbox(
            "Soru sorulacak belge",
            options=list(document_options),
        )

        question = st.text_input(
            "Sorunuz",
            placeholder="Bu belgede hangi konular ele alınıyor?",
        )

        if st.button(
            "Soruyu Gönder",
            type="primary",
            use_container_width=True,
        ):
            if not question.strip():
                st.warning("Lütfen bir soru yazın.")
            else:
                try:
                    with st.spinner("Belge inceleniyor ve cevap değerlendiriliyor..."):
                        _, _, rag_service = get_services()

                        result = rag_service.ask(
                            question=question.strip(),
                            top_k=3,
                            document_id=document_options[selected_document],
                        )

                except LLMUnavailableError as exc:
                    logger.warning(
                        "Gemini service temporarily unavailable: %s",
                        exc,
                    )
                    st.error(str(exc))

                else:
                    st.session_state.last_results[document_options[selected_document]] = result

                    evaluation = result.get("evaluation")

                    if isinstance(evaluation, dict):
                        evaluation_data = evaluation
                    elif evaluation is not None:
                        evaluation_data = {
                            "status": evaluation.status.value,
                            "explanation": evaluation.explanation,
                            "confidence": evaluation.confidence,
                        }
                    else:
                        evaluation_data = None

                    try:
                        get_chat_history_store().save(
                            document_id=document_options[selected_document],
                            question=result["question"],
                            answer=result["answer"],
                            sources=result["sources"],
                            evaluation=evaluation_data,
                        )
                    except Exception:
                        logger.exception("Failed to persist chat history")
                        st.warning(
                            "Cevap oluşturuldu ancak sohbet geçmişi kalıcı olarak kaydedilemedi."
                        )

                    st.session_state.chat_history.append(
                        {
                            "document_id": document_options[selected_document],
                            "question": result["question"],
                            "answer": result["answer"],
                            "sources": result["sources"],
                            "evaluation": result.get("evaluation"),
                        }
                    )

        selected_document_id = document_options[selected_document]

        result = st.session_state.last_results.get(selected_document_id)

        if result is not None:
            st.markdown("### Yapay Zekâ Cevabı")
            st.write(result["answer"])

            evaluation = result.get("evaluation")

            if evaluation:
                if isinstance(evaluation, dict):
                    status = evaluation.get(
                        "status",
                        "not_evaluated",
                    )
                    explanation = evaluation.get(
                        "explanation",
                        "",
                    )
                else:
                    status = evaluation.status.value
                    explanation = evaluation.explanation

                if status == "supported":
                    st.success("Cevap kaynaklarla uyumlu olarak değerlendirildi.")
                elif status == "unsupported":
                    st.error("Cevap kaynaklarla desteklenmiyor.")
                else:
                    st.warning("Cevap değerlendirilemedi.")

                if explanation:
                    st.caption(explanation)

            st.markdown("### Kaynaklar")

            if result["sources"]:
                for source in result["sources"]:
                    with st.expander(
                        f"[{source['id']}] "
                        f"{source['document_name']} "
                        f"— Sayfa {source['page_number']}"
                    ):
                        st.write(source["text"])
                        st.caption(f"Benzerlik: {source['similarity']:.4f}")
            else:
                st.info("Bu cevap için kaynak bulunamadı.")

    if st.session_state.documents:
        selected_document_id = document_options[selected_document]

        document_history = [
            item
            for item in st.session_state.chat_history
            if item["document_id"] == selected_document_id
        ]

        st.divider()
        st.subheader("Soru-Cevap Geçmişi")

        if not document_history:
            st.info("Seçili belge için henüz soru sorulmadı.")
        else:
            st.caption(f"Bu belgeye ait {len(document_history)} soru-cevap kaydı bulunuyor.")

            for index, item in enumerate(
                reversed(document_history),
                start=1,
            ):
                with st.expander(
                    f"{index}. {item['question']}",
                    expanded=False,
                ):
                    st.markdown("**Soru**")
                    st.write(item["question"])

                    st.markdown("**Cevap**")
                    st.write(item["answer"])

                    st.caption(f"Kaynak sayısı: {len(item['sources'])}")

                    if item["sources"]:
                        st.markdown("**Kullanılan Kaynaklar**")

                        for source in item["sources"]:
                            source_id = source.get("id", "?")
                            document_name = source.get(
                                "document_name",
                                "Bilinmeyen belge",
                            )
                            page_number = source.get(
                                "page_number",
                                "?",
                            )

                            with st.expander(
                                f"[{source_id}] {document_name} — Sayfa {page_number}"
                            ):
                                st.write(
                                    source.get(
                                        "text",
                                        "Kaynak metni bulunamadı.",
                                    )
                                )

                                similarity = source.get("similarity")

                                if isinstance(
                                    similarity,
                                    (int, float),
                                ):
                                    st.caption(f"Benzerlik: {similarity:.4f}")
                    else:
                        st.info("Bu cevap için kaynak bulunamadı.")


with tab_sources:
    st.subheader("Kaynak İnceleme")

    selected_document_id = None

    if st.session_state.documents:
        selected_document_id = document_options[selected_document]

    result = st.session_state.last_results.get(selected_document_id)

    if result is None:
        st.info(
            "Henüz bir soru sorulmadı. "
            "Kaynakları görüntülemek için önce "
            "Soru & Cevap sekmesinden bir soru sorun."
        )
    elif not result["sources"]:
        st.warning("Son cevap için ilgili kaynak bulunamadı.")
    else:
        st.caption(f"Son soru: {result['question']}")

        st.write(f"Toplam {len(result['sources'])} kaynak metni bulundu.")

        for source in result["sources"]:
            with st.expander(
                f"Kaynak [{source['id']}] — "
                f"{source['document_name']} — "
                f"Sayfa {source['page_number']}",
                expanded=False,
            ):
                st.markdown("**Belge metni**")
                st.write(source["text"])

                st.caption(
                    f"Parça ID: {source['chunk_id']} | Benzerlik: {source['similarity']:.4f}"
                )
