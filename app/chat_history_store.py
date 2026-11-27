
import json
import sqlite3
from pathlib import Path


class ChatHistoryStore:
    """Persist document-specific chat history in SQLite."""

    def __init__(
        self,
        database_path: str = "data/chat_history.sqlite3",
    ) -> None:
        self.database_path = database_path

        Path(database_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        """Create the history table if it does not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    evaluation_json TEXT,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    idx_chat_history_document
                ON chat_history (document_id, id)
                """
            )

    def save(
        self,
        document_id: str,
        question: str,
        answer: str,
        sources: list[dict],
        evaluation: dict | None = None,
    ) -> int:
        """Save one completed question-answer interaction."""

        if not document_id.strip():
            raise ValueError("Document ID must not be empty")

        if not question.strip():
            raise ValueError("Question must not be empty")

        if not answer.strip():
            raise ValueError("Answer must not be empty")

        sources_json = json.dumps(
            sources,
            ensure_ascii=False,
        )

        evaluation_json = (
            json.dumps(evaluation, ensure_ascii=False)
            if evaluation is not None
            else None
        )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO chat_history (
                    document_id,
                    question,
                    answer,
                    sources_json,
                    evaluation_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    question,
                    answer,
                    sources_json,
                    evaluation_json,
                ),
            )

            return cursor.lastrowid

    def list_by_document(
        self,
        document_id: str,
    ) -> list[dict]:
        """Return chat history for one document."""

        if not document_id.strip():
            raise ValueError("Document ID must not be empty")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM chat_history
                WHERE document_id = ?
                ORDER BY id ASC
                """,
                (document_id,),
            ).fetchall()

        return [
            {
                "id": row["id"],
                "document_id": row["document_id"],
                "question": row["question"],
                "answer": row["answer"],
                "sources": json.loads(row["sources_json"]),
                "evaluation": (
                    json.loads(row["evaluation_json"])
                    if row["evaluation_json"] is not None
                    else None
                ),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def delete_by_document(self, document_id: str) -> None:
        """Delete stored history for a document."""

        if not document_id.strip():
            raise ValueError("Document ID must not be empty")

        with self._connect() as connection:
            connection.execute(
                """
                DELETE FROM chat_history
                WHERE document_id = ?
                """,
                (document_id,),
            )
