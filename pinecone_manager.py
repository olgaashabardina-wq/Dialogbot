import os
import uuid
import time
import logging
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


class PineconeManager:
    """
    Менеджер долговременной памяти на Pinecone.

    Возможности:
    - создание/подключение к индексу
    - генерация embeddings через OpenAI
    - поиск похожих записей пользователя
    - фильтрация дубликатов по cosine similarity
    - получение контекста для ответа
    - получение фактов пользователя для summary / memory recall
    """

    def __init__(
        self,
        index_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        dimension: int = 1536,
        similarity_threshold: float = 0.18,
        default_context_min_score: float = 0.20,
    ) -> None:
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "llm-memory")
        self.pinecone_cloud = os.getenv("PINECONE_CLOUD", "aws")
        self.pinecone_region = os.getenv("PINECONE_REGION", "us-east-1")

        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_base_url = os.getenv("OPENAI_BASE_URL")
        self.embedding_model = embedding_model or os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small"
        )

        self.dimension = dimension
        self.similarity_threshold = similarity_threshold
        self.default_context_min_score = default_context_min_score

        self._validate_env()

        client_kwargs = {"api_key": self.openai_api_key}
        if self.openai_base_url:
            client_kwargs["base_url"] = self.openai_base_url.strip()

        self.openai_client = OpenAI(**client_kwargs)
        self.pc = Pinecone(api_key=self.pinecone_api_key)

        self._ensure_index()
        self.index = self.pc.Index(self.index_name)

        logger.info(
            "PineconeManager initialized | index=%s | embedding_model=%s | threshold=%.3f | context_min_score=%.3f",
            self.index_name,
            self.embedding_model,
            self.similarity_threshold,
            self.default_context_min_score,
        )

    def _validate_env(self) -> None:
        if not self.pinecone_api_key:
            raise ValueError("Не найден PINECONE_API_KEY в .env")

        if not self.openai_api_key:
            raise ValueError("Не найден OPENAI_API_KEY в .env")

        if not self.index_name:
            raise ValueError("Не найден PINECONE_INDEX_NAME в .env")

    def _list_index_names(self) -> List[str]:
        """
        Унифицированно получаем список имен индексов для разных версий SDK.
        """
        indexes = self.pc.list_indexes()

        names = []
        try:
            for idx in indexes:
                if isinstance(idx, dict) and "name" in idx:
                    names.append(idx["name"])
                elif hasattr(idx, "name"):
                    names.append(idx.name)
        except TypeError:
            # fallback на случай нестандартного формата ответа SDK
            try:
                index_list = indexes.get("indexes", [])
                for idx in index_list:
                    if isinstance(idx, dict) and "name" in idx:
                        names.append(idx["name"])
            except Exception:
                pass

        return names

    def _ensure_index(self) -> None:
        existing_indexes = self._list_index_names()

        if self.index_name not in existing_indexes:
            logger.info(
                "Индекс %s не найден. Создаю новый | cloud=%s | region=%s | dimension=%s",
                self.index_name,
                self.pinecone_cloud,
                self.pinecone_region,
                self.dimension,
            )

            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self.pinecone_cloud,
                    region=self.pinecone_region,
                ),
            )

            time.sleep(5)
            logger.info("Индекс %s создан", self.index_name)
        else:
            logger.info("Индекс %s уже существует", self.index_name)

    @staticmethod
    def normalize_text(text: str) -> str:
        return " ".join(text.lower().strip().split())

    def get_embedding(self, text: str) -> List[float]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Нельзя получить embedding для пустого текста")

        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=cleaned,
        )

        embedding = response.data[0].embedding
        if not embedding:
            raise ValueError("Embedding не был получен")

        return embedding

    def search_similar(
        self,
        text: str,
        user_id: Optional[str] = None,
        top_k: int = 3,
        additional_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        vector = self.get_embedding(text)

        query_filter: Optional[Dict[str, Any]] = None

        if user_id is not None:
            query_filter = {"user_id": {"$eq": str(user_id)}}

        if additional_filter:
            if query_filter:
                query_filter = {"$and": [query_filter, additional_filter]}
            else:
                query_filter = additional_filter

        result = self.index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            filter=query_filter,
        )

        matches: List[Dict[str, Any]] = []
        for match in result.matches:
            matches.append(
                {
                    "id": match.id,
                    "score": float(match.score),
                    "metadata": dict(match.metadata) if match.metadata else {},
                }
            )

        return matches

    def _build_base_metadata(
        self,
        text: str,
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now_ts = int(time.time())
        metadata = metadata or {}

        base_metadata = {
            "user_id": str(user_id),
            "text": text.strip(),
            "normalized_text": self.normalize_text(text),
            "created_at": now_ts,
            "updated_at": now_ts,
            **metadata,
        }

        return base_metadata

    def save_memory(
        self,
        text: str,
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Логика сохранения:
        - пустой текст -> skipped
        - ищем наиболее похожую запись этого пользователя
        - если score >= similarity_threshold:
            - если normalized_text совпадает -> skipped
            - иначе -> updated
        - если похожей записи нет -> inserted
        """
        if not text or not text.strip():
            result = {"action": "skipped", "reason": "empty_text"}
            logger.info("Memory result: %s", result)
            return result

        cleaned_text = text.strip()
        vector = self.get_embedding(cleaned_text)
        base_metadata = self._build_base_metadata(
            text=cleaned_text,
            user_id=user_id,
            metadata=metadata,
        )

        matches = self.search_similar(
            text=cleaned_text,
            user_id=user_id,
            top_k=1,
        )

        if matches:
            best_match = matches[0]
            best_score = best_match["score"]
            best_metadata = best_match.get("metadata", {})

            old_text = best_metadata.get("text", "")
            old_normalized = best_metadata.get("normalized_text", "")
            new_normalized = self.normalize_text(cleaned_text)

            logger.info(
                "Проверка дубля | user_id=%s | score=%.4f | old_text=%s | new_text=%s",
                user_id,
                best_score,
                old_text,
                cleaned_text,
            )

            if best_score >= self.similarity_threshold:
                if new_normalized == old_normalized:
                    result = {
                        "action": "skipped",
                        "reason": "exact_duplicate",
                        "score": best_score,
                        "existing_id": best_match["id"],
                    }
                    logger.info("Memory result: %s", result)
                    return result

                updated_metadata = {
                    **best_metadata,
                    **(metadata or {}),
                    "user_id": str(user_id),
                    "text": cleaned_text,
                    "normalized_text": new_normalized,
                    "updated_at": int(time.time()),
                    "duplicate_score": best_score,
                    "duplicate_handled": True,
                }

                self.index.upsert(
                    vectors=[
                        {
                            "id": best_match["id"],
                            "values": vector,
                            "metadata": updated_metadata,
                        }
                    ]
                )

                result = {
                    "action": "updated",
                    "reason": "semantic_duplicate",
                    "score": best_score,
                    "id": best_match["id"],
                }
                logger.info("Memory result: %s", result)
                return result

        memory_id = str(uuid.uuid4())

        self.index.upsert(
            vectors=[
                {
                    "id": memory_id,
                    "values": vector,
                    "metadata": base_metadata,
                }
            ]
        )

        result = {
            "action": "inserted",
            "reason": "new_memory",
            "id": memory_id,
        }
        logger.info("Memory result: %s", result)
        return result

    def get_context(
        self,
        query_text: str,
        user_id: str,
        top_k: int = 5,
        min_score: Optional[float] = None,
        additional_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        effective_min_score = (
            self.default_context_min_score if min_score is None else min_score
        )

        matches = self.search_similar(
            text=query_text,
            user_id=user_id,
            top_k=top_k,
            additional_filter=additional_filter,
        )

        filtered = [m for m in matches if m["score"] >= effective_min_score]
        return filtered

    def get_user_profile_facts(
        self,
        user_id: str,
        top_k: int = 10,
    ) -> List[str]:
        """
        Возвращает наиболее вероятные факты о пользователе.
        Используется для ответа на вопрос:
        'Что ты обо мне помнишь?'
        """
        query_text = (
            "имя пользователя, интересы, предпочтения, желания, цели, мечты, планы, "
            "личные факты, информация о пользователе"
        )

        matches = self.get_context(
            query_text=query_text,
            user_id=user_id,
            top_k=top_k,
            min_score=0.0,
        )

        facts: List[str] = []
        seen = set()

        for match in matches:
            text = match.get("metadata", {}).get("text", "").strip()
            if not text:
                continue

            normalized = self.normalize_text(text)
            if normalized in seen:
                continue

            seen.add(normalized)
            facts.append(text)

        return facts

    def delete_index(self) -> None:
        existing_indexes = self._list_index_names()

        if self.index_name in existing_indexes:
            self.pc.delete_index(self.index_name)
            logger.info("Индекс %s удален", self.index_name)
        else:
            logger.info("Индекс %s не существует", self.index_name)

    def ping(self) -> bool:
        """
        Простой тест подключения:
        пробуем получить embedding и сделать query.
        """
        try:
            vector = self.get_embedding("test connection")
            self.index.query(
                vector=vector,
                top_k=1,
                include_metadata=True,
            )
            return True
        except Exception as e:
            logger.exception("Ошибка ping(): %s", e)
            return False


if __name__ == "__main__":
    try:
        manager = PineconeManager()

        print("\n=== TEST 1: Ping ===")
        print("PING:", manager.ping())

        print("\n=== TEST 2: Save first memory ===")
        r1 = manager.save_memory(
            text="Я хочу на Северный полюс",
            user_id="test_user_1",
            metadata={"source": "manual_test", "role": "user"}
        )
        print("RESULT 1:", r1)

        print("\n=== TEST 3: Save semantically similar memory ===")
        r2 = manager.save_memory(
            text="Я мечтаю отправиться на Северный полюс",
            user_id="test_user_1",
            metadata={"source": "manual_test", "role": "user"}
        )
        print("RESULT 2:", r2)

        print("\n=== TEST 4: Save profile fact ===")
        r3 = manager.save_memory(
            text="Меня зовут Ольга",
            user_id="test_user_1",
            metadata={"source": "manual_test", "role": "user"}
        )
        print("RESULT 3:", r3)

        print("\n=== TEST 5: Save another profile fact ===")
        r4 = manager.save_memory(
            text="Я люблю путешествовать",
            user_id="test_user_1",
            metadata={"source": "manual_test", "role": "user"}
        )
        print("RESULT 4:", r4)

        print("\n=== TEST 6: Get context ===")
        context = manager.get_context(
            query_text="Северный полюс",
            user_id="test_user_1",
            top_k=5,
            min_score=0.0,
        )
        print("CONTEXT:", context)

        print("\n=== TEST 7: Get user profile facts ===")
        facts = manager.get_user_profile_facts(
            user_id="test_user_1",
            top_k=10,
        )
        print("FACTS:", facts)

        print("\n=== TEST 8: Direct save check ===")
        r = manager.save_memory(
            text="Тестовая запись для проверки Pinecone",
            user_id="manual_check_user",
            metadata={"source": "manual_check", "role": "user"}
        )
        print("RESULT:", r)

        print("\nОжидаемый результат:")
        print("- Для похожих фраз про Северный полюс желательно action=updated или skipped")
        print("- Для фактов пользователя должны вернуться осмысленные записи")

    except Exception as e:
        logger.exception("Ошибка при тестировании PineconeManager: %s", e)

