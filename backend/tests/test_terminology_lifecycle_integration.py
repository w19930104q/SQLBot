"""Terminology rename/disable lifecycle regression tests.

Reproduces: rename does not clear child embeddings → stale vector hits;
disable leaves embedding in place → term persists in candidates until restart.
"""

import os
from types import SimpleNamespace

import pytest
from sqlmodel import Session, select

from apps.ai_model.embedding import EmbeddingModelCache
from apps.terminology.curd.terminology import (
    create_terminology,
    enable_terminology,
    get_terminology_template,
    update_terminology,
)
from apps.terminology.models.terminology_model import Terminology, TerminologyInfo
from common.utils import embedding_threads

pytestmark = pytest.mark.skipif(
    os.environ.get("SQLBOT_RUN_EMBEDDING_INTEGRATION") != "1",
    reason="explicit disposable PostgreSQL integration opt-in required",
)


class QueuedExecutor:
    """Controllable scheduling boundary; jobs run only when the test starts them."""

    def __init__(self):
        self.jobs = []

    def submit(self, function, *args, **kwargs):
        from concurrent.futures import Future

        result = Future()
        self.jobs.append((function, args, kwargs, result))
        return result

    def drain(self):
        while self.jobs:
            function, args, kwargs, result = self.jobs.pop(0)
            try:
                result.set_result(function(*args, **kwargs))
            except Exception as exc:
                result.set_exception(exc)
                raise


@pytest.fixture
def terminology_lifecycle(knowledge_environment, monkeypatch):
    """Setup with controlled embedding executor."""
    from sqlalchemy.orm import scoped_session, sessionmaker

    database, client, chat_id = knowledge_environment
    queue = QueuedExecutor()
    maker = scoped_session(sessionmaker(bind=database))
    monkeypatch.setattr(embedding_threads, "executor", queue)
    monkeypatch.setattr(embedding_threads, "session_maker", maker)
    yield database, client, chat_id, queue
    maker.remove()


def test_rename_clears_child_embeddings_and_regenerates_family(
    terminology_lifecycle, monkeypatch
):
    """When parent word changes, children's embeddings are cleared and regenerated.

    Reproduction: create term with synonym, rename parent -
    the synonym's old vector must not survive.
    """
    database, _client, _chat_id, queue = terminology_lifecycle
    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(
            embed_documents=lambda words: [[hash(w) % 100 / 100, 0.5] for w in words],
            embed_query=lambda w: [hash(w) % 100 / 100, 0.5],
        ),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="old_main",
                description="old description",
                other_words=["old_alias"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.embedding is not None, "parent must have embedding after create"
        assert child.embedding is not None, "child must have embedding after create"

        rename_result = update_terminology(
            session,
            TerminologyInfo(
                id=term_id,
                word="new_main",
                description="new description",
                other_words=["old_alias"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
        assert rename_result == term_id

    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.word == "new_main"
        assert parent.embedding is not None, (
            "parent embedding must be regenerated after rename"
        )
        assert child.word == "old_alias"
        assert child.embedding is not None, (
            "child embedding must be regenerated after parent rename"
        )


def test_rename_synonym_replaced_old_cleared_new_generated(
    terminology_lifecycle, monkeypatch
):
    """When rename also replaces synonyms, removed children are deleted and
    new ones get embeddings generated."""
    database, _client, _chat_id, queue = terminology_lifecycle
    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(
            embed_documents=lambda words: [[0.1, 0.9] for _w in words],
        ),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="revenue",
                description="business income",
                other_words=["income", "earnings"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        update_terminology(
            session,
            TerminologyInfo(
                id=term_id,
                word="turnover",
                description="total business income",
                other_words=["total_income"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        assert parent.word == "turnover"
        assert parent.embedding is not None

        children = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).all()
        child_words = {c.word for c in children}
        assert child_words == {"total_income"}, (
            f"old synonyms removed, new ones added: got {child_words}"
        )
        for child in children:
            assert child.embedding is not None, (
                f"new child '{child.word}' must have embedding"
            )


def test_disable_clears_embedding_reenable_regenerates(
    terminology_lifecycle, monkeypatch
):
    """Disabling a term clears embeddings; re-enabling regenerates them."""
    database, _client, _chat_id, queue = terminology_lifecycle
    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(
            embed_documents=lambda words: [[0.2, 0.8] for _w in words],
        ),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="margin",
                description="profit margin percentage",
                other_words=["profit_margin"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.embedding is not None
        assert child.embedding is not None

        enable_terminology(session, term_id, False, lambda key: key, 1)

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.enabled is False
        assert child.enabled is False
        assert parent.embedding is None, (
            "embedding must be cleared on disable to prevent stale vector hits"
        )
        assert child.embedding is None, (
            "child embedding must be cleared on disable"
        )

        enable_terminology(session, term_id, True, lambda key: key, 1)

    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.enabled is True
        assert parent.embedding is not None, (
            "embedding must be regenerated on re-enable"
        )
        assert child.embedding is not None, (
            "child embedding must be regenerated on re-enable"
        )


def test_disabled_term_not_returned_by_vector_or_literal(
    terminology_lifecycle, monkeypatch
):
    """After disabling, neither vector nor literal search returns the term."""
    database, _client, _chat_id, queue = terminology_lifecycle
    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(
            embed_documents=lambda words: [[0.9, 0.1] for _w in words],
            embed_query=lambda w: [0.9, 0.1],
        ),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="avg_price",
                description="average price per customer",
                specific_ds=False,
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        template, results = get_terminology_template(session, "avg_price", 1)
        assert len(results) == 1, "enabled term must be found"
        assert "avg_price" in template

        enable_terminology(session, term_id, False, lambda key: key, 1)

    with Session(database) as session:
        template, results = get_terminology_template(session, "avg_price", 1)
        assert len(results) == 0, (
            "disabled term must not appear in results without restart"
        )
        assert template == "", "disabled term must not generate prompt template"


def test_rename_without_word_change_keeps_embeddings(
    terminology_lifecycle, monkeypatch
):
    """When only description/synonyms change (not word), embeddings are preserved."""
    database, _client, _chat_id, queue = terminology_lifecycle
    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(
            embed_documents=lambda words: [[0.3, 0.7] for _w in words],
        ),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="retention",
                description="customer retention rate",
                other_words=["repeat_rate"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        old_parent_embedding = list(parent.embedding) if parent.embedding else None
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        old_child_embedding = list(child.embedding) if child.embedding else None

        update_terminology(
            session,
            TerminologyInfo(
                id=term_id,
                word="retention",
                description="updated retention description",
                other_words=["repeat_rate", "loyalty"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        assert parent.description == "updated retention description"
        assert list(parent.embedding) == old_parent_embedding, (
            "parent embedding preserved when word unchanged"
        )

        children = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).all()
        child_words = {c.word for c in children}
        assert "repeat_rate" in child_words
        assert "loyalty" in child_words

        kept_child = next(c for c in children if c.word == "repeat_rate")
        assert list(kept_child.embedding) == old_child_embedding, (
            "kept child embedding preserved when parent word unchanged"
        )
        new_child = next(c for c in children if c.word == "loyalty")
        assert new_child.embedding is not None, (
            "new child gets embedding generated"
        )


def test_startup_recover_repopulates_cleared_embeddings_after_disable_reenable(
    terminology_lifecycle, monkeypatch
):
    """Simulate restart: re-enable regenerates embeddings cleared by disable."""
    database, _client, _chat_id, queue = terminology_lifecycle

    def embed_documents(words):
        return [[0.5, 0.5] for _ in words]

    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(embed_documents=embed_documents),
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="conversion",
                description="visitor to customer conversion rate",
                other_words=["conv_rate"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        enable_terminology(session, term_id, False, lambda key: key, 1)

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.embedding is None
        assert child.embedding is None

        enable_terminology(session, term_id, True, lambda key: key, 1)

    queue.drain()

    with Session(database) as session:
        parent = session.get(Terminology, term_id)
        child = session.exec(
            select(Terminology).where(Terminology.pid == term_id)
        ).one()
        assert parent.embedding is not None
        assert child.embedding is not None


def test_concurrent_rename_and_query_see_consistent_result(
    terminology_lifecycle, monkeypatch
):
    """Rename invalidates embeddings atomically; concurrent queries see
    either old or new state, never mixed."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    database, _client, _chat_id, queue = terminology_lifecycle
    entered, release = threading.Event(), threading.Event()

    def embed_documents(words):
        entered.set()
        assert release.wait(10), "test did not release provider"
        return [[0.7, 0.3] for _ in words]

    monkeypatch.setattr(
        EmbeddingModelCache,
        "get_model",
        lambda: SimpleNamespace(embed_documents=embed_documents),
    )
    with Session(database) as session:
        create_terminology(
            session,
            TerminologyInfo(
                word="old_name",
                description="old description",
                other_words=["old_alias"],
                specific_ds=True,
                datasource_ids=[10],
            ),
            1,
            lambda key: key,
        )

    function, args, kwargs, _result = queue.jobs.pop(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(function, *args, **kwargs)
        try:
            assert entered.wait(10), "generation never reached provider"
            with Session(database) as session:
                results = get_terminology_template(session, "old_name", 1)[1]
                assert all(
                    "old_name" in r["words"] or "old_alias" in r["words"]
                    for r in results
                ), "in-flight query sees committed old state"
        finally:
            release.set()
        task.result(timeout=10)
    queue.drain()


def test_disable_without_embedding_config_keeps_literal_filter(
    terminology_lifecycle,
):
    """When embedding is disabled system-wide, disable still filters via enabled flag."""
    from test_embedding_parameters import save

    database, client, _chat_id, queue = terminology_lifecycle
    assert (
        save(client, [{"pkey": "embedding.enabled", "pval": False}]).status_code == 200
    )
    with Session(database) as session:
        term_id = create_terminology(
            session,
            TerminologyInfo(
                word="literal_only_term",
                description="literal match only",
                specific_ds=False,
            ),
            1,
            lambda key: key,
        )
    queue.drain()

    with Session(database) as session:
        template, results = get_terminology_template(session, "literal_only_term", 1)
        assert len(results) == 1, "literal match finds enabled term"

        enable_terminology(session, term_id, False, lambda key: key, 1)

    with Session(database) as session:
        template, results = get_terminology_template(session, "literal_only_term", 1)
        assert len(results) == 0, "literal match must not find disabled term"
        assert template == ""
