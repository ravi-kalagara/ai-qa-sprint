"""Week 2, Day 2 — NoSQL / MongoDB practice (same Member/Claims/Provider world
as Diagram #1, using mongomock so no server is needed).

Install once:  pip install mongomock pytest
Run:           pytest tests/test_nosql_week2_practice1.py -q   (expect 6 passed)
"""

import mongomock
import pytest
from pymongo.errors import DuplicateKeyError


@pytest.fixture
def db():
    client = mongomock.MongoClient()
    db = client["member_portal"]
    db.claims.create_index("claim_id", unique=True)
    db.claims.insert_many(
        [
            {
                "claim_id": "C123",
                "member_id": 1,
                "member_name": "Asha",
                "provider": {"provider_id": 10, "name": "City Clinic"},
                "status": "approved",
                "tags": ["routine"],
                "history": ["submitted", "approved"],
            },
            {
                "claim_id": "C124",
                "member_id": 1,
                "member_name": "Asha",
                "provider": {"provider_id": 20, "name": "North Lab"},
                "status": "pending",
                "tags": ["urgent", "lab"],
                "history": ["submitted"],
            },
            {
                "claim_id": "C125",
                "member_id": 2,
                "member_name": "Ben",
                "provider": {"provider_id": 10, "name": "City Clinic"},
                "status": "denied",
                "denial_reason": "Out-of-network provider",
                "tags": [],
                "history": ["submitted", "denied"],
            },
        ]
    )
    yield db
    client.close()


def test_one_member_has_many_claims(db):
    rows = list(db.claims.find({"member_id": 1}).sort("claim_id"))
    assert [r["claim_id"] for r in rows] == ["C123", "C124"]


def test_flexible_schema_allows_extra_field_without_migration(db):
    # C125 carries denial_reason; the other two documents simply don't.
    # In SQL this would need an ALTER TABLE; here the shape varies per doc.
    denied = db.claims.find_one({"claim_id": "C125"})
    assert denied["denial_reason"] == "Out-of-network provider"
    assert "denial_reason" not in db.claims.find_one({"claim_id": "C123"})


def test_array_query_finds_urgent_pending_claims(db):
    rows = list(db.claims.find({"status": "pending", "tags": "urgent"}))
    assert [r["claim_id"] for r in rows] == ["C124"]


def test_push_appends_to_history_atomically(db):
    db.claims.update_one(
        {"claim_id": "C124"}, {"$push": {"history": "under review"}}
    )
    doc = db.claims.find_one({"claim_id": "C124"})
    assert doc["history"] == ["submitted", "under review"]
    assert doc["status"] == "pending"  # $push touched only the array


def test_aggregation_counts_claims_by_status(db):
    counts = {
        row["_id"]: row["n"]
        for row in db.claims.aggregate(
            [{"$group": {"_id": "$status", "n": {"$sum": 1}}}]
        )
    }
    assert counts == {"approved": 1, "pending": 1, "denied": 1}


def test_unique_index_rejects_duplicate_claim_id(db):
    with pytest.raises(DuplicateKeyError):
        db.claims.insert_one(
            {
                "claim_id": "C123",
                "member_id": 2,
                "member_name": "Ben",
                "provider": {"provider_id": 10, "name": "City Clinic"},
                "status": "pending",
                "tags": [],
                "history": [],
            }
        )
