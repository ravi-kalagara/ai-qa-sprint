import mongomock
import pytest


@pytest.fixture
def members():
    client = mongomock.MongoClient()
    coll = client["carelon"]["members"]
    coll.insert_many(
        [
            {
                "member_id": 1,
                "name": "Asha",
                "email": "asha@example.com",
                "claims": [
                    {"claim_id": "C123", "provider": "City Clinic", "status": "approved"},
                    {"claim_id": "C124", "provider": "North Lab", "status": "pending"},
                ],
            },
            {
                "member_id": 2,
                "name": "Ben",
                "claims": [
                    {"claim_id": "C125", "provider": "City Clinic", "status": "denied"},
                    {"claim_id": "C126", "provider": "North Lab", "status": "approved"},
                ],
            },
        ]
    )
    yield coll
    client.close()


def choose_store(needs_join=False, needs_multi_doc_acid=False,
                 flexible_schema=False, read_whole_aggregate=False):
    """SQL vs MongoDB, in one decision: joins or multi-document ACID
    point to SQL; one aggregate read or a flexible schema point to MongoDB."""
    if needs_join or needs_multi_doc_acid:
        return "sql"
    if flexible_schema or read_whole_aggregate:
        return "mongodb"
    return "sql"


def test_embedded_document_returns_member_and_claims_in_one_read(members):
    doc = members.find_one({"member_id": 1})
    assert doc["name"] == "Asha"
    assert [c["claim_id"] for c in doc["claims"]] == ["C123", "C124"]


def test_elem_match_finds_members_with_a_pending_claim(members):
    docs = list(members.find({"claims": {"$elemMatch": {"status": "pending"}}}))
    assert [d["name"] for d in docs] == ["Asha"]


def test_flexible_schema_allows_an_extra_field_on_one_document(members):
    members.insert_one(
        {"member_id": 3, "name": "Cara", "preferred_language": "Telugu", "claims": []}
    )
    cara = members.find_one({"member_id": 3})
    ben = members.find_one({"member_id": 2})
    assert cara["preferred_language"] == "Telugu"
    assert "preferred_language" not in ben
    assert members.count_documents({}) == 3


def test_unwind_and_group_counts_claims_by_status(members):
    rows = members.aggregate(
        [
            {"$unwind": "$claims"},
            {"$group": {"_id": "$claims.status", "count": {"$sum": 1}}},
        ]
    )
    counts = {row["_id"]: row["count"] for row in rows}
    assert counts == {"approved": 2, "pending": 1, "denied": 1}


def test_index_on_claim_status_is_created(members):
    members.create_index("claims.status")
    index_fields = [
        tuple(spec["key"]) for spec in members.index_information().values()
    ]
    assert (("claims.status", 1),) in index_fields


def test_choose_store_matches_the_access_pattern():
    assert choose_store(read_whole_aggregate=True) == "mongodb"
    assert choose_store(flexible_schema=True) == "mongodb"
    assert choose_store(needs_join=True) == "sql"
    assert choose_store(needs_multi_doc_acid=True) == "sql"
