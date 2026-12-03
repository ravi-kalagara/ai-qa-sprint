"""Week 2, Day 3 — Monolith vs microservices.

Same Member/Claims/Provider world as Diagram #1 and the Week 2 DB/NoSQL
sets. No server needed: each service is a small in-process object with its
own store, so a failure in one can be observed without taking the others
down. The point is the testing question, not the framework: where does a
failure stop, and what does the caller still get?
"""

import pytest


class ServiceDown(Exception):
    pass


# --- The monolith: one process, one shared store, one version -----------

class MonolithPortal:
    """One deployment, one store. Any layer failing fails the request."""

    version = "1.0.0"

    def __init__(self):
        self.store = {
            "members": {1: {"name": "Asha"}},
            "claims": {"C123": {"member_id": 1, "status": "approved",
                                "provider": "City Clinic"}},
            "providers": {"City Clinic": {"phone": "555-0100"}},
        }
        self.provider_down = False

    def get_claim_status(self, member_id, claim_id):
        member = self.store["members"][member_id]
        claim = self.store["claims"][claim_id]
        assert claim["member_id"] == member_id
        if self.provider_down:
            raise ServiceDown("provider lookup failed")
        provider = self.store["providers"][claim["provider"]]
        return {"member": member["name"], "claim_id": claim_id,
                "status": claim["status"], "provider_phone": provider["phone"]}


# --- Microservices: one store and version per service -------------------

class MemberService:
    version = "1.0.0"

    def __init__(self):
        self.members = {1: {"name": "Asha"}}
        self.down = False

    def get_member(self, member_id):
        if self.down:
            raise ServiceDown("member service down")
        return {"member_id": member_id, "name": self.members[member_id]["name"]}

    def health(self):
        return "down" if self.down else "ok"


class ClaimsService:
    version = "1.0.0"

    def __init__(self):
        self.claims = {"C123": {"member_id": 1, "status": "approved",
                                "provider": "City Clinic"}}
        self.down = False

    def get_claim(self, claim_id):
        """Contract: always returns claim_id, member_id, status, provider."""
        if self.down:
            raise ServiceDown("claims service down")
        claim = self.claims[claim_id]
        return {"claim_id": claim_id, "member_id": claim["member_id"],
                "status": claim["status"], "provider": claim["provider"]}

    def health(self):
        return "down" if self.down else "ok"


class ProviderService:
    version = "1.0.0"

    def __init__(self):
        self.providers = {"City Clinic": {"phone": "555-0100"}}
        self.down = False

    def get_provider(self, name):
        if self.down:
            raise ServiceDown("provider service down")
        return {"name": name, "phone": self.providers[name]["phone"]}

    def health(self):
        return "down" if self.down else "ok"


def gateway_get_claim_status(member_svc, claims_svc, provider_svc,
                             member_id, claim_id):
    """API Gateway: routes, and degrades instead of failing outright.

    Member + claim status are the core answer; provider phone is enrichment.
    If claims is down there is no answer, so that is a 503. If only the
    provider service is down, the core answer still goes out, flagged.
    """
    member = member_svc.get_member(member_id)
    try:
        claim = claims_svc.get_claim(claim_id)
    except ServiceDown:
        return {"status_code": 503, "error": "claims unavailable"}
    assert claim["member_id"] == member_id
    try:
        provider = provider_svc.get_provider(claim["provider"])
        phone = provider["phone"]
    except ServiceDown:
        phone = None
    return {"status_code": 200, "member": member["name"],
            "claim_id": claim_id, "status": claim["status"],
            "provider_phone": phone,
            "degraded": phone is None}


@pytest.fixture
def services():
    return MemberService(), ClaimsService(), ProviderService()


def test_monolith_one_failure_fails_the_whole_request():
    portal = MonolithPortal()
    assert portal.get_claim_status(1, "C123")["status"] == "approved"
    portal.provider_down = True
    with pytest.raises(ServiceDown):
        portal.get_claim_status(1, "C123")


def test_microservices_provider_failure_still_returns_claim_status(services):
    member_svc, claims_svc, provider_svc = services
    provider_svc.down = True
    result = gateway_get_claim_status(member_svc, claims_svc, provider_svc,
                                      1, "C123")
    assert result["status_code"] == 200
    assert result["status"] == "approved"
    assert result["degraded"] is True
    assert result["provider_phone"] is None


def test_microservices_claims_failure_is_a_503_not_a_total_outage(services):
    member_svc, claims_svc, provider_svc = services
    claims_svc.down = True
    result = gateway_get_claim_status(member_svc, claims_svc, provider_svc,
                                      1, "C123")
    assert result["status_code"] == 503
    # Failure is isolated: the member service is still healthy.
    assert member_svc.health() == "ok"
    assert provider_svc.health() == "ok"


def test_claims_contract_shape_is_what_the_gateway_depends_on(services):
    _, claims_svc, _ = services
    claim = claims_svc.get_claim("C123")
    assert set(claim.keys()) == {"claim_id", "member_id", "status", "provider"}
    # A breaking change (renamed field) would break the gateway's assert.
    broken = dict(claim)
    broken["claim_status"] = broken.pop("status")
    with pytest.raises(KeyError):
        _ = broken["status"]


def test_services_deploy_independently_but_the_monolith_does_not(services):
    member_svc, claims_svc, provider_svc = services
    claims_svc.version = "2.0.0"  # claims redeploys on its own
    assert member_svc.version == "1.0.0"
    assert provider_svc.version == "1.0.0"
    # The monolith has one version for everything: a claims change ships all.
    assert MonolithPortal.version == "1.0.0"


def test_choose_style_matches_the_trade_off():
    """Monolith when the team and domain are small and one deploy is fine;
    microservices when one service must fail, scale, or ship alone."""
    def choose_style(needs_isolation=False, needs_independent_deploy=False,
                     small_team_single_domain=False):
        if needs_isolation or needs_independent_deploy:
            return "microservices"
        if small_team_single_domain:
            return "monolith"
        return "monolith"

    assert choose_style(small_team_single_domain=True) == "monolith"
    assert choose_style(needs_isolation=True) == "microservices"
    assert choose_style(needs_independent_deploy=True) == "microservices"
