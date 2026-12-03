"""Week 3, Day 2 - API Gateway: what happens when the gateway fails?

Same Member/Claims/Provider world as Diagram #1 and the Week 2
monolith-vs-microservices set, now with a gateway in front of it.
The plan item is light reading only (routing, auth, rate limiting,
load balancing) - this set turns it into something testable: every
gateway behaviour is a status code, and every failure has a
user-visible answer.

Runs fully offline: services are small in-process objects with call
counters, so a test can prove the gateway *didn't* call a downstream
service (auth rejected, breaker open) instead of just trusting it.

Run: pytest tests/test_gateway_week3_practice2.py -q  (expect 8 passed)
"""

import pytest


class ServiceDown(Exception):
    pass


class MemberService:
    def __init__(self):
        self.members = {1: {"name": "Asha"}}
        self.calls = 0
        self.down = False

    def get_member(self, member_id):
        self.calls += 1
        if self.down:
            raise ServiceDown("member service down")
        return {"member_id": member_id, "name": self.members[member_id]}

    def health(self):
        return "down" if self.down else "ok"


class ClaimsService:
    def __init__(self):
        self.claims = {"C123": {"member_id": 1, "status": "approved",
                                "provider": "City Clinic"}}
        self.calls = 0
        self.down = False

    def get_claim(self, claim_id):
        self.calls += 1
        if self.down:
            raise ServiceDown("claims service down")
        claim = self.claims[claim_id]
        return {"claim_id": claim_id, "member_id": claim["member_id"],
                "status": claim["status"], "provider": claim["provider"]}

    def health(self):
        return "down" if self.down else "ok"


class ProviderService:
    def __init__(self):
        self.providers = {"City Clinic": {"phone": "555-0100"}}
        self.calls = 0
        self.down = False

    def get_provider(self, name):
        self.calls += 1
        if self.down:
            raise ServiceDown("provider service down")
        return {"name": name, "phone": self.providers[name]["phone"]}

    def health(self):
        return "down" if self.down else "ok"


class ApiGateway:
    """Routing + auth + rate limiting + a circuit breaker, in one place.

    The interview question this answers: "what happens when the
    gateway fails?" - it is a single point of failure, so its own
    failure is a 503 for every route, while a single downstream
    failure is contained (503 for that route only, degraded 200
    when the failed service is enrichment-only).
    """

    VALID_KEY = "test-key-123"
    RATE_LIMIT = 10  # requests per key before 429 (kept above the
    # breaker test's call count so each behaviour is tested alone)
    BREAKER_THRESHOLD = 3  # consecutive claims failures before open

    def __init__(self, members, claims, providers):
        self.members = members
        self.claims = claims
        self.providers = providers
        self.down = False
        self._request_counts = {}
        self._claims_failures = 0
        self.breaker_open = False

    def reset_breaker(self):
        """Simulates the cooldown expiring: half-open, one probe allowed."""
        self.breaker_open = False
        self._claims_failures = 0

    def get_claim_status(self, member_id, claim_id, api_key=None):
        # 1. The gateway itself is down: nothing routes at all.
        if self.down:
            return {"status_code": 503, "error": "gateway unavailable"}
        # 2. Auth runs before any routing: a bad key never touches a service.
        if api_key != self.VALID_KEY:
            return {"status_code": 401, "error": "unauthorized"}
        # 3. Rate limiting runs before routing too.
        count = self._request_counts.get(api_key, 0)
        if count >= self.RATE_LIMIT:
            return {"status_code": 429, "error": "rate limit exceeded",
                    "retry_after_seconds": 60}
        self._request_counts[api_key] = count + 1
        # 4. Circuit breaker: a tripped breaker fails fast, no downstream call.
        if self.breaker_open:
            return {"status_code": 503, "error": "claims unavailable"}
        # 5. Route: member + claim are the core answer.
        try:
            member = self.members.get_member(member_id)
            claim = self.claims.get_claim(claim_id)
        except ServiceDown:
            self._claims_failures += 1
            if self._claims_failures >= self.BREAKER_THRESHOLD:
                self.breaker_open = True
            return {"status_code": 503, "error": "claims unavailable"}
        self._claims_failures = 0
        assert claim["member_id"] == member_id
        # 6. Provider phone is enrichment: its failure degrades, not fails.
        try:
            provider = self.providers.get_provider(claim["provider"])
            phone = provider["phone"]
        except ServiceDown:
            phone = None
        return {"status_code": 200, "member": member["name"],
                "claim_id": claim_id, "status": claim["status"],
                "provider_phone": phone, "degraded": phone is None}

    def unknown_route(self, path, api_key=None):
        """Any path with no route: 404, after auth - same as a real gateway."""
        if self.down:
            return {"status_code": 503, "error": "gateway unavailable"}
        if api_key != self.VALID_KEY:
            return {"status_code": 401, "error": "unauthorized"}
        return {"status_code": 404, "error": f"no route for {path}"}


@pytest.fixture
def gateway():
    return ApiGateway(MemberService(), ClaimsService(), ProviderService())


KEY = ApiGateway.VALID_KEY


def test_gateway_routes_claim_status_happy_path(gateway):
    result = gateway.get_claim_status(1, "C123", api_key=KEY)
    assert result["status_code"] == 200
    assert result["status"] == "approved"
    assert result["provider_phone"] == "555-0100"
    assert result["degraded"] is False


def test_missing_api_key_is_401_and_downstream_never_called(gateway):
    before = (gateway.members.calls, gateway.claims.calls,
              gateway.providers.calls)
    result = gateway.get_claim_status(1, "C123", api_key=None)
    assert result["status_code"] == 401
    after = (gateway.members.calls, gateway.claims.calls,
             gateway.providers.calls)
    assert after == before  # auth runs before routing, not after


def test_unknown_route_is_404(gateway):
    result = gateway.unknown_route("/payments/P99", api_key=KEY)
    assert result["status_code"] == 404
    assert "/payments/P99" in result["error"]


def test_rate_limit_returns_429_after_budget_exhausted(gateway):
    for _ in range(ApiGateway.RATE_LIMIT):
        assert gateway.get_claim_status(1, "C123", api_key=KEY)["status_code"] == 200
    limited = gateway.get_claim_status(1, "C123", api_key=KEY)
    assert limited["status_code"] == 429
    assert limited["retry_after_seconds"] == 60


def test_claims_down_is_503_while_other_services_stay_healthy(gateway):
    gateway.claims.down = True
    result = gateway.get_claim_status(1, "C123", api_key=KEY)
    assert result["status_code"] == 503
    # Failure is contained to the claims route: members still answer.
    assert gateway.members.health() == "ok"
    assert gateway.providers.health() == "ok"


def test_provider_down_still_returns_claim_status_degraded(gateway):
    gateway.providers.down = True
    result = gateway.get_claim_status(1, "C123", api_key=KEY)
    assert result["status_code"] == 200
    assert result["status"] == "approved"
    assert result["degraded"] is True
    assert result["provider_phone"] is None


def test_gateway_down_is_503_for_every_route(gateway):
    gateway.down = True
    assert gateway.get_claim_status(1, "C123", api_key=KEY)["status_code"] == 503
    assert gateway.unknown_route("/claims/C123", api_key=KEY)["status_code"] == 503
    # The gateway is a single point of failure: healthy services behind
    # a dead gateway are unreachable, which is why gateways run HA.


def test_circuit_breaker_opens_after_repeated_claims_failures(gateway):
    gateway.claims.down = True
    for _ in range(ApiGateway.BREAKER_THRESHOLD):
        assert gateway.get_claim_status(1, "C123", api_key=KEY)["status_code"] == 503
    assert gateway.breaker_open is True
    calls_before = gateway.claims.calls
    # Breaker open: fails fast WITHOUT calling the downstream again.
    assert gateway.get_claim_status(1, "C123", api_key=KEY)["status_code"] == 503
    assert gateway.claims.calls == calls_before
    # Cooldown expires, breaker resets, calls flow again once fixed.
    gateway.reset_breaker()
    gateway.claims.down = False
    result = gateway.get_claim_status(1, "C123", api_key=KEY)
    assert result["status_code"] == 200
    assert gateway.claims.calls == calls_before + 1
