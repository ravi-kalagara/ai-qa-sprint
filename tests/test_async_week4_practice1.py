"""Week 4, Day 1 - Sync vs async: REST vs Kafka / RabbitMQ.

Same world as Diagram #1 (Member / Claims / Provider), now as an
order -> payment -> notification flow running over a message broker
instead of direct REST calls. The plan item is "sync vs async,
detailed: REST vs Kafka/RabbitMQ - producer, consumer, topics,
partitions, queues, exchanges, dead-letter queues, at-least-once vs
exactly-once; testing angles: ordering, duplicate delivery, consumer
lag, poison messages. Output: one async test matrix for an order ->
payment -> notification flow."

Runs fully offline: the broker is a small in-process model (topics
with partitions, a queue, a dead-letter queue, consumer offsets), so
a test can prove redelivery, dedup and DLQ behaviour instead of
trusting a real Kafka cluster.

Run: pytest tests/test_async_week4_practice1.py -q  (expect 8 passed)
"""

import zlib

import pytest


def partition_for(key, num_partitions):
    """Stable partition assignment: same key -> same partition, always.

    Real Kafka uses a murmur hash of the key; the point here is the
    property, not the algorithm: deterministic, so ordering holds.
    """
    return zlib.crc32(key.encode()) % num_partitions


class Message:
    def __init__(self, key, payload):
        self.key = key
        self.payload = payload
        self.attempts = 0
        self.headers = {}


class Topic:
    """A Kafka-style topic: append-only partitions, one consumer group
    reads each partition in order. Publishing is fire-and-forget for
    the producer - it never waits for the consumer."""

    def __init__(self, name, num_partitions=3):
        self.name = name
        self.partitions = [[] for _ in range(num_partitions)]

    def publish(self, key, payload):
        partition = partition_for(key, len(self.partitions))
        msg = Message(key, payload)
        self.partitions[partition].append(msg)
        return partition, msg

    def lag(self, offsets):
        """Messages published but not yet committed, per partition."""
        return sum(len(p) - offsets[i]
                   for i, p in enumerate(self.partitions))


class DeadLetterQueue:
    def __init__(self):
        self.messages = []

    def send(self, msg, reason):
        msg.headers["dlq_reason"] = reason
        self.messages.append(msg)


class Consumer:
    """At-least-once consumer: an offset is committed only after the
    handler succeeds. A crash before commit means the same message is
    delivered again - duplicates are the consumer's problem, solved
    here with an idempotency-key store (exactly-once *effect*)."""

    def __init__(self, topic, dlq, max_attempts=3):
        self.topic = topic
        self.dlq = dlq
        self.max_attempts = max_attempts
        self.offsets = [0] * len(topic.partitions)
        self.processed = []          # every handler invocation
        self.idempotency_keys = set()

    def consume_one(self, partition, handler, dedup=False):
        """Process the next uncommitted message on one partition.
        Returns True if a message was attempted, False if none pending."""
        if self.offsets[partition] >= len(self.topic.partitions[partition]):
            return False
        msg = self.topic.partitions[partition][
            self.offsets[partition]]
        if dedup and msg.payload.get("idempotency_key") \
                in self.idempotency_keys:
            # Duplicate delivery, already applied: skip the side effect
            # but commit so it is never delivered again.
            self.offsets[partition] += 1
            return True
        try:
            handler(msg)
        except Exception as exc:  # noqa: BLE001 - the broker retries all
            msg.attempts += 1
            if msg.attempts >= self.max_attempts:
                self.dlq.send(msg, f"{type(exc).__name__}: {exc}")
                self.offsets[partition] += 1
            # Otherwise: offset stays put, so the message is redelivered.
            return True
        self.processed.append(msg)
        if msg.payload.get("idempotency_key"):
            self.idempotency_keys.add(msg.payload["idempotency_key"])
        self.offsets[partition] += 1
        return True

    def consume_all(self, handler, dedup=False):
        for partition in range(len(self.topic.partitions)):
            while self.consume_one(partition, handler, dedup=dedup):
                pass


# The async test matrix the plan asks for: order -> payment ->
# notification, one row per testing angle, each row mapped to a test.
ASYNC_TEST_MATRIX = [
    {"angle": "ordering",
     "case": "3 events, same order key",
     "expect": "same partition, processed in publish order",
     "test": "test_same_key_same_partition_ordering"},
    {"angle": "ordering",
     "case": "many distinct order keys",
     "expect": "spread across partitions, processed in parallel",
     "test": "test_different_keys_spread_across_partitions"},
    {"angle": "duplicate delivery",
     "case": "consumer crashes before commit",
     "expect": "message redelivered; side effect runs twice",
     "test": "test_at_least_once_redelivers_after_crash"},
    {"angle": "duplicate delivery",
     "case": "same crash, idempotency key set",
     "expect": "payment charged exactly once",
     "test": "test_exactly_once_via_idempotency_key"},
    {"angle": "poison message",
     "case": "handler always fails",
     "expect": "DLQ after 3 attempts, payload intact",
     "test": "test_poison_message_goes_to_dlq_after_retries"},
    {"angle": "poison message",
     "case": "poison message ahead of a good one",
     "expect": "good message still processed",
     "test": "test_dlq_does_not_block_later_messages"},
    {"angle": "consumer lag",
     "case": "5 published while consumer paused",
     "expect": "lag 5, then drains to 0",
     "test": "test_consumer_lag_grows_and_drains"},
    {"angle": "end-to-end chain",
     "case": "order -> payment -> notification",
     "expect": "each step exactly once, in chain order",
     "test": "test_order_payment_notification_chain"},
]


def make_order_payload(order_id, amount=99.0):
    return {"order_id": order_id, "amount": amount,
            "idempotency_key": f"pay-{order_id}"}


# --- ordering -------------------------------------------------------


def test_same_key_same_partition_ordering():
    topic = Topic("orders", num_partitions=3)
    partitions = [topic.publish("order-42", {"seq": i})[0]
                  for i in range(3)]
    assert len(set(partitions)) == 1, "same key must stay on one partition"
    stored = topic.partitions[partitions[0]]
    assert [m.payload["seq"] for m in stored] == [0, 1, 2]


def test_different_keys_spread_across_partitions():
    topic = Topic("orders", num_partitions=3)
    used = {topic.publish(f"order-{i}", {})[0] for i in range(30)}
    assert len(used) > 1, "distinct keys should use more than one partition"


# --- duplicate delivery ---------------------------------------------


def test_at_least_once_redelivers_after_crash():
    topic = Topic("orders")
    dlq = DeadLetterQueue()
    consumer = Consumer(topic, dlq)
    partition, _ = topic.publish("order-7", make_order_payload("order-7"))
    charges = []

    def flaky_handler(msg):
        charges.append(msg.payload["order_id"])
        if len(charges) == 1:
            raise RuntimeError("crashed before commit")

    consumer.consume_one(partition, flaky_handler)
    consumer.consume_one(partition, flaky_handler)
    # At-least-once: the crash cost us a duplicate charge. This is the
    # bug the idempotency test below fixes - never hide it with a retry.
    assert charges == ["order-7", "order-7"]
    assert consumer.offsets[partition] == 1


def test_exactly_once_via_idempotency_key():
    topic = Topic("orders")
    dlq = DeadLetterQueue()
    consumer = Consumer(topic, dlq)
    partition, _ = topic.publish("order-7", make_order_payload("order-7"))
    charges = []

    def flaky_handler(msg):
        charges.append(msg.payload["order_id"])
        # The payment service stores the idempotency key in the SAME
        # write as the charge - that atomic pair is what makes dedup
        # work. A key recorded only on success would miss a crash
        # that happens after charging but before commit.
        consumer.idempotency_keys.add(msg.payload["idempotency_key"])
        if len(charges) == 1:
            raise RuntimeError("crashed before commit")

    consumer.consume_one(partition, flaky_handler, dedup=True)
    consumer.consume_one(partition, flaky_handler, dedup=True)
    assert charges == ["order-7"], "idempotency key: charge exactly once"
    assert consumer.offsets[partition] == 1


# --- poison messages / DLQ ------------------------------------------


def test_poison_message_goes_to_dlq_after_retries():
    topic = Topic("orders")
    dlq = DeadLetterQueue()
    consumer = Consumer(topic, dlq, max_attempts=3)
    partition, _ = topic.publish("order-9", {"order_id": "order-9",
                                             "amount": "not-a-number"})

    def always_fails(msg):
        raise ValueError("bad amount, cannot charge")

    for _ in range(3):
        consumer.consume_one(partition, always_fails)
    assert len(dlq.messages) == 1
    dead = dlq.messages[0]
    assert dead.payload["order_id"] == "order-9"
    assert dead.attempts == 3
    assert "ValueError" in dead.headers["dlq_reason"]
    assert consumer.offsets[partition] == 1


def test_dlq_does_not_block_later_messages():
    topic = Topic("orders")
    dlq = DeadLetterQueue()
    consumer = Consumer(topic, dlq, max_attempts=3)
    partition, _ = topic.publish("order-9", {"order_id": "order-9"})
    topic.publish("order-9", {"order_id": "order-10"})
    seen = []

    def handler(msg):
        if msg.payload["order_id"] == "order-9":
            raise ValueError("poison")
        seen.append(msg.payload["order_id"])

    # 3 attempts move the poison message to the DLQ, then the good one
    # on the same partition is still reached.
    for _ in range(4):
        consumer.consume_one(partition, handler)
    assert seen == ["order-10"]
    assert len(dlq.messages) == 1


# --- consumer lag ----------------------------------------------------


def test_consumer_lag_grows_and_drains():
    topic = Topic("orders")
    dlq = DeadLetterQueue()
    consumer = Consumer(topic, dlq)
    for i in range(5):
        topic.publish(f"order-{i}", {"order_id": f"order-{i}"})
    assert topic.lag(consumer.offsets) == 5
    consumer.consume_all(lambda msg: None)
    assert topic.lag(consumer.offsets) == 0
    assert len(consumer.processed) == 5


# --- end-to-end chain -------------------------------------------------


def test_order_payment_notification_chain():
    """Order placed -> payment charged -> notification sent, each step
    exactly once and in chain order. This is the async version of the
    Week 3 gateway happy path: no service calls another directly, each
    step is an event on a topic."""
    orders = Topic("orders")
    payments = Topic("payments")
    notifications = Topic("notifications")
    dlq = DeadLetterQueue()
    order_consumer = Consumer(orders, dlq)
    payment_consumer = Consumer(payments, dlq)
    notify_consumer = Consumer(notifications, dlq)
    charged, notified = [], []

    def charge_payment(msg):
        charged.append(msg.payload["order_id"])
        payments.publish(msg.key, {"order_id": msg.payload["order_id"],
                                   "status": "paid",
                                   "idempotency_key":
                                       f"notify-{msg.payload['order_id']}"})

    def send_notification(msg):
        notified.append((msg.payload["order_id"],
                         msg.payload["status"]))

    orders.publish("order-1", make_order_payload("order-1"))
    order_consumer.consume_all(charge_payment, dedup=True)
    payment_consumer.consume_all(send_notification, dedup=True)
    notify_consumer.consume_all(lambda msg: None)
    assert charged == ["order-1"]
    assert notified == [("order-1", "paid")]
    assert orders.lag(order_consumer.offsets) == 0
    assert payments.lag(payment_consumer.offsets) == 0
    assert dlq.messages == []
