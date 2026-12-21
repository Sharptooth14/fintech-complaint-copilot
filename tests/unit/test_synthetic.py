import re
from collections import Counter

import pytest

from datagen.synthetic import AS_OF, PER_SCENARIO, SCENARIOS, generate, txn_id_for


@pytest.fixture(scope="module")
def small():
    return generate(n_customers=60)


def test_generation_is_deterministic(small):
    again = generate(n_customers=60)
    assert again.customers == small.customers
    assert again.transactions == small.transactions
    assert again.scenarios == small.scenarios


def test_scenarios_do_not_depend_on_dataset_size(small):
    assert generate(n_customers=10).scenarios == small.scenarios


def test_id_formats(small):
    assert all(re.fullmatch(r"CUST-\d{6}", c.customer_id) for c in small.customers)
    assert all(re.fullmatch(r"TXN-[0-9A-F]{10}", t.txn_id) for t in small.transactions)
    ids = [t.txn_id for t in small.transactions]
    assert len(ids) == len(set(ids))


def test_txn_id_mapping_is_injective():
    ids = {txn_id_for(i) for i in range(1, 50_000)}
    assert len(ids) == 49_999


def test_every_scenario_planted(small):
    counts = Counter(s["scenario"] for s in small.scenarios)
    assert counts == dict.fromkeys(SCENARIOS, PER_SCENARIO)
    by_id = {t.txn_id: t for t in small.transactions}
    for s in small.scenarios:
        assert all(t in by_id for t in s["txn_ids"])
        assert s["customer_id"].startswith("CUST-9")


def test_failed_transfer_scenario_has_no_reversal(small):
    reversed_ids = {t.related_txn_id for t in small.transactions if t.related_txn_id}
    for s in small.scenarios:
        if s["scenario"] == "failed_transfer_not_reversed":
            assert s["txn_ids"][0] not in reversed_ids


def test_duplicate_charges_match(small):
    by_id = {t.txn_id: t for t in small.transactions}
    for s in small.scenarios:
        if s["scenario"] == "duplicate_card_charge":
            a, b = (by_id[t] for t in s["txn_ids"])
            assert (a.amount_usd, a.merchant) == (b.amount_usd, b.merchant)
            assert 0 < (b.ts - a.ts).total_seconds() <= 180


def test_timestamps_within_window(small):
    assert all(t.ts <= AS_OF for t in small.transactions)


def test_failure_rate_near_three_percent():
    data = generate(n_customers=300)
    c = Counter(t.status for t in data.transactions)
    share = (c["failed"] + c["reversed"]) / len(data.transactions)
    assert 0.02 <= share <= 0.04
