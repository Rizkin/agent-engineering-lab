from crm import get_customer


def test_get_customer_returns_entry_for_known_id():
    customer = get_customer("CUST-001")

    assert customer["name"] == "Amara Diallo"


def test_get_customer_reports_miss_for_unknown_id():
    result = get_customer("CUST-999")

    assert result == {"error": "customer not found", "customer_id": "CUST-999"}
