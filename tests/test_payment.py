from app.tools.messaging import ApprovalRecord, ApprovalRegistry
from app.tools.payment import PaymentStore, create_payment_link_data, get_payment_status_data


def _registry_with_payment_approval(
    *,
    quote_id: str = "QTE001",
    version: int = 1,
    total_price: str = "46546.50",
    payment_approved: bool = True,
) -> ApprovalRegistry:
    reg = ApprovalRegistry()
    reg.record(
        ApprovalRecord(
            quote_id=quote_id,
            approved_version=version,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path="outputs/QTE001_v1.pdf",
            approved_by="manager_1",
            total_price=total_price,
            currency="INR",
            payment_approved=payment_approved,
        )
    )
    return reg


def test_valid_mock_payment_request_matches_approved_amount():
    reg = _registry_with_payment_approval(total_price="46546.50")
    store = PaymentStore()
    res = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        currency="INR",
        approval_registry=reg,
        payment_store=store,
    )
    assert res["status"] == "pending"
    assert res["simulated"] is True
    assert res["amount"] == "46546.50"
    assert res["currency"] == "INR"
    assert res["payment_url"] is None
    assert res["is_live_url"] is False
    assert res["payment_reference"].startswith("MOCK-PAY-QTE001-v1-")

    status_res = get_payment_status_data(res["payment_reference"], payment_store=store)
    assert status_res["status"] == "pending"


def test_unapproved_payment_request_blocked():
    empty_reg = ApprovalRegistry()
    store = PaymentStore()
    no_approval = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        approval_registry=empty_reg,
        payment_store=store,
    )
    assert no_approval["status"] == "blocked"

    # Message approved, but separate payment authorization NOT granted
    msg_only_reg = _registry_with_payment_approval(payment_approved=False)
    blocked = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        approval_registry=msg_only_reg,
        payment_store=store,
    )
    assert blocked["status"] == "blocked"
    assert "separate" in blocked["error"].lower()


def test_invalid_or_mismatched_amount_rejected():
    reg = _registry_with_payment_approval(total_price="-100.00")
    store = PaymentStore()
    neg = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        approval_registry=reg,
        payment_store=store,
    )
    assert neg["status"] == "error"

    valid_reg = _registry_with_payment_approval(total_price="46546.50")
    mismatch = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        expected_amount="1000.00",
        approval_registry=valid_reg,
        payment_store=store,
    )
    assert mismatch["status"] == "error"
    assert "mismatch" in mismatch["error"].lower()

    bad_curr = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        currency="USD",
        approval_registry=valid_reg,
        payment_store=store,
    )
    assert bad_curr["status"] == "error"


def test_duplicate_payment_request_prevented():
    reg = _registry_with_payment_approval(total_price="46546.50")
    store = PaymentStore()
    first = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        approval_registry=reg,
        payment_store=store,
    )
    second = create_payment_link_data(
        quote_id="QTE001",
        quote_version=1,
        approval_registry=reg,
        payment_store=store,
    )
    assert first["payment_reference"] == second["payment_reference"]
    assert second["duplicate"] is True
