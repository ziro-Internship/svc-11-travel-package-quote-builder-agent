from pathlib import Path

from app.tools.messaging import (
    ApprovalRecord,
    ApprovalRegistry,
    DeliveryStore,
    compute_sha256,
    send_message,
    send_quotation_message,
)


def _create_dummy_pdf(tmp_path: Path, name: str = "QTE001_v1.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4\n% synthetic test quote\n%%EOF\n")
    return path


def test_approved_quotation_mock_delivery(tmp_path: Path):
    pdf = _create_dummy_pdf(tmp_path)
    registry = ApprovalRegistry()
    store = DeliveryStore()
    registry.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path=str(pdf),
            approved_by="agent_reviewer_1",
            document_sha256=compute_sha256(pdf),
        )
    )
    res = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert res["status"] == "sent"
    assert res["simulated"] is True
    assert res["delivered"] is True
    assert res["message_id"].startswith("MOCK-MSG-")


def test_unapproved_and_rejected_quotation_blocked(tmp_path: Path):
    pdf = _create_dummy_pdf(tmp_path)
    registry = ApprovalRegistry()
    store = DeliveryStore()

    unapproved = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert unapproved["status"] == "blocked"
    assert unapproved["delivered"] is False

    registry.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Rejected",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path=str(pdf),
            approved_by="agent_reviewer_1",
        )
    )
    rejected = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert rejected["status"] == "blocked"
    assert rejected["delivered"] is False


def test_outdated_approval_version_and_mismatched_recipient_blocked(tmp_path: Path):
    pdf_v2 = _create_dummy_pdf(tmp_path, "QTE001_v2.pdf")
    registry = ApprovalRegistry()
    store = DeliveryStore()
    registry.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path=str(pdf_v2),
            approved_by="agent_reviewer_1",
        )
    )
    outdated = send_quotation_message(
        quote_id="QTE001",
        quote_version=2,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf_v2,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert outdated["status"] == "blocked"
    assert "does not match" in outdated["error"]

    wrong_recipient = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="OTHER_PERSON_999",
        pdf_path=pdf_v2,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert wrong_recipient["status"] == "blocked"
    assert "recipient" in wrong_recipient["error"].lower()


def test_missing_pdf_rejected(tmp_path: Path):
    registry = ApprovalRegistry()
    store = DeliveryStore()
    missing_pdf = tmp_path / "NO_SUCH_FILE.pdf"
    res = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=missing_pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert res["status"] == "error"
    assert "not found" in res["error"].lower()


def test_provider_failure_handled_without_exposing_credentials(tmp_path: Path):
    pdf = _create_dummy_pdf(tmp_path)
    registry = ApprovalRegistry()
    store = DeliveryStore()
    registry.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path=str(pdf),
            approved_by="agent_reviewer_1",
        )
    )

    def failing_provider(_recipient, _pdf, _text):
        raise RuntimeError("API_KEY=SECRET_DO_NOT_LEAK")

    res = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
        provider=failing_provider,
    )
    assert res["status"] == "failed"
    assert res["delivered"] is False
    assert "SECRET_DO_NOT_LEAK" not in res["error"]


def test_duplicate_delivery_prevented(tmp_path: Path):
    pdf = _create_dummy_pdf(tmp_path)
    registry = ApprovalRegistry()
    store = DeliveryStore()
    registry.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path=str(pdf),
            approved_by="agent_reviewer_1",
        )
    )
    first = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    second = send_quotation_message(
        quote_id="QTE001",
        quote_version=1,
        recipient_id="SYNTHETIC_CUST_001",
        pdf_path=pdf,
        allowed_dir=tmp_path,
        approval_registry=registry,
        delivery_store=store,
    )
    assert first["status"] == "sent"
    assert second["status"] == "duplicate_prevented"
    assert second["duplicate"] is True


def test_starter_send_message_compatibility():
    assert "(demo) message to Asha" in send_message.invoke({"to": "Asha", "text": "hello"})
