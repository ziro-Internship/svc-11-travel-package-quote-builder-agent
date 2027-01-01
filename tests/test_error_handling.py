"""Regression tests for Day 13 centralized error handling and data/tool resilience.

Covers:
- Missing CSV files, empty datasets without headers, and duplicate primary-key detection
- Expired hotel rates and insufficient transport vehicle capacity returning empty results
- Deterministic pricing rejecting NaN, Infinity, negative additional costs, and missing pricing rules
- RAG retriever handling missing and out-of-sync vector indexes
- PDF generator cleaning up partially written files on build failure
- API hiding internal stack traces and returning safe error_code payloads on RAG and LLM failures
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""

from app import api
from app.rag.retriever import TravelDocumentRetriever
from app.tools.database_lookup import load_dataset, lookup_by_id
from app.tools.hotel_search import search_hotel_rates_data
from app.tools.pdf_generator import generate_quote_pdf_data
from app.tools.price_calculator import calc_package_price_data
from app.tools.transport_search import search_transport_rates_data
from scripts.demo_end_to_end import seed_synthetic_dataset


def test_missing_and_malformed_csv_and_duplicate_pk(tmp_path: Path):
    # Missing dataset file
    res = lookup_by_id("hotel_rates", "HR001", data_dir=tmp_path)
    assert res["status"] == "error"
    assert "not found" in res["error"].lower()

    # Empty CSV without header
    (tmp_path / "destinations.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_dataset("destinations", data_dir=tmp_path)

    # Duplicate primary keys detected
    seed_synthetic_dataset(tmp_path)
    dest_file = tmp_path / "destinations.csv"
    lines = dest_file.read_text(encoding="utf-8").strip().splitlines()
    lines.append(lines[1])  # duplicate first data row
    dest_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dup_id = lines[1].split(",")[0]
    dup_res = lookup_by_id("destinations", dup_id, data_dir=tmp_path)
    assert dup_res["status"] == "error"
    assert "duplicate primary key" in dup_res["error"].lower()


def test_hotel_expired_rates_and_transport_insufficient_capacity(tmp_path: Path):
    seed_synthetic_dataset(tmp_path)

    # Dates far outside synthetic rate validity -> empty, never fabricated
    h_res = search_hotel_rates_data(
        destination="Munnar",
        check_in="2099-01-10",
        check_out="2099-01-12",
        adults=2,
        data_dir=tmp_path,
    )
    assert h_res["status"] == "empty"
    assert h_res["results"] == []

    # Group too large for any vehicle -> empty, never fabricated
    t_res = search_transport_rates_data(
        destination="Munnar",
        travellers=99,
        start_date="2027-01-10",
        end_date="2027-01-12",
        data_dir=tmp_path,
    )
    assert t_res["status"] == "empty"
    assert t_res["results"] == []


def test_pricing_rejects_nan_inf_negative_and_missing_rule(tmp_path: Path):
    seed_synthetic_dataset(tmp_path)

    for bad_cost in ("NaN", "Infinity", "-Infinity", -50):
        res = calc_package_price_data(
            hotel_rate_id="HR001",
            transport_rate_id="TR001",
            rule_id="PR001",
            rooms=1,
            nights=2,
            transport_days=3,
            adults=2,
            additional_cost=bad_cost,
            data_dir=tmp_path,
        )
        assert res["status"] == "error"
        assert res["pricing_breakdown"] is None

    # Missing pricing rule
    missing_rule = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR001",
        rule_id="PR_DOES_NOT_EXIST",
        rooms=1,
        nights=2,
        transport_days=3,
        adults=2,
        data_dir=tmp_path,
    )
    assert missing_rule["status"] == "error"
    assert "missing" in missing_rule["error"].lower() or "not" in missing_rule["error"].lower()


def test_rag_handles_missing_and_corrupted_index(tmp_path: Path):
    # Missing index
    r_missing = TravelDocumentRetriever(vector_store_dir=tmp_path / "missing", auto_ingest=False)
    out_missing = r_missing.retrieve("cancellation policy")
    assert out_missing["retrieval_status"] == "index_missing"
    assert out_missing["results"] == []

    # Out-of-sync index (1 vector, 0 chunks)
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    idx = faiss.IndexFlatIP(4)
    idx.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    faiss.write_index(idx, str(corrupt_dir / "index.faiss"))
    (corrupt_dir / "chunks.json").write_text(json.dumps([]), encoding="utf-8")
    (corrupt_dir / "metadata.json").write_text(json.dumps({"embedding_dimension": 4}), encoding="utf-8")

    r_corrupt = TravelDocumentRetriever(vector_store_dir=corrupt_dir, auto_ingest=False)
    out_corrupt = r_corrupt.retrieve("cancellation policy")
    assert out_corrupt["retrieval_status"] == "error"
    assert "out of sync" in out_corrupt["error"].lower()


def test_pdf_generator_cleans_up_partial_file_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    quotation = {
        "quote_id": "QTE-FAIL-01",
        "quote_version": 1,
        "destination": "Munnar",
        "start_date": "2027-01-10",
        "end_date": "2027-01-12",
        "adults": 2,
        "hotel": {"hotel_name": "Test Hotel", "hotel_category": "3-Star", "room_type": "Deluxe"},
        "transport": {"vehicle_type": "Sedan", "seating_capacity": 4, "rate_type": "Per Day"},
        "pricing_breakdown": {"total_price": "15000.00", "currency": "INR"},
    }

    class FailingDoc:
        def __init__(self, filename: str, **_kwargs):
            self._path = Path(filename)

        def build(self, _elements):
            self._path.write_bytes(b"%PDF-partial")
            raise RuntimeError("disk write failed")

    monkeypatch.setattr("app.tools.pdf_generator.SimpleDocTemplate", FailingDoc)
    res = generate_quote_pdf_data(quotation, output_dir=out_dir, allowed_root=out_dir)
    assert res["status"] == "error"
    assert res["pdf_path"] is None
    assert not (out_dir / "QTE-FAIL-01_v1.pdf").exists()


def test_api_hides_internal_stack_traces_and_handles_rag_failure(monkeypatch: pytest.MonkeyPatch):
    client = TestClient(api.app)
    sess = client.post("/api/sessions").json()
    headers = {"X-CSRF-Token": sess["csrf_token"], "X-Session-Token": sess["session_token"]}

    # Simulate unexpected RAG exception -> safe grounded response, no stack trace
    def _boom(_msg: str):
        raise RuntimeError("secret_internal_token=XYZ123")

    monkeypatch.setattr(api, "search_travel_documents_data", _boom)
    resp = client.post(
        "/chat",
        json={"thread_id": sess["thread_id"], "message": "What is the cancellation policy?"},
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "secret_internal_token" not in resp.text
    assert "Traceback" not in resp.text
    assert body["retrieval_status"] == "error"

    # Simulate unexpected LLM provider failure on chat -> HTTP 502 with error_code
    class DummyModelNotFoundError(RuntimeError):
        pass

    def _llm_boom(_state, _cfg):
        raise DummyModelNotFoundError("API key AIzaSecret leaked")

    monkeypatch.setattr(api.travel_graph, "invoke", _llm_boom)
    resp2 = client.post(
        "/chat",
        json={"thread_id": sess["thread_id"], "message": "Plan a trip to Munnar."},
        headers=headers,
    )
    assert resp2.status_code == 502
    assert resp2.json()["error_code"] == "LLM_PROVIDER_ERROR"
    assert "AIzaSecret" not in resp2.text
    assert "Traceback" not in resp2.text
