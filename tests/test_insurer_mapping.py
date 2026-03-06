"""Tests for insurer export mapping."""

from backend.data.insurer_mapping import InsurerTrainingMapper, MappingConfig


def _build_mapper() -> InsurerTrainingMapper:
    config = MappingConfig.from_dict(
        {
            "field_map": {
                "claim_id": "claim.claim_id",
                "policy_number": "claim.policy_number",
                "claim_date": "claim.loss_date",
                "reported_date": "claim.reported_date",
                "claim_type": "claim.claim_type_code",
                "status": "claim.status_code",
                "amount": "claim.amount",
                "estimated_damage": "claim.estimated_damage",
                "driver.driver_id": "driver.driver_id",
                "driver.license_number": "driver.license_number",
                "driver.risk_score": "driver.risk_score",
                "driver.claims_count": "driver.prior_claims_count",
                "vehicle.vehicle_id": "vehicle.vehicle_id",
                "vehicle.vin": "vehicle.vin",
                "vehicle.make": "vehicle.make",
                "vehicle.model": "vehicle.model",
                "vehicle.year": "vehicle.year",
                "location.city": "location.city",
                "location.state": "location.state",
                "repair_shop.shop_id": "vendor.shop_id",
                "repair_shop.name": "vendor.name"
            },
            "defaults": {
                "status": "pending",
                "claim_type": "other",
                "driver.risk_score": 0.0,
                "driver.claims_count": 0
            },
            "claim_type_map": {
                "auto_collision": "collision",
                "collision": "collision"
            },
            "status_map": {
                "open": "pending",
                "paid": "paid",
                "siu_review": "under_investigation"
            },
            "pii_tokenize_fields": [
                "driver.license_number",
                "vehicle.vin",
                "witnesses.contact_info"
            ],
            "labels": {
                "confirmed_field": "labels.confirmed_fraud",
                "confirmed_positive_values": ["1", "true"],
                "siu_field": "labels.siu_outcome",
                "siu_positive_values": ["fraud_ring"],
                "denial_reason_field": "labels.denial_reason",
                "denial_reason_positive_values": ["misrepresentation"],
                "suspicious_flag_field": "labels.suspicious_flag",
                "suspicious_positive_values": ["1", "true"],
                "negative_field": "labels.outcome",
                "negative_values": ["paid", "closed_clean"],
                "maturity_field": "labels.days_since_close",
                "min_maturity_days": 90
            },
            "witness_field_map": {
                "witness_id": "witness.witness_id",
                "contact_info": "witness.contact_info",
                "relationship": "witness.relationship"
            }
        }
    )
    return InsurerTrainingMapper(config)


def test_map_rows_groups_joined_rows_and_derives_confirmed_label():
    mapper = _build_mapper()
    rows = [
        {
            "claim": {
                "claim_id": "CLM-001",
                "policy_number": "POL-001",
                "loss_date": "2024-01-15T10:00:00",
                "reported_date": "2024-01-16T12:00:00",
                "claim_type_code": "auto_collision",
                "status_code": "siu_review",
                "amount": "12500.50",
                "estimated_damage": "9800.10"
            },
            "driver": {
                "driver_id": "DRV-001",
                "license_number": "ABC12345",
                "risk_score": "0.45",
                "prior_claims_count": "4"
            },
            "vehicle": {
                "vehicle_id": "VEH-001",
                "vin": "VIN-001",
                "make": "Honda",
                "model": "Accord",
                "year": "2020"
            },
            "location": {
                "city": "New York",
                "state": "NY"
            },
            "vendor": {
                "shop_id": "SHOP-001",
                "name": "Repair Hub"
            },
            "witness": {
                "witness_id": "WIT-001",
                "contact_info": "w1@example.com",
                "relationship": "bystander"
            },
            "labels": {
                "confirmed_fraud": "1",
                "siu_outcome": "",
                "denial_reason": "",
                "suspicious_flag": "1",
                "outcome": "open",
                "days_since_close": "0"
            }
        },
        {
            "claim": {
                "claim_id": "CLM-001",
                "policy_number": "POL-001",
                "loss_date": "2024-01-15T10:00:00",
                "reported_date": "2024-01-16T12:00:00",
                "claim_type_code": "auto_collision",
                "status_code": "siu_review",
                "amount": "12500.50",
                "estimated_damage": "9800.10"
            },
            "driver": {
                "driver_id": "DRV-001",
                "license_number": "ABC12345",
                "risk_score": "0.45",
                "prior_claims_count": "4"
            },
            "vehicle": {
                "vehicle_id": "VEH-001",
                "vin": "VIN-001",
                "make": "Honda",
                "model": "Accord",
                "year": "2020"
            },
            "location": {
                "city": "New York",
                "state": "NY"
            },
            "vendor": {
                "shop_id": "SHOP-001",
                "name": "Repair Hub"
            },
            "witness": {
                "witness_id": "WIT-002",
                "contact_info": "w2@example.com",
                "relationship": "passenger"
            },
            "labels": {
                "confirmed_fraud": "1",
                "siu_outcome": "",
                "denial_reason": "",
                "suspicious_flag": "1",
                "outcome": "open",
                "days_since_close": "0"
            }
        }
    ]

    claims, summary = mapper.map_rows(rows)

    assert len(claims) == 1
    claim = claims[0]
    assert claim["claim_id"] == "CLM-001"
    assert claim["claim_type"] == "collision"
    assert claim["status"] == "under_investigation"
    assert claim["amount"] == 12500.50
    assert claim["fraud_label"] == 1
    assert claim["label_source"] == "confirmed"
    assert claim["label_confidence"] == 1.0
    assert len(claim["witnesses"]) == 2
    assert claim["driver"]["license_number"] != "ABC12345"
    assert claim["vehicle"]["vin"] != "VIN-001"
    assert summary.output_claims == 1
    assert summary.label_source_counts["confirmed"] == 1


def test_map_rows_excludes_ambiguous_and_keeps_clean_negative():
    mapper = _build_mapper()
    rows = [
        {
            "claim": {
                "claim_id": "CLM-NEG",
                "policy_number": "POL-NEG",
                "loss_date": "2024-01-20T10:00:00",
                "reported_date": "2024-01-21T12:00:00",
                "claim_type_code": "collision",
                "status_code": "paid",
                "amount": "5000"
            },
            "driver": {"driver_id": "DRV-NEG"},
            "vehicle": {"vehicle_id": "VEH-NEG"},
            "location": {"city": "Dallas", "state": "TX"},
            "labels": {
                "confirmed_fraud": "0",
                "siu_outcome": "",
                "denial_reason": "",
                "suspicious_flag": "0",
                "outcome": "paid",
                "days_since_close": "120"
            }
        },
        {
            "claim": {
                "claim_id": "CLM-AMB",
                "policy_number": "POL-AMB",
                "loss_date": "2024-01-20T10:00:00",
                "reported_date": "2024-01-21T12:00:00",
                "claim_type_code": "collision",
                "status_code": "open",
                "amount": "7000"
            },
            "driver": {"driver_id": "DRV-AMB"},
            "vehicle": {"vehicle_id": "VEH-AMB"},
            "location": {"city": "Austin", "state": "TX"},
            "labels": {
                "confirmed_fraud": "0",
                "siu_outcome": "",
                "denial_reason": "",
                "suspicious_flag": "1",
                "outcome": "open",
                "days_since_close": "10"
            }
        }
    ]

    claims, summary = mapper.map_rows(rows)

    assert len(claims) == 1
    assert claims[0]["claim_id"] == "CLM-NEG"
    assert claims[0]["fraud_label"] == 0
    assert claims[0]["label_source"] == "weak"
    assert summary.excluded_unlabeled == 1
