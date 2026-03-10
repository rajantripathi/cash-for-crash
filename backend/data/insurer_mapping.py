"""
Insurer export to training-schema mapping utilities.

Transforms denormalized insurer claim exports into the claim-centric JSON
shape consumed by the Ghost Network graph builder and training pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from backend.data.loader import ClaimDataLoader
from backend.data.schema import hash_sensitive_value

logger = logging.getLogger(__name__)


TARGET_REQUIRED_FIELDS = [
    "claim_id",
    "policy_number",
    "claim_date",
    "claim_type",
    "amount",
]


def _normalize_path(path: str) -> str:
    """Normalize a config path."""
    return path.strip()


def _get_by_path(record: Dict[str, Any], path: Optional[str]) -> Any:
    """Read a dotted-path value from a record."""
    if not path:
        return None

    normalized = _normalize_path(path)
    if normalized in record:
        return record[normalized]

    current: Any = record
    for part in normalized.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _set_by_path(record: Dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted-path value in a record."""
    current = record
    parts = _normalize_path(path).split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def _first_non_empty(values: Sequence[Any]) -> Any:
    """Return the first non-empty value."""
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _normalize_string(value: Any) -> Optional[str]:
    """Convert a value to a stripped string or None."""
    if value in (None, ""):
        return None
    return str(value).strip()


def _parse_datetime(value: Any) -> Optional[str]:
    """Convert a date/datetime-like value to ISO-8601 string."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time()).isoformat()

    text = str(value).strip()
    if not text:
        return None

    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return text


def _parse_float(value: Any) -> Optional[float]:
    """Convert a value to float."""
    if value in (None, ""):
        return None
    return float(value)


def _parse_int(value: Any) -> Optional[int]:
    """Convert a value to int."""
    if value in (None, ""):
        return None
    return int(float(value))


def _normalize_boolish(value: Any) -> str:
    """Normalize values for boolean-ish comparisons."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip().lower()


def _parse_jsonish(value: Any) -> Any:
    """Parse a JSON string if needed."""
    if isinstance(value, (dict, list)):
        return value
    if value in (None, ""):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return None
    return None


@dataclass
class LabelingConfig:
    """Configuration for confirmed and weak-label derivation."""

    confirmed_field: Optional[str] = None
    confirmed_positive_values: List[str] = field(default_factory=list)
    siu_field: Optional[str] = None
    siu_positive_values: List[str] = field(default_factory=list)
    denial_reason_field: Optional[str] = None
    denial_reason_positive_values: List[str] = field(default_factory=list)
    suspicious_flag_field: Optional[str] = None
    suspicious_positive_values: List[str] = field(default_factory=lambda: ["1", "true", "y", "yes"])
    negative_field: Optional[str] = None
    negative_values: List[str] = field(default_factory=list)
    maturity_field: Optional[str] = None
    min_maturity_days: int = 90
    weak_positive_confidence: float = 0.8
    weak_negative_confidence: float = 0.6

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "LabelingConfig":
        """Create labeling config from dictionary."""
        if not data:
            return cls()
        return cls(**data)


@dataclass
class MappingConfig:
    """Top-level mapping configuration."""

    field_map: Dict[str, str]
    defaults: Dict[str, Any] = field(default_factory=dict)
    claim_type_map: Dict[str, str] = field(default_factory=dict)
    status_map: Dict[str, str] = field(default_factory=dict)
    pii_tokenize_fields: List[str] = field(default_factory=list)
    labels: LabelingConfig = field(default_factory=LabelingConfig)
    witness_list_field: Optional[str] = None
    witness_field_map: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MappingConfig":
        """Create config from a dictionary."""
        return cls(
            field_map=data.get("field_map", {}),
            defaults=data.get("defaults", {}),
            claim_type_map=data.get("claim_type_map", {}),
            status_map=data.get("status_map", {}),
            pii_tokenize_fields=data.get("pii_tokenize_fields", []),
            labels=LabelingConfig.from_dict(data.get("labels")),
            witness_list_field=data.get("witness_list_field"),
            witness_field_map=data.get("witness_field_map", {}),
        )


@dataclass
class MappingSummary:
    """Summary of a mapping run."""

    input_rows: int = 0
    output_claims: int = 0
    excluded_unlabeled: int = 0
    excluded_invalid: int = 0
    label_source_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert summary to dictionary."""
        return {
            "input_rows": self.input_rows,
            "output_claims": self.output_claims,
            "excluded_unlabeled": self.excluded_unlabeled,
            "excluded_invalid": self.excluded_invalid,
            "label_source_counts": self.label_source_counts,
        }


class InsurerTrainingMapper:
    """Maps insurer export rows into training claim records."""

    def __init__(self, config: MappingConfig):
        self.config = config

    @classmethod
    def from_file(cls, path: str | Path) -> "InsurerTrainingMapper":
        """Create mapper from JSON config file."""
        with open(path, "r", encoding="utf-8") as handle:
            config = MappingConfig.from_dict(json.load(handle))
        return cls(config)

    def map_rows(
        self,
        rows: Sequence[Dict[str, Any]],
        exclude_unlabeled: bool = True,
    ) -> tuple[List[Dict[str, Any]], MappingSummary]:
        """Map joined insurer export rows to training claims."""
        grouped_rows: Dict[str, List[Dict[str, Any]]] = {}
        claim_id_source = self.config.field_map.get("claim_id")
        if not claim_id_source:
            raise ValueError("Mapping config must define field_map.claim_id")

        summary = MappingSummary(input_rows=len(rows))

        for row in rows:
            claim_id = _normalize_string(_get_by_path(row, claim_id_source))
            if not claim_id:
                summary.excluded_invalid += 1
                continue
            grouped_rows.setdefault(claim_id, []).append(row)

        mapped_claims: List[Dict[str, Any]] = []
        for claim_rows in grouped_rows.values():
            mapped = self._map_claim_group(claim_rows, exclude_unlabeled, summary)
            if mapped is not None:
                mapped_claims.append(mapped)

        summary.output_claims = len(mapped_claims)
        return mapped_claims, summary

    def load_and_map(
        self,
        input_path: str | Path,
        exclude_unlabeled: bool = True,
    ) -> tuple[List[Dict[str, Any]], MappingSummary]:
        """Load an input file and map it to training claims."""
        loader = ClaimDataLoader()
        input_path = Path(input_path)
        suffix = input_path.suffix.lower()

        if suffix == ".json":
            rows = loader.from_json(input_path)
        elif suffix == ".jsonl":
            rows = loader.from_jsonl(input_path)
        elif suffix == ".csv":
            rows = loader.from_csv(input_path)
        else:
            raise ValueError(f"Unsupported input format: {input_path}")

        return self.map_rows(rows, exclude_unlabeled=exclude_unlabeled)

    def _map_claim_group(
        self,
        claim_rows: Sequence[Dict[str, Any]],
        exclude_unlabeled: bool,
        summary: MappingSummary,
    ) -> Optional[Dict[str, Any]]:
        """Map one claim group, potentially aggregated across several joined rows."""
        claim: Dict[str, Any] = {"witnesses": []}

        for target_path, source_path in self.config.field_map.items():
            values = [_get_by_path(row, source_path) for row in claim_rows]
            value = _first_non_empty(values)
            if value is None and target_path in self.config.defaults:
                value = self.config.defaults[target_path]
            normalized = self._normalize_field(target_path, value, claim_rows)
            if normalized is not None:
                _set_by_path(claim, target_path, normalized)

        self._apply_defaults(claim)
        self._tokenize_sensitive_fields(claim)
        self._attach_witnesses(claim, claim_rows)

        label = self._derive_label(claim_rows)
        if label is None:
            if exclude_unlabeled:
                summary.excluded_unlabeled += 1
                return None
            claim["fraud_label"] = None
            claim["label_source"] = "unlabeled"
            claim["label_confidence"] = 0.0
        else:
            claim.update(label)
            source = label["label_source"]
            summary.label_source_counts[source] = summary.label_source_counts.get(source, 0) + 1

        if not self._is_valid_claim(claim):
            summary.excluded_invalid += 1
            return None

        return claim

    def _normalize_field(
        self,
        target_path: str,
        value: Any,
        claim_rows: Sequence[Dict[str, Any]],
    ) -> Any:
        """Normalize a field for output."""
        if value is None:
            if target_path == "driver.age":
                return self._derive_driver_age(claim_rows)
            return None

        if target_path in ("claim_date", "reported_date"):
            return _parse_datetime(value)
        if target_path in ("amount", "estimated_damage"):
            parsed = _parse_float(value)
            if parsed is None:
                return None
            if parsed < 0:
                return None
            return parsed
        if target_path == "driver.age":
            parsed_age = _parse_int(value)
            if parsed_age is not None:
                return parsed_age
            return self._derive_driver_age(claim_rows)
        if target_path in ("driver.claims_count", "vehicle.year"):
            return _parse_int(value)
        if target_path == "driver.risk_score":
            return _parse_float(value) or 0.0
        if target_path == "claim_type":
            return self._normalize_enum_value(value, self.config.claim_type_map, default="other")
        if target_path == "status":
            return self._normalize_enum_value(value, self.config.status_map, default="pending")
        return value

    def _normalize_enum_value(
        self,
        value: Any,
        enum_map: Dict[str, str],
        default: str,
    ) -> str:
        """Normalize an enum-like value with fallback."""
        text = _normalize_boolish(value)
        if not text:
            return default
        return enum_map.get(text, text if text in enum_map.values() else default)

    def _derive_driver_age(self, claim_rows: Sequence[Dict[str, Any]]) -> Optional[int]:
        """Derive age from date of birth if configured."""
        dob_path = self.config.field_map.get("_driver_date_of_birth")
        claim_date_path = self.config.field_map.get("claim_date")
        if not dob_path or not claim_date_path:
            return None

        dob = _first_non_empty([_get_by_path(row, dob_path) for row in claim_rows])
        claim_date = _first_non_empty([_get_by_path(row, claim_date_path) for row in claim_rows])
        if not dob or not claim_date:
            return None

        try:
            dob_dt = datetime.fromisoformat(str(dob).replace("Z", "+00:00")).date()
            claim_dt = datetime.fromisoformat(str(claim_date).replace("Z", "+00:00")).date()
        except ValueError:
            return None

        years = claim_dt.year - dob_dt.year - (
            (claim_dt.month, claim_dt.day) < (dob_dt.month, dob_dt.day)
        )
        return max(years, 0)

    def _apply_defaults(self, claim: Dict[str, Any]) -> None:
        """Fill missing fields using config defaults."""
        for path, value in self.config.defaults.items():
            if _get_by_path(claim, path) in (None, ""):
                _set_by_path(claim, path, value)

        if "witnesses" not in claim:
            claim["witnesses"] = []

    def _tokenize_sensitive_fields(self, claim: Dict[str, Any]) -> None:
        """Tokenize selected fields in the final training artifact."""
        for path in self.config.pii_tokenize_fields:
            value = _get_by_path(claim, path)
            text = _normalize_string(value)
            if text:
                _set_by_path(claim, path, hash_sensitive_value(text, salt=path))

    def _attach_witnesses(
        self,
        claim: Dict[str, Any],
        claim_rows: Sequence[Dict[str, Any]],
    ) -> None:
        """Attach witness data from either a list field or row fields."""
        witnesses: List[Dict[str, Any]] = []
        seen_ids = set()

        if self.config.witness_list_field:
            for row in claim_rows:
                parsed = _parse_jsonish(_get_by_path(row, self.config.witness_list_field))
                if isinstance(parsed, list):
                    for witness in parsed:
                        mapped = self._normalize_witness_dict(witness)
                        witness_id = mapped.get("witness_id") or mapped.get("contact_info")
                        if witness_id and witness_id not in seen_ids:
                            seen_ids.add(witness_id)
                            witnesses.append(mapped)

        if self.config.witness_field_map:
            for row in claim_rows:
                mapped: Dict[str, Any] = {}
                for target_key, source_path in self.config.witness_field_map.items():
                    value = _get_by_path(row, source_path)
                    if value not in (None, ""):
                        mapped[target_key] = value
                if mapped:
                    mapped = self._normalize_witness_dict(mapped)
                    witness_id = mapped.get("witness_id") or mapped.get("contact_info")
                    if witness_id and witness_id not in seen_ids:
                        seen_ids.add(witness_id)
                        witnesses.append(mapped)

        claim["witnesses"] = witnesses

    def _normalize_witness_dict(self, witness: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize witness structure."""
        normalized = {
            "witness_id": witness.get("witness_id"),
            "contact_info": witness.get("contact_info"),
            "relationship": witness.get("relationship"),
        }
        if "witnesses.contact_info" in self.config.pii_tokenize_fields and normalized["contact_info"]:
            normalized["contact_info"] = hash_sensitive_value(
                str(normalized["contact_info"]),
                salt="witnesses.contact_info",
            )
        return normalized

    def _derive_label(self, claim_rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Derive confirmed or weak labels from insurer export rows."""
        labels = self.config.labels

        if labels.confirmed_field:
            confirmed_values = [_normalize_boolish(_get_by_path(row, labels.confirmed_field)) for row in claim_rows]
            if any(value in labels.confirmed_positive_values for value in confirmed_values):
                return {
                    "fraud_label": 1,
                    "label_source": "confirmed",
                    "label_confidence": 1.0,
                }

        if labels.siu_field:
            siu_values = [_normalize_boolish(_get_by_path(row, labels.siu_field)) for row in claim_rows]
            if any(value in labels.siu_positive_values for value in siu_values):
                return {
                    "fraud_label": 1,
                    "label_source": "weak",
                    "label_confidence": labels.weak_positive_confidence,
                }

        if labels.denial_reason_field:
            denial_values = [_normalize_boolish(_get_by_path(row, labels.denial_reason_field)) for row in claim_rows]
            if any(value in labels.denial_reason_positive_values for value in denial_values):
                return {
                    "fraud_label": 1,
                    "label_source": "weak",
                    "label_confidence": labels.weak_positive_confidence,
                }

        suspicious_positive = False
        if labels.suspicious_flag_field:
            suspicious_values = [_normalize_boolish(_get_by_path(row, labels.suspicious_flag_field)) for row in claim_rows]
            suspicious_positive = any(value in labels.suspicious_positive_values for value in suspicious_values)

        if labels.negative_field:
            negative_values = [_normalize_boolish(_get_by_path(row, labels.negative_field)) for row in claim_rows]
            is_negative = any(value in labels.negative_values for value in negative_values)
            matured = True
            if labels.maturity_field:
                maturity_values = [_parse_int(_get_by_path(row, labels.maturity_field)) for row in claim_rows]
                maturity = max((value for value in maturity_values if value is not None), default=None)
                matured = maturity is not None and maturity >= labels.min_maturity_days

            if is_negative and matured and not suspicious_positive:
                return {
                    "fraud_label": 0,
                    "label_source": "weak",
                    "label_confidence": labels.weak_negative_confidence,
                }

        return None

    def _is_valid_claim(self, claim: Dict[str, Any]) -> bool:
        """Validate required target fields."""
        for field_name in TARGET_REQUIRED_FIELDS:
            value = _get_by_path(claim, field_name)
            if value in (None, ""):
                logger.warning("Mapped claim missing required field %s", field_name)
                return False
        return True


def export_training_claims(
    claims: Iterable[Dict[str, Any]],
    output_path: str | Path,
    pretty: bool = True,
) -> None:
    """Write mapped claims to a JSON array file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(list(claims), handle, indent=2 if pretty else None)
    logger.info("Wrote training claims to %s", output_path)
