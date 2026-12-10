"""Tests for annotating a mutation by genomic change.

Covers :class:`mkt.databases.oncokb.OncoKBGenomicChange` (URL construction and
response parsing, exercised offline against a stubbed response) and
:func:`mkt.databases.cbioportal.return_genomic_location_list`, which builds the
``genomicLocation`` strings the endpoint takes.

Genomic coordinates are the only frame-independent way to annotate a cohort:
OncoKB annotates FGFR1 on the MSKCC-override isoform (N577K) but TGFBR2 on the
UniProt canonical (R528H), so a ``proteinChange`` taken from one study transcript
asks about the wrong residue for some genes.
"""

import pandas as pd
import pytest
from mkt.databases import cbioportal, oncokb
from mkt.databases.oncokb import (
    OncoKBAuthError,
    OncoKBGenomicChange,
    OncoKBReviewStatus,
)


def _annotated_json(hugo="FGFR1", alteration="N577K"):
    """Return a minimal byGenomicChange response for a reviewed mutation."""
    return {
        "query": {"hugoSymbol": hugo, "alteration": alteration},
        "geneExist": True,
        "variantSummary": f"{alteration} is likely oncogenic.",
        "oncogenic": "Likely Oncogenic",
        "vus": False,
        "mutationEffect": {"knownEffect": "Likely Gain-of-function"},
        "highestSensitiveLevel": "LEVEL_4",
        "highestResistanceLevel": None,
        "highestDiagnosticImplicationLevel": None,
        "highestPrognosticImplicationLevel": None,
        "highestFdaLevel": None,
        "treatments": [{"drugs": [{"drugName": "Erdafitinib"}]}],
    }


@pytest.fixture
def stub_query(monkeypatch):
    """Serve a canned response offline, leaving the real parsing in place.

    Only the two boundary methods are replaced -- ``set_api_key`` (so no token is
    needed) and ``query_api`` (the network hop) -- so ``__post_init__`` still runs
    the response handling these tests exercise.
    """

    def _install(dict_json):
        monkeypatch.setattr(OncoKBGenomicChange, "set_api_key", lambda self: {})

        def _fake_query_api(self):
            self._json = dict_json

        monkeypatch.setattr(OncoKBGenomicChange, "query_api", _fake_query_api)

    return _install


class TestGenomicLocationStrings:
    def _frame(self):
        return pd.DataFrame(
            {
                "chr": ["8", "3", "7"],
                "startPosition": [38274849, 30732970, 140453136],
                # an in-frame deletion spans more than one base
                "endPosition": [38274849, 30732972, 140453136],
                "referenceAllele": ["G", "GAA", "A"],
                "variantAllele": ["C", "-", "T"],
                "ncbiBuild": ["GRCh37", "GRCh37", "GRCh38"],
            }
        )

    def test_builds_chrom_start_end_ref_alt(self):
        list_out = cbioportal.return_genomic_location_list(self._frame(), "GRCh37")

        assert list_out[0] == "8,38274849,38274849,G,C"

    def test_covers_indels_that_hgvsg_skips(self):
        # return_hgvsg_list is single-base only; the deletion is None there
        df = self._frame()

        list_location = cbioportal.return_genomic_location_list(df, "GRCh37")
        list_hgvsg = cbioportal.return_hgvsg_list(df, "GRCh37")

        assert list_location[1] == "3,30732970,30732972,GAA,-"
        assert list_hgvsg[1] is None

    def test_other_build_rows_are_none(self):
        list_out = cbioportal.return_genomic_location_list(self._frame(), "GRCh37")

        assert list_out[2] is None

    def test_build_aliases_normalize(self):
        df = self._frame()
        df["ncbiBuild"] = ["37", "hg19", "GRCh38"]

        list_out = cbioportal.return_genomic_location_list(df, "GRCh37")

        assert list_out[0] is not None and list_out[1] is not None

    def test_missing_columns_return_none(self):
        # endPosition is absent from a frame built for the HGVSg path
        df = self._frame().drop(columns=["endPosition"])

        assert cbioportal.return_genomic_location_list(df, "GRCh37") == [None] * 3


class TestOncoKBGenomicChange:
    def test_url_carries_location_and_build(self, stub_query):
        stub_query(_annotated_json())

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert "annotate/mutations/byGenomicChange" in obj.url_query
        assert "genomicLocation=8,38274849,38274849,G,C" in obj.url_query
        assert "referenceGenome=GRCh37" in obj.url_query
        assert "tumorType" not in obj.url_query

    def test_tumor_type_is_appended_when_given(self, stub_query):
        stub_query(_annotated_json())

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", tumor_type="BLCA"
        )

        assert obj.url_query.endswith("&tumorType=BLCA")

    def test_records_the_alteration_oncokb_resolved(self, stub_query):
        # the caller cannot know OncoKB's frame otherwise: these coordinates are
        # FGFR1 N546K on the UniProt canonical but N577K in OncoKB's transcript
        stub_query(_annotated_json())

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.gene_name == "FGFR1"
        assert obj.alteration == "N577K"

    def test_parses_the_shared_annotation_fields(self, stub_query):
        stub_query(_annotated_json())

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.oncogenic == "Likely Oncogenic"
        assert obj.known_effect == "Likely Gain-of-function"
        assert obj.vus is False
        assert obj.dict_highest_level["Sensitive"] == 4
        assert obj.list_treatment == [["Erdafitinib"]]

    def test_unreviewed_variant_keeps_its_inferred_answer(self, stub_query):
        # OncoKB infers a call from another alteration at the residue; dropping it
        # because the exact alteration is unreviewed loses real evidence
        dict_json = _annotated_json()
        dict_json["variantSummary"] = (
            "The FGFR1 N577K mutation has not specifically been reviewed by the "
            "OncoKB team. However, FGFR1 N577I is likely oncogenic, and therefore "
            "FGFR1 N577K is considered likely oncogenic."
        )
        stub_query(dict_json)

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        # the query echo still resolves, so the caller learns what it hit
        assert obj.gene_name == "FGFR1"
        assert obj.review_status == OncoKBReviewStatus.alteration_not_reviewed
        assert obj.oncogenic == "Likely Oncogenic"
        assert obj.known_effect == "Likely Gain-of-function"
        assert obj.dict_highest_level["Sensitive"] == 4
        assert obj.variant_summary == dict_json["variantSummary"]

    def test_unreviewed_unknown_variant_reads_unknown(self, stub_query):
        dict_json = _annotated_json()
        dict_json.update(
            {
                "variantSummary": "The FGFR1 G2C mutation has not specifically been "
                "reviewed by the OncoKB team, and therefore its biological "
                "significance is unknown.",
                "oncogenic": "Unknown",
                "mutationEffect": {"knownEffect": "Unknown"},
                "highestSensitiveLevel": None,
                "treatments": [],
            }
        )
        stub_query(dict_json)

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        assert obj.oncogenic == "Unknown"
        assert obj.dict_highest_level["Sensitive"] is None

    def test_absent_gene_leaves_annotations_unset(self, stub_query):
        dict_json = _annotated_json()
        dict_json.update({"geneExist": False, "variantSummary": ""})
        stub_query(dict_json)

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        assert obj.review_status == OncoKBReviewStatus.gene_not_in_oncokb
        assert obj.oncogenic is None
        assert obj.dict_highest_level["Sensitive"] is None

    def test_records_whether_the_alteration_is_curated(self, stub_query):
        dict_json = _annotated_json()
        dict_json["variantExist"] = False
        stub_query(dict_json)

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.variant_exist is False

    def test_records_version_allele_and_errors(self, stub_query):
        dict_json = _annotated_json()
        dict_json.update(
            {
                "alleleExist": True,
                "dataVersion": "v7.7",
                "errors": [
                    {
                        "type": "REFERENCE_ALLELE_MISMATCH",
                        "message": "The reference amino acid at position 577 is N.",
                    }
                ],
            }
        )
        stub_query(dict_json)

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.allele_exist is True
        assert obj.data_version == "v7.7"
        assert obj.list_error == ["REFERENCE_ALLELE_MISMATCH"]

    def test_answer_without_errors_field_reports_no_check(self, stub_query):
        # data versions before v7.5 return no errors field: unchecked, not clean
        stub_query(_annotated_json())

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.list_error is None

    def test_answer_with_empty_errors_reports_a_clean_check(self, stub_query):
        dict_json = _annotated_json()
        dict_json["errors"] = []
        stub_query(dict_json)

        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.list_error == []

    def test_missing_location_is_rejected(self, caplog):
        obj = OncoKBGenomicChange()

        assert obj.url_query is None
        assert obj._json is None


class TestReviewStatus:
    """How each answer is classified, so an empty row is never ambiguous."""

    @pytest.mark.parametrize(
        "bool_gene, str_summary, expected",
        [
            (True, "N577K is likely oncogenic.", OncoKBReviewStatus.reviewed),
            (
                True,
                "The FGFR1 G2C mutation has not specifically been reviewed.",
                OncoKBReviewStatus.alteration_not_reviewed,
            ),
            (False, "", OncoKBReviewStatus.gene_not_in_oncokb),
        ],
    )
    def test_answered_queries(self, stub_query, bool_gene, str_summary, expected):
        dict_json = _annotated_json()
        dict_json.update({"geneExist": bool_gene, "variantSummary": str_summary})
        stub_query(dict_json)

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        assert obj.review_status == expected

    @pytest.mark.parametrize(
        "bool_variant_exist, expected",
        [
            (False, OncoKBReviewStatus.alteration_not_reviewed),
            (True, OncoKBReviewStatus.reviewed),
        ],
    )
    def test_hotspot_rule_is_not_a_review(
        self, stub_query, bool_variant_exist, expected
    ):
        # OncoKB calls any uncurated substitution at a hotspot likely oncogenic,
        # without the "not specifically reviewed" phrase; a curated allele there is
        dict_json = _annotated_json()
        dict_json.update(
            {
                "variantSummary": "The FGFR1 N577K mutation has been identified as a "
                "statistically significant hotspot and is likely to be oncogenic.",
                "hotspot": True,
                "variantExist": bool_variant_exist,
            }
        )
        stub_query(dict_json)

        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        assert obj.hotspot is True
        assert obj.review_status == expected
        assert obj.oncogenic == "Likely Oncogenic"


class _FakeResponse:
    def __init__(self, status_code, dict_json=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = "error"
        self._dict_json = dict_json

    def json(self):
        return self._dict_json


class TestQueryErrors:
    @staticmethod
    def _serve(monkeypatch, res):
        monkeypatch.setattr(OncoKBGenomicChange, "set_api_key", lambda self: {})
        monkeypatch.setattr(
            oncokb.requests_wrapper,
            "get_cached_session",
            lambda: type("S", (), {"get": lambda self, *a, **k: res})(),
        )

    def test_rejected_token_raises(self, monkeypatch):
        self._serve(monkeypatch, _FakeResponse(401))
        with pytest.raises(OncoKBAuthError, match="HTTP 401"):
            OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

    def test_other_error_is_recorded_not_raised(self, monkeypatch):
        self._serve(monkeypatch, _FakeResponse(400))
        obj = OncoKBGenomicChange(
            genomic_location="8,38274849,38274849,G,C", verbose=False
        )

        assert obj.status_code == 400
        assert obj.review_status == OncoKBReviewStatus.query_error
        assert obj.oncogenic is None

    def test_answered_query_records_its_status(self, monkeypatch):
        self._serve(monkeypatch, _FakeResponse(200, _annotated_json()))
        obj = OncoKBGenomicChange(genomic_location="8,38274849,38274849,G,C")

        assert obj.status_code == 200
        assert obj.review_status == OncoKBReviewStatus.reviewed
