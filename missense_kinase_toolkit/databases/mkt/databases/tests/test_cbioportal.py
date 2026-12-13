import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mkt.databases import cbioportal, config
from mkt.databases.isoform import SourceTier
from mkt.schema.utils import split_domain_suffix


@pytest.fixture(scope="module")
def cbioportal_instance(cbioportal_probe):
    """Create a cBioPortal client once for this module."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    instance = cbioportal.cBioPortal()
    # a None client means either an upstream outage or a broken client here; only
    # skip for the former, so a genuine regression still fails loudly
    if instance._cbioportal is None and not cbioportal_probe(instance.url):
        pytest.skip("cBioPortal unreachable; skipping live client tests")
    return instance


@pytest.fixture(scope="module")
def mutations_instance():
    """Query MSK-IMPACT 2017 mutations once."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    instance = cbioportal.Mutations(study_id="msk_impact_2017")
    # transient cBioPortal outages leave _df as None; skip rather than fail
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live mutation tests")
    return instance


LIST_CNA_ENTREZ = [1029, 2064]
"""list[int]: Entrez gene IDs for CDKN2A and ERBB2 (frequent deep deletion and
    amplification, respectively)."""


@pytest.fixture(scope="module")
def cna_instance():
    """Query MSK-IMPACT 2017 CDKN2A and ERBB2 deep deletions and amplifications once."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    instance = cbioportal.CopyNumberAlteration(
        study_id="msk_impact_2017", list_entrez=LIST_CNA_ENTREZ
    )
    # transient cBioPortal outages leave _df as None; skip rather than fail
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live copy-number tests")
    return instance


@pytest.fixture(scope="module")
def cna_sample_instance(cna_instance):
    """Query copy-number alterations for a few samples from ``cna_instance`` once."""
    list_sample_ids = cna_instance._df["sampleId"].drop_duplicates()[:5].tolist()
    instance = cbioportal.CopyNumberAlteration(
        study_id="msk_impact_2017", list_sample_ids=list_sample_ids
    )
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live copy-number tests")
    return instance, list_sample_ids


STR_MISSING_SAMPLE = "P-0000000-T99-IM0"
"""str: Sample ID absent from every study."""


@pytest.fixture(scope="module")
def list_sample_ids(mutations_instance):
    """Return a few MSK-IMPACT 2017 sample IDs with mutations."""
    return mutations_instance._df["sampleId"].drop_duplicates()[:5].tolist()


@pytest.fixture(scope="module")
def mutations_sample_instance(list_sample_ids):
    """Query mutations for a few samples plus one missing sample ID once."""
    instance = cbioportal.Mutations(
        study_id="msk_impact_2017",
        list_sample_ids=list_sample_ids + [STR_MISSING_SAMPLE],
    )
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    return instance


@pytest.fixture(scope="module")
def sv_sample_instance():
    """Query structural variants for a few samples with an ALK rearrangement once."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    sv_alk = cbioportal.StructuralVariant(study_id="msk_impact_2017", list_entrez=[238])
    if sv_alk._df is None or sv_alk._df.empty:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    list_ids = sv_alk._df["sampleId"].drop_duplicates()[:3].tolist()
    instance = cbioportal.StructuralVariant(
        study_id="msk_impact_2017", list_sample_ids=list_ids
    )
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    return instance, list_ids


@pytest.fixture(scope="module")
def clinical_sample_instances(list_sample_ids):
    """Query sample- and patient-level clinical data for a few samples once."""
    sample = cbioportal.ClinicalSample(
        study_id="msk_impact_2017", list_sample_ids=list_sample_ids
    )
    patient = cbioportal.ClinicalPatient(
        study_id="msk_impact_2017", list_sample_ids=list_sample_ids
    )
    if sample._df is None or patient._df is None:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    return sample, patient


@pytest.fixture(scope="module")
def treatment_sample_instance():
    """Query LGG UCSF 2014 treatments for the whole study and a few samples once."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    treatment_all = cbioportal.Treatment(study_id="lgg_ucsf_2014")
    if treatment_all._df is None or treatment_all._df.empty:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    list_ids = treatment_all._df["samples_sampleId"].drop_duplicates()[:3].tolist()
    instance = cbioportal.Treatment(study_id="lgg_ucsf_2014", list_sample_ids=list_ids)
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live sample-filter tests")
    return treatment_all, instance, list_ids


@pytest.fixture(scope="module")
def gene_panel_instance():
    """Query IMPACT341 gene panel once."""
    config.set_cbioportal_instance("www.cbioportal.org")
    config.set_output_dir(".")
    instance = cbioportal.GenePanel(panel_id="IMPACT341")
    # transient cBioPortal outages leave _df as None; skip rather than fail
    if instance._df is None:
        pytest.skip("cBioPortal unavailable; skipping live gene panel tests")
    return instance


@pytest.mark.network
class TestCBioPortalClient:
    def test_instance_url(self, cbioportal_instance):
        assert cbioportal_instance.get_instance() == "www.cbioportal.org"

    def test_api_docs_url(self, cbioportal_instance):
        assert (
            cbioportal_instance.get_url()
            == "https://www.cbioportal.org/api/v2/api-docs"
        )

    def test_client_not_none(self, cbioportal_instance):
        assert cbioportal_instance._cbioportal is not None

    def test_server_status_up(self, cbioportal_instance):
        status = (
            cbioportal_instance._cbioportal.Server_running_status.getServerStatusUsingGET()
            .response()
            .result["status"]
        )
        assert status == "UP"

    def test_study_treatments_checked(self, cbioportal_instance):
        # lgg_ucsf_2014 has a treatment timeline; msk_impact_2017 has none
        assert cbioportal_instance.check_study_treatments("lgg_ucsf_2014") is True
        assert cbioportal_instance.check_study_treatments("msk_impact_2017") is False


@pytest.mark.network
class TestMutations:
    def test_entity_id_exists(self, mutations_instance):
        bool_found = mutations_instance.check_entity_id()
        # None = the study-list request failed (an outage), not a missing study
        if bool_found is None:
            pytest.skip("cBioPortal study lookup failed; skipping")
        assert bool_found is True

    def test_entity_id_value(self, mutations_instance):
        assert mutations_instance.get_entity_id() == "msk_impact_2017"

    def test_mutation_count(self, mutations_instance):
        # a lower bound, not an exact count: cBioPortal re-imports the live study
        # (78,142 -> 78,178 in Nov 2026), so only a short load should fail
        assert mutations_instance._df.shape[0] >= 78142


@pytest.mark.network
class TestCopyNumberAlteration:
    def test_entity_id_value(self, cna_instance):
        assert cna_instance.get_entity_id() == "msk_impact_2017"

    def test_genes_restricted(self, cna_instance):
        assert set(cna_instance._df["gene_hugoGeneSymbol"]) == {"CDKN2A", "ERBB2"}

    def test_event_types(self, cna_instance):
        # default event type returns only deep deletions and amplifications
        assert set(cna_instance._df["alterationType"]) == {"HOMDEL", "AMP"}

    def test_alteration_type_matches_call(self, cna_instance):
        df = cna_instance._df
        assert (
            df["alteration"].map(cbioportal.DICT_CNA_ALTERATION) == df["alterationType"]
        ).all()

    def test_samples_restricted(self, cna_sample_instance):
        instance, list_sample_ids = cna_sample_instance
        assert set(instance._df["sampleId"]) == set(list_sample_ids)


@pytest.mark.network
class TestSampleFilter:
    def test_mutations_restricted(self, mutations_sample_instance, list_sample_ids):
        assert set(mutations_sample_instance._df["sampleId"]) == set(list_sample_ids)

    def test_missing_sample_dropped(self, mutations_sample_instance):
        dict_found = mutations_sample_instance._dict_sample2patient
        assert STR_MISSING_SAMPLE not in dict_found

    def test_structural_variants_restricted(self, sv_sample_instance):
        instance, list_ids = sv_sample_instance
        assert set(instance._df["sampleId"]) == set(list_ids)

    def test_clinical_sample_restricted(
        self, clinical_sample_instances, list_sample_ids
    ):
        sample, _ = clinical_sample_instances
        assert set(sample._df["sampleId"]) == set(list_sample_ids)

    def test_clinical_patient_restricted(self, clinical_sample_instances):
        _, patient = clinical_sample_instances
        set_patients = set(patient._dict_sample2patient.values())
        assert set(patient._df["patientId"]) == set_patients

    def test_treatment_restricted(self, treatment_sample_instance):
        treatment_all, instance, list_ids = treatment_sample_instance
        assert set(instance._df["samples_sampleId"]) == set(list_ids)
        assert instance._df.shape[0] < treatment_all._df.shape[0]


@pytest.mark.network
class TestGenePanel:
    def test_panel_entity_id_exists(self, gene_panel_instance):
        bool_found = gene_panel_instance.check_entity_id()
        # None = the panel-list request failed (an outage), not a missing panel
        if bool_found is None:
            pytest.skip("cBioPortal panel lookup failed; skipping")
        assert bool_found is True

    def test_panel_row_count(self, gene_panel_instance):
        assert gene_panel_instance._df.shape[0] == 341

    def test_panel_column_count(self, gene_panel_instance):
        assert gene_panel_instance._df.shape[1] == 2


# offline tests of the sample ID check (stub cBioPortal client)


def _sample_stub(list_sample_ids, list_found=None, bool_fail=False):
    """Return a stand-in SampleStudyData whose sample lookup finds ``list_found``."""

    def fetch_samples(**kwargs):
        if bool_fail:
            raise ConnectionError("lookup failed")
        samples = [
            SimpleNamespace(sampleId=i, patientId=i[:9]) for i in list_found or []
        ]
        return SimpleNamespace(result=lambda: samples)

    return SimpleNamespace(
        study_id="study",
        list_sample_ids=list_sample_ids,
        _dict_sample2patient=None,
        _cbioportal=SimpleNamespace(
            Samples=SimpleNamespace(fetchSamplesUsingPOST=fetch_samples)
        ),
    )


def _treatment_stub(bool_contains=None, bool_fail=False, bool_client=True):
    """Return a stand-in client whose treatment-data check answers ``bool_contains``."""

    def contains(**kwargs):
        if bool_fail:
            raise ConnectionError("check failed")
        return SimpleNamespace(result=lambda: bool_contains)

    def fetch_treatments(**kwargs):
        return SimpleNamespace(result=lambda: ["all studies"])

    client = SimpleNamespace(
        Treatments=SimpleNamespace(
            getContainsSampleTreatmentDataUsingPOST=contains,
            getAllSampleTreatmentsUsingPOST=fetch_treatments,
        )
    )
    stub = SimpleNamespace(
        study_id="study",
        instance="instance",
        list_sample_ids=None,
        _cbioportal=client if bool_client else None,
    )
    stub.check_study_treatments = (
        lambda study_id: cbioportal.cBioPortal.check_study_treatments(stub, study_id)
    )
    stub.check_sample_ids = lambda: None
    return stub


class TestCheckStudyTreatments:
    @pytest.mark.parametrize("bool_contains", [True, False])
    def test_returns_the_answer(self, bool_contains):
        stub = _treatment_stub(bool_contains)
        bool_out = cbioportal.cBioPortal.check_study_treatments(stub, "study")
        assert bool_out is bool_contains

    def test_failed_query_returns_none(self, caplog):
        stub = _treatment_stub(bool_fail=True)
        with caplog.at_level(logging.WARNING, logger="mkt.databases.cbioportal"):
            assert cbioportal.cBioPortal.check_study_treatments(stub, "study") is None
        assert "Error checking treatment data" in caplog.text

    def test_empty_answer_returns_none(self):
        stub = _treatment_stub(None)
        assert cbioportal.cBioPortal.check_study_treatments(stub, "study") is None

    def test_no_client_returns_none(self):
        stub = _treatment_stub(bool_client=False)
        assert cbioportal.cBioPortal.check_study_treatments(stub, "study") is None

    def test_study_without_treatments_queries_nothing(self, caplog):
        # the treatments endpoint would return every study's rows here
        stub = _treatment_stub(False)
        with caplog.at_level(logging.WARNING, logger="mkt.databases.cbioportal"):
            assert cbioportal.Treatment.query_sub_api(stub) is None
        assert "has no treatment data" in caplog.text

    @pytest.mark.parametrize("bool_contains", [True, None])
    def test_study_with_or_unchecked_treatments_is_queried(self, bool_contains):
        stub = _treatment_stub(bool_contains)
        assert cbioportal.Treatment.query_sub_api(stub) == ["all studies"]


class TestCheckSampleIds:
    def test_no_filter_returns_none(self):
        stub = _sample_stub(None)
        assert cbioportal.SampleStudyData.check_sample_ids(stub) is None

    def test_partial_missing_warns(self, caplog):
        stub = _sample_stub(["P-0000001-T01", "P-0000002-T01"], ["P-0000001-T01"])
        with caplog.at_level(logging.WARNING, logger="mkt.databases.cbioportal"):
            list_out = cbioportal.SampleStudyData.check_sample_ids(stub)
        assert list_out == ["P-0000001-T01"]
        assert "1 of 2 sample IDs not found" in caplog.text
        assert stub._dict_sample2patient == {"P-0000001-T01": "P-0000001"}

    def test_all_missing_raises(self):
        stub = _sample_stub(["P-0000001-T01"], [])
        with pytest.raises(ValueError, match="None of the 1 sample IDs"):
            cbioportal.SampleStudyData.check_sample_ids(stub)

    def test_lookup_failure_returns_requested(self, caplog):
        stub = _sample_stub(["P-0000001-T01", "P-0000001-T01"], bool_fail=True)
        with caplog.at_level(logging.WARNING, logger="mkt.databases.cbioportal"):
            list_out = cbioportal.SampleStudyData.check_sample_ids(stub)
        assert list_out == ["P-0000001-T01"]
        assert "unchecked" in caplog.text


# offline tests of the kinase missense mutation helpers (no cBioPortal client)

KMM = cbioportal.KinaseMissenseMutations
"""type: Shorthand for the class whose methods are called on a stub instance."""


def _kinase(*names):
    """Return a subset of the packaged kinase dictionary."""
    return {name: cbioportal.DICT_KINASE[name] for name in names}


def _stub(**kwargs):
    """Return a minimal stand-in for a KinaseMissenseMutations instance."""
    attrs = {
        "return_adjusted_colname": lambda colname, prefix="gene": f"{prefix}_{colname}",
        "try_except_middle_int": KMM.try_except_middle_int,
        "tuple_sources": (SourceTier.direct,),
        "str_isoform_override": "mskcc",
        "str_build": "GRCh37",
        "bool_drop_unreconciled": True,
        "str_blosom": "BLOSUM80",
    }
    attrs.update(kwargs)
    return SimpleNamespace(**attrs)


def _to_list(series):
    """Return a Series as a list with missing values as None (pandas 3 strings use NaN)."""
    return [None if pd.isna(value) else value for value in series]


def _braf_rows():
    """Return BRAF rows (one matching, one mismatched residue) plus a matching KIN row."""
    seq = cbioportal.DICT_KINASE["BRAF"].uniprot.canonical_seq
    wrong = "W" if seq[9] != "W" else "C"
    df = pd.DataFrame(
        {
            "gene_hugoGeneSymbol": ["BRAF", "BRAF", "KIN"],
            "proteinChange": [f"{seq[599]}600E", f"{wrong}10A", "K2A"],
        }
    )
    return df, {"BRAF": seq, "KIN": "MKT"}


class TestApplyGeneReplacements:
    def test_missing_target_is_skipped(self):
        dict_in = {"STK19": "P49842", "BRAF": "P15056"}
        dict_out = cbioportal.apply_gene_replacements(
            dict_in, _kinase("BRAF"), {"STK19": "WHR1"}
        )
        assert dict_out == dict_in

    def test_present_target_is_applied(self):
        dict_kinase = {"WHR1": SimpleNamespace(uniprot_id="Q00001")}
        dict_out = cbioportal.apply_gene_replacements(
            {"STK19": "P49842"}, dict_kinase, {"STK19": "WHR1"}
        )
        assert dict_out == {"STK19": "Q00001"}


class TestGeneMaps:
    def test_multi_domain_gene_maps_to_all_domains(self):
        dict_kinase = _kinase("JAK2_1", "JAK2_2", "BRAF")
        accession_jak2 = split_domain_suffix(dict_kinase["JAK2_1"].uniprot_id)[0]
        dict_gene2names = cbioportal.return_gene2names(
            {
                "JAK2": accession_jak2,
                "BRAF": dict_kinase["BRAF"].uniprot_id,
                "TP53": "P04637",
                "NOHGNC": None,
            },
            dict_kinase,
        )
        assert dict_gene2names == {"JAK2": ["JAK2_1", "JAK2_2"], "BRAF": ["BRAF"]}

    def test_domains_share_canonical_sequence(self):
        dict_kinase = _kinase("JAK2_1", "JAK2_2")
        dict_gene2seq = cbioportal.return_gene2seq(
            {"JAK2": ["JAK2_1", "JAK2_2"]}, dict_kinase
        )
        assert dict_gene2seq == {"JAK2": dict_kinase["JAK2_1"].uniprot.canonical_seq}

    def test_differing_canonical_sequences_raise(self):
        dict_kinase = {
            name: SimpleNamespace(uniprot=SimpleNamespace(canonical_seq=seq))
            for name, seq in (("X_1", "MKT"), ("X_2", "MKV"))
        }
        with pytest.raises(ValueError, match="different canonical sequences"):
            cbioportal.return_gene2seq({"X": ["X_1", "X_2"]}, dict_kinase)


def test_return_hgvsg_list():
    df = pd.DataFrame(
        {
            "chr": ["7", "7", "7", "14", "14", "14"],
            "startPosition": [140453136] * 3 + [105246551] * 3,
            "referenceAllele": ["A", "A", "AT", "C", "C", "C"],
            "variantAllele": ["T", "T", "A", "T", "T", "T"],
            "ncbiBuild": ["GRCh37", "GRCh38", "GRCh37", "NA", "37", "hg19"],
        }
    )
    assert cbioportal.return_hgvsg_list(df, "GRCh37") == [
        "7:g.140453136A>T",
        None,
        None,
        None,
        "14:g.105246551C>T",
        "14:g.105246551C>T",
    ]
    assert cbioportal.return_hgvsg_list(df.drop(columns="chr"), "GRCh37") == [None] * 6


def test_locus_builders_accept_list_build_override():
    """An explicit per-row build list replaces the ncbiBuild column."""
    df = pd.DataFrame(
        {
            "chr": ["10"],
            "startPosition": [43609948],
            "endPosition": [43609948],
            "referenceAllele": ["T"],
            "variantAllele": ["C"],
            "ncbiBuild": [None],
        }
    )
    assert cbioportal.return_genomic_location_list(df, "GRCh37") == [None]
    assert cbioportal.return_genomic_location_list(
        df, "GRCh37", list_build=["GRCh37"]
    ) == ["10,43609948,43609948,T,C"]
    assert cbioportal.return_hgvsg_list(df, "GRCh37", list_build=["37"]) == [
        "10:g.43609948T>C"
    ]


class TestVerifiedBuildList:
    """Rows with a missing or mismatched ncbiBuild are confirmed via Genome Nexus."""

    def _frame(self, list_build):
        return pd.DataFrame(
            {
                "gene_hugoGeneSymbol": ["RET", "PTPRD", "PTPRD", "EGFR"],
                "proteinChange": ["C634R", "R1730Q", "G39R", "L858R"],
                "chr": ["10", "9", "9", "7"],
                "startPosition": [43609948, 8340407, 8636794, 55259515],
                "endPosition": [43609948, 8340407, 8636794, 55259515],
                "referenceAllele": ["T", "C", "C", "T"],
                "variantAllele": ["C", "T", "T", "G"],
                "ncbiBuild": list_build,
            }
        )

    def _stub(self, monkeypatch, dict_answer):
        list_calls = []

        def _fake(locations, build, isoform_override):
            list_calls.append((list(locations), build, isoform_override))
            return {loc: dict_answer[loc] for loc in locations if loc in dict_answer}

        monkeypatch.setattr(cbioportal, "annotate_genomic_locations", _fake)
        return list_calls

    def test_matching_tags_skip_genome_nexus(self, monkeypatch):
        list_calls = self._stub(monkeypatch, {})
        df = self._frame(["GRCh37", "37", "hg19", "GRCh37"])

        assert cbioportal.return_verified_build_list(df, "GRCh37") == ["GRCh37"] * 4
        assert list_calls == []

    def test_verified_rows_take_cohort_build(self, monkeypatch):
        list_calls = self._stub(
            monkeypatch,
            {
                # missing tag, confirmed
                "10,43609948,43609948,T,C": {
                    "hugoGeneSymbol": "RET",
                    "hgvspShort": "p.C634R",
                },
                # GRCh38 tag, confirmed
                "9,8340407,8340407,C,T": {
                    "hugoGeneSymbol": "PTPRD",
                    "hgvspShort": "p.R1730Q",
                },
                # GRCh38 tag, different protein change -> stays GRCh38
                "9,8636794,8636794,C,T": {
                    "hugoGeneSymbol": "PTPRD",
                    "hgvspShort": "p.G40R",
                },
            },
        )
        df = self._frame([None, "GRCh38", "GRCh38", "GRCh37"])

        assert cbioportal.return_verified_build_list(df, "GRCh37") == [
            "GRCh37",
            "GRCh37",
            "GRCh38",
            "GRCh37",
        ]
        # only the three disputed rows are sent, on the cohort build and cBioPortal's frame
        assert len(list_calls) == 1
        assert sorted(list_calls[0][0]) == sorted(
            [
                "10,43609948,43609948,T,C",
                "9,8340407,8340407,C,T",
                "9,8636794,8636794,C,T",
            ]
        )
        assert list_calls[0][1:] == ("GRCh37", "mskcc")

    def test_unannotated_missing_tag_stays_none(self, monkeypatch):
        self._stub(monkeypatch, {})
        df = self._frame([None, "GRCh37", "GRCh37", "GRCh37"])

        assert cbioportal.return_verified_build_list(df, "GRCh37")[0] is None

    def test_no_ncbibuild_column_assumes_cohort_build(self, monkeypatch):
        list_calls = self._stub(monkeypatch, {})
        df = self._frame([None] * 4).drop(columns="ncbiBuild")

        assert cbioportal.return_verified_build_list(df, "GRCh37") == ["GRCh37"] * 4
        assert list_calls == []


def test_assign_mkt_name_resolves_jak2_v617f_to_jh2():
    """JAK2 V617F lies in the JH2 pseudokinase domain (JAK2_2); gaps keep the base name."""
    dict_kinase = _kinase("JAK2_1", "JAK2_2", "BRAF")
    idx_gap = dict_kinase["JAK2_2"].adjudicate_kd_end() + 1
    assert idx_gap < dict_kinase["JAK2_1"].adjudicate_kd_start()
    df = pd.DataFrame(
        {
            "gene_hugoGeneSymbol": ["JAK2", "JAK2", "BRAF", "JAK2", "TP53"],
            "uniprot_idx": pd.array([617, idx_gap, 600, None, 175], dtype="Int64"),
        }
    )
    df_out = cbioportal.assign_mkt_name(
        df, {"JAK2": ["JAK2_1", "JAK2_2"], "BRAF": ["BRAF"]}, dict_kinase
    )
    assert _to_list(df_out["mkt_name"]) == ["JAK2_2", "JAK2", "BRAF", "JAK2", None]
    assert df_out["in_kinase_domain"].tolist() == [True, False, True, None, None]


class TestPositionRoutes:
    def test_legacy_filter_drops_whole_gene(self):
        df, dict_gene2seq = _braf_rows()
        df_out = KMM.remove_mismatched_uniprot_mutations(_stub(), df, dict_gene2seq)
        assert df_out["gene_hugoGeneSymbol"].tolist() == ["KIN"]
        assert df_out["uniprot_idx"].tolist() == [2]
        assert df_out["reconcile_source"].tolist() == ["direct"]

    def test_reconciliation_drops_rows_individually(self):
        df, dict_gene2seq = _braf_rows()
        df_out = KMM.reconcile_uniprot_positions(_stub(), df, dict_gene2seq)
        assert df_out["proteinChange"].tolist() == [df["proteinChange"][0], "K2A"]
        assert df_out["uniprot_idx"].tolist() == [600, 2]
        assert df_out["reconcile_source"].tolist() == ["direct", "direct"]
        assert _to_list(df_out["unreconciled_reason"]) == [None, None]

    def test_unreconciled_rows_kept_on_request(self):
        df, dict_gene2seq = _braf_rows()
        df_out = KMM.reconcile_uniprot_positions(
            _stub(bool_drop_unreconciled=False), df, dict_gene2seq
        )
        assert len(df_out) == 3
        assert _to_list(df_out["reconcile_source"]) == ["direct", None, "direct"]
        # direct-only tiers: no isoform sequence to check the mismatched BRAF row against
        assert _to_list(df_out["unreconciled_reason"]) == [
            None,
            "isoform_unknown",
            None,
        ]

    def test_unreconciled_rows_kept_by_default(self):
        assert (
            cbioportal.KinaseMissenseMutations.__dataclass_fields__[
                "bool_drop_unreconciled"
            ].default
            is False
        )

    def test_both_routes_emit_the_same_columns(self):
        df, dict_gene2seq = _braf_rows()
        df_legacy = KMM.remove_mismatched_uniprot_mutations(_stub(), df, dict_gene2seq)
        df_reconciled = KMM.reconcile_uniprot_positions(_stub(), df, dict_gene2seq)
        assert list(df_legacy.columns) == list(df_reconciled.columns)


def test_annotate_kinase_regions_skips_bare_symbols():
    """A bare multi-domain symbol (outside every domain) gets no region annotation."""
    dict_kinase = _kinase("BRAF", "JAK2_1", "JAK2_2")
    braf = dict_kinase["BRAF"]
    region, idx_klifs = next(
        (key, idx) for key, idx in braf.KLIFS2UniProtIdx.items() if idx is not None
    )
    aa_ref = braf.uniprot.canonical_seq[idx_klifs - 1]
    df = pd.DataFrame(
        {
            "mkt_name": ["BRAF", "JAK2"],
            "uniprot_idx": pd.array([idx_klifs, 830], dtype="Int64"),
            "proteinChange": [f"{aa_ref}{idx_klifs}A", "E830K"],
        }
    )
    df_out = KMM.annotate_kinase_regions(_stub(), df, dict_kinase)
    assert _to_list(df_out["klifs_region"]) == [region, None]
    assert df_out["kincore_kd"].tolist()[1] is None


class TestVariantCanonical:
    """The canonical-frame label built alongside the region annotations."""

    def _annotate(self, df):
        return KMM.annotate_kinase_regions(
            _stub(), df, _kinase("BRAF", "JAK2_1", "JAK2_2")
        )

    def test_label_uses_the_canonical_position(self):
        # the reported proteinChange is in the study's frame; the label is not
        df = pd.DataFrame(
            {
                "mkt_name": ["BRAF"],
                "uniprot_idx": pd.array([600], dtype="Int64"),
                "proteinChange": ["V640E"],
            }
        )

        assert self._annotate(df)["variant_canonical"].tolist() == ["BRAF_V600E"]

    def test_domain_suffix_is_stripped(self):
        # JAK2 V617F resolves to the JH2 domain, but the label names the gene
        df = pd.DataFrame(
            {
                "mkt_name": ["JAK2_2"],
                "uniprot_idx": pd.array([617], dtype="Int64"),
                "proteinChange": ["V617F"],
            }
        )

        assert self._annotate(df)["variant_canonical"].tolist() == ["JAK2_V617F"]

    def test_unreconciled_or_unnamed_rows_have_no_label(self):
        df = pd.DataFrame(
            {
                "mkt_name": ["BRAF", None],
                "uniprot_idx": pd.array([None, 600], dtype="Int64"),
                "proteinChange": ["V600E", "V600E"],
            }
        )

        assert _to_list(self._annotate(df)["variant_canonical"]) == [None, None]


class TestConvertLogAndTruncate:
    convert = staticmethod(cbioportal.KinaseMissenseMutations.convert_log_and_truncate)

    def test_pseudocount_keeps_one_distinct_from_zero(self):
        assert self.convert(0, True, None) == 0
        assert self.convert(1, True, None) == pytest.approx(np.log10(2))
        assert self.convert(9, True, None) == pytest.approx(1.0)

    def test_log2_when_not_log10(self):
        assert self.convert(3, False, None) == pytest.approx(2.0)

    def test_numpy_and_string_counts_are_transformed(self):
        assert self.convert(np.int64(9), True, None) == pytest.approx(1.0)
        assert self.convert("9", True, None) == pytest.approx(1.0)
        assert self.convert("n/a", True, None) == "n/a"

    def test_cap_and_nan(self):
        assert self.convert(999, True, 1.5) == 1.5
        assert np.isnan(self.convert(np.nan, True, None))


class TestLoadWithoutClient:
    @pytest.fixture(autouse=True)
    def _instance(self, monkeypatch):
        monkeypatch.setenv("CBIOPORTAL_INSTANCE", "www.cbioportal.org")

    def test_csv_load_skips_the_api_client(self, tmp_path, monkeypatch):
        # a cached CSV is read without building the client or checking the study
        path = tmp_path / "mutations.csv"
        pd.DataFrame({"sampleId": ["s1"], "proteinChange": ["V600E"]}).to_csv(
            path, index=False
        )

        def _no_network(self):
            raise AssertionError("cBioPortal contacted during a CSV load")

        monkeypatch.setattr(cbioportal.cBioPortal, "init_client", _no_network)
        monkeypatch.setattr(cbioportal.StudyData, "check_entity_id", _no_network)
        obj = cbioportal.Mutations(study_id="msk_impact_2017", pathfile=str(path))

        assert obj._cbioportal is None
        assert obj._df["proteinChange"].tolist() == ["V600E"]

    def test_no_pathfile_builds_the_client_and_queries(self, monkeypatch):
        list_calls = []
        monkeypatch.setattr(
            cbioportal.cBioPortal,
            "init_client",
            lambda self: list_calls.append("client"),
        )
        monkeypatch.setattr(
            cbioportal.StudyData,
            "check_entity_id",
            lambda self: list_calls.append("check") or True,
        )
        monkeypatch.setattr(
            cbioportal.cBioPortalQuery,
            "regenerate_dataframe",
            lambda self: list_calls.append("query"),
        )
        cbioportal.Mutations(study_id="msk_impact_2017")

        assert list_calls == ["client", "check", "query"]


class TestCheckEntityId:
    @staticmethod
    def _study(client):
        # check_entity_id only reads study_id and the client
        return SimpleNamespace(study_id="msk_impact_2017", _cbioportal=client)

    def test_failed_lookup_is_none_not_false(self):
        def _raise():
            raise ConnectionError("503")

        client = SimpleNamespace(
            Studies=SimpleNamespace(
                getAllStudiesUsingGET=lambda: SimpleNamespace(result=_raise)
            )
        )
        assert cbioportal.StudyData.check_entity_id(self._study(client)) is None
        assert cbioportal.StudyData.check_entity_id(self._study(None)) is None

    def test_answered_lookup_is_true_or_false(self):
        def _client(list_ids):
            studies = [SimpleNamespace(studyId=i) for i in list_ids]
            return SimpleNamespace(
                Studies=SimpleNamespace(
                    getAllStudiesUsingGET=lambda: SimpleNamespace(
                        result=lambda: studies
                    )
                )
            )

        assert (
            cbioportal.StudyData.check_entity_id(
                self._study(_client(["msk_impact_2017"]))
            )
            is True
        )
        assert (
            cbioportal.StudyData.check_entity_id(self._study(_client(["other"])))
            is False
        )


class _FakeHGNC:
    """Offline stand-in for ``hgnc.HGNC`` mirroring its fetch/search behavior."""

    # current symbol -> UniProt IDs ([] for a gene without one)
    DICT_FETCH = {
        "BRAF": ["P15056"],
        "H3C2": ["P68431"],
        "IKBKE-AS1": ["Q96MC9"],
        "RTEL1-TNFRSF6B": [],
    }
    # (field, term) -> matching current symbols
    DICT_SEARCH = {
        ("entrez_id", "8358"): ["H3C2"],
        ("entrez_id", "100533107"): ["RTEL1-TNFRSF6B"],
        ("prev_symbol", "C1ORF147"): ["IKBKE-AS1"],
        ("prev_symbol", "AMBIG"): ["GENE1", "GENE2"],
    }

    def __init__(self, input_symbol_or_id):
        self.input_symbol_or_id = input_symbol_or_id
        self.hgnc = input_symbol_or_id

    def maybe_get_info_from_hgnc_fetch(self, list_to_extract=None):
        if self.hgnc not in self.DICT_FETCH:
            return dict.fromkeys(list_to_extract)
        list_uniprot = self.DICT_FETCH[self.hgnc]
        return {
            "symbol": [self.hgnc],
            "uniprot_ids": [list_uniprot] if list_uniprot else None,
        }

    def maybe_get_symbol_from_hgnc_search(self, custom_field=None, custom_term=None):
        list_match = self.DICT_SEARCH.get((custom_field, custom_term), [])
        if len(list_match) == 1:
            self.hgnc = list_match[0]
        return list_match


class TestHGNCFallback:
    @pytest.fixture(autouse=True)
    def _fake_hgnc(self, monkeypatch):
        from mkt.databases import hgnc

        monkeypatch.setattr(hgnc, "HGNC", _FakeHGNC)

    def _query(self, list_hgnc, dict_entrez=None):
        stub = _stub(
            dict_replace={},
            _query_hgnc_with_fallback=KMM._query_hgnc_with_fallback,
        )
        return KMM.query_hgnc_uniprot_ids(stub, list_hgnc, {}, dict_entrez)

    def test_current_symbol_is_fetched_directly(self):
        assert self._query(["BRAF"]) == {"BRAF": "P15056"}

    def test_renamed_symbol_resolves_by_entrez_id(self, caplog):
        with caplog.at_level("INFO"):
            dict_out = self._query(["HIST1H3B"], {"HIST1H3B": 8358})
        assert dict_out == {"HIST1H3B": "P68431"}
        assert "HIST1H3B -> H3C2 (via entrez_id)" in caplog.text

    def test_renamed_symbol_resolves_as_previous_symbol(self):
        assert self._query(["C1ORF147"], {"C1ORF147": np.nan}) == {"C1ORF147": "Q96MC9"}

    def test_ambiguous_previous_symbol_is_not_used(self, caplog):
        assert self._query(["AMBIG"]) == {"AMBIG": None}
        assert "Not found in HGNC" in caplog.text

    def test_gene_without_uniprot_is_reported_not_raised(self, caplog):
        dict_out = self._query(["RTEL1-TNFRSF6B"], {"RTEL1-TNFRSF6B": 100533107})
        assert dict_out == {"RTEL1-TNFRSF6B": None}
        assert "without a UniProt ID" in caplog.text
        assert "Errors retrieving" not in caplog.text


@pytest.mark.parametrize(
    "value, expected",
    [
        (8358, "8358"),
        ("8358", "8358"),
        (" 8358 ", "8358"),
        (8358.0, None),
        (np.nan, None),
        (pd.NA, None),
        (None, None),
        (0, None),
        ("NA", None),
    ],
)
def test_clean_entrez_id(value, expected):
    assert cbioportal.clean_entrez_id(value) == expected


def test_entrez_ids_read_as_nullable_integers():
    # the cast get_kinase_missense_mutations applies before clean_entrez_id
    ser = pd.Series([8358.0, np.nan, "100533107"])
    list_out = [
        cbioportal.clean_entrez_id(v)
        for v in pd.to_numeric(ser, errors="coerce").astype("Int64")
    ]
    assert list_out == ["8358", None, "100533107"]


@pytest.mark.parametrize(
    "value, expected",
    [
        ("V600E", True),
        ("G12C", True),
        ("*28*", False),
        ("V600V", False),
        ("Q61*", False),
        ("X200_splice", False),
        ("E746_A750del", False),
        (None, False),
    ],
)
def test_is_missense_protein_change(value, expected):
    assert cbioportal.is_missense_protein_change(value) is expected


def test_missense_filter_drops_stop_retained_changes():
    df = pd.DataFrame(
        {
            "mutationType": ["Missense_Mutation"] * 3 + ["Nonsense_Mutation"],
            "proteinChange": ["V600E", "*28*", "R45K", "Q61*"],
        }
    )
    df_out = KMM.filter_single_aa_missense_mutations(_stub(), df)
    assert df_out["proteinChange"].tolist() == ["V600E", "R45K"]
