"""OncoKB API client for therapeutic levels, protein-change annotations, and the cancer gene list.

Provides :class:`OncoKBInfo` and :class:`OncoKBProteinChange` REST clients plus helpers
(:func:`get_oncokb_levels`, :func:`adjudicate_prefix`) for OncoKB therapeutic-level and
variant annotations, and :class:`OncoKBCancerGeneList` for fetching/caching the OncoKB
cancer gene list.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd
from mkt.databases import requests_wrapper
from mkt.databases.api_schema import APIKeyRESTAPIClient, RESTAPIClient
from mkt.databases.config import maybe_get_oncokb_token
from strenum import StrEnum

logger = logging.getLogger(__name__)

SET_ONCOKB_AUTH_STATUS = frozenset({401, 403})
"""frozenset[int]: HTTP statuses meaning OncoKB rejected the API token."""


class OncoKBAuthError(RuntimeError):
    """OncoKB rejected the API token; every further query would fail the same way."""


class OncoKBReviewStatus(StrEnum):
    """How OncoKB answered a variant query (the ``review_status`` values)."""

    reviewed = "reviewed"
    """The gene is in OncoKB and the alteration was reviewed."""
    alteration_not_reviewed = "alteration_not_reviewed"
    """The gene is in OncoKB but the alteration has not been specifically reviewed."""
    gene_not_in_oncokb = "gene_not_in_oncokb"
    """The gene is not in OncoKB."""
    query_error = "query_error"
    """OncoKB returned an error for the query (e.g. HTTP 400 for a malformed one)."""


DICT_ONCOKB_PREFIXES = {
    "Resistance": "LEVEL_R",
    "Diagnostic_Implication": "LEVEL_Dx",
    "Prognostic_Implication": "LEVEL_Px",
    "FDA": "LEVEL_Fda",
    "Sensitive": "LEVEL_",  # this needs to be last because all levels start with "LEVEL_"
}
"""Mapping of OncoKB level prefixes to their corresponding keys in the highest level dictionary."""


def adjudicate_prefix(str_in: str) -> str | None:
    """Adjudicate the prefix for a given level string.

    Parameters
    ----------
    str_in : str
        String containing the level information (e.g., "LEVEL_1_SENSITIVE")

    Returns
    -------
    str | None
        Prefix of the level string (e.g., "Sensitive") if found, otherwise None

    """
    for key, prefix in DICT_ONCOKB_PREFIXES.items():
        if str_in.startswith(prefix):
            return key
    logger.error(f"Could not adjudicate prefix for string: {str_in}")
    return None


def get_oncokb_levels() -> dict[str, str] | None:
    """Query the OncoKB API for the current levels of evidence.

    Returns
    -------
    dict[str, str] | None
        Mapping of level string (e.g. "LEVEL_1") to its description, or None if
        the levels could not be retrieved from the API.

    """
    info = OncoKBInfo()
    if not info.has_json() or "levels" not in info._json:
        logger.error("Could not retrieve levels of evidence from the OncoKB API.")
        return None
    return {i["levelOfEvidence"]: i["description"] for i in info._json["levels"]}


@dataclass
class OncoKB(APIKeyRESTAPIClient, ABC):
    """OncoKB API client."""

    url: str = "https://www.oncokb.org/api/v1"
    """Base URL for the OncoKB API."""
    header: dict = field(default_factory=dict)
    """OncoKB API token, if available."""
    url_query: str | None = field(init=False, default=None)
    """URL to update for specific queries."""
    status_code: int | None = field(init=False, default=None)
    """HTTP status of the query; None until queried."""
    review_status: OncoKBReviewStatus | None = field(init=False, default=None)
    """How OncoKB answered a variant query; None until queried (and for queries that
    are not about a variant, such as :class:`OncoKBInfo`)."""
    variant_summary: str | None = field(init=False, default=None)
    """OncoKB's ``variantSummary``: says whether the answer is curated, inferred from
    another alteration at the residue, or from OncoKB's hotspot rule."""
    variant_exist: bool | None = field(init=False, default=None)
    """OncoKB's ``variantExist``: whether the exact alteration queried is curated."""
    allele_exist: bool | None = field(init=False, default=None)
    """OncoKB's ``alleleExist``: for a position-only query (e.g. ``S251``), whether
    any allele at that position is curated."""
    hotspot: bool | None = field(init=False, default=None)
    """OncoKB's ``hotspot``: whether the alteration is at a recurrent mutation
    hotspot."""
    data_version: str | None = field(init=False, default=None)
    """OncoKB data version the answer was taken from (e.g. ``v7.7``)."""
    list_error: list[str] | None = field(init=False, default=None)
    """Types of the answer's ``errors`` (e.g. ``REFERENCE_ALLELE_MISMATCH`` when the
    queried reference residue is not OncoKB's at that position); None when the answer
    has no ``errors`` field (data versions before v7.5), so no check was reported."""
    _json: dict | None = field(init=False, default=None)

    def __post_init__(self):
        """Initialize the OncoKB API client."""
        self.header = self.set_api_key()
        try:
            "Authorization" in self.header
            self.header.update({"Accept": "application/json"})
        except KeyError:
            logger.error(
                "No OncoKB API token provided. Please set it in the environment."
            )
        self.update_url()
        self.query_api()

    def maybe_get_token(self) -> str | None:
        return maybe_get_oncokb_token()

    @abstractmethod
    def update_url(self): ...

    def query_api(self):
        """Query the OncoKB API for a given URL.

        Raises
        ------
        OncoKBAuthError
            If OncoKB rejects the API token (HTTP 401/403), since every further
            query would fail the same way. Other error statuses are logged and
            recorded as :attr:`OncoKBReviewStatus.query_error`.
        """
        res = requests_wrapper.get_cached_session().get(
            self.url_query, headers=self.header
        )
        self._stamp_from_response(res)
        self.status_code = res.status_code
        if res.status_code in SET_ONCOKB_AUTH_STATUS:
            raise OncoKBAuthError(
                f"OncoKB rejected the API token (HTTP {res.status_code}); check the "
                "ONCOKB_TOKEN environment variable."
            )
        if res.ok:
            self._json = res.json()
        else:
            logger.error(f"Error querying OncoKB API: {res.status_code} - {res.text}")
            self._json = None
            self.review_status = OncoKBReviewStatus.query_error

    @staticmethod
    def return_review_status(
        bool_gene_exists: bool, bool_variant_reviewed: bool
    ) -> OncoKBReviewStatus:
        """Classify an answered variant query.

        Parameters
        ----------
        bool_gene_exists : bool
            The response's ``geneExist``.
        bool_variant_reviewed : bool
            Whether the answer is curated, not inferred (see
            :meth:`is_variant_reviewed`).

        Returns
        -------
        OncoKBReviewStatus
            ``gene_not_in_oncokb``, ``alteration_not_reviewed`` or ``reviewed``.
        """
        if not bool_gene_exists:
            return OncoKBReviewStatus.gene_not_in_oncokb
        if not bool_variant_reviewed:
            return OncoKBReviewStatus.alteration_not_reviewed
        return OncoKBReviewStatus.reviewed

    @staticmethod
    def is_variant_reviewed(
        str_summary: str, bool_hotspot: bool | None, bool_variant_exist: bool | None
    ) -> bool:
        """Whether an answer is curated rather than inferred.

        Parameters
        ----------
        str_summary : str
            The response's ``variantSummary``.
        bool_hotspot : bool | None
            The response's ``hotspot``.
        bool_variant_exist : bool | None
            The response's ``variantExist``.

        Returns
        -------
        bool
            False if inferred from another alteration at the residue ("has not
            specifically been reviewed") or from OncoKB's hotspot rule (a hotspot
            whose alteration is not curated); True otherwise.
        """
        bool_residue_inferred = "has not specifically been reviewed" in str_summary
        # e.g. "EGFR L858K ... has been identified as a statistically significant
        # hotspot and is likely to be oncogenic"
        bool_hotspot_inferred = bool_hotspot is True and bool_variant_exist is False
        return not (bool_residue_inferred or bool_hotspot_inferred)

    def annotate_response(self) -> None:
        """Classify a variant answer and parse its annotation fields.

        Shared by :class:`OncoKBProteinChange`, :class:`OncoKBGenomicChange` and
        :class:`OncoKBStructuralVariant`, whose responses have the same schema. The
        fields are parsed whenever the gene is in OncoKB: an alteration OncoKB has
        not specifically reviewed still carries its answer -- ``Unknown``, or a call
        inferred from another alteration at the residue (e.g. "MAP2K4 S251N is known
        to be oncogenic, and therefore MAP2K4 S251R is considered likely
        oncogenic") or from OncoKB's hotspot rule -- and :attr:`review_status` keeps
        curated and inferred answers apart.
        """
        json_data = self._json
        gene_exists = json_data.get("geneExist", False)
        self.variant_summary = json_data.get("variantSummary", "")
        self.variant_exist = json_data.get("variantExist", None)
        self.allele_exist = json_data.get("alleleExist", None)
        self.hotspot = json_data.get("hotspot", None)
        self.data_version = json_data.get("dataVersion", None)
        self.list_error = (
            None
            if "errors" not in json_data
            else [i.get("type") for i in json_data["errors"] or []]
        )
        variant_reviewed = self.is_variant_reviewed(
            self.variant_summary, self.hotspot, self.variant_exist
        )
        self.review_status = self.return_review_status(gene_exists, variant_reviewed)

        if not gene_exists:
            if self.verbose:
                logger.error(f"Gene for {self._label} does not exist in OncoKB.")
            return

        self.annotate_highest_level()
        self.get_treatments()
        self.oncogenic = json_data.get("oncogenic", None)
        self.vus = json_data.get("vus", None)
        if "mutationEffect" in json_data:
            self.known_effect = json_data["mutationEffect"].get("knownEffect", None)
        if self.verbose and not variant_reviewed:
            logger.warning(
                f"{self._label} has not been specifically reviewed in OncoKB; "
                f"keeping its inferred answer ({self.oncogenic})."
            )

    def has_json(self) -> dict | None:
        """Get the JSON response from the OncoKB API query.

        Returns
        -------
        dict | None
            JSON response if available, otherwise None

        """
        if self._json is None:
            logger.error("No data available. Please query the API first or fix query.")
            return False
        return True

    @staticmethod
    def extract_level_as_int(str_in: str | None) -> int | None:
        """Extract the level from a string and convert it to an integer.

        Parameters
        ----------
        str_in : str | None
            String containing the level information

        Returns
        -------
        int | None
            Level as integer if found, otherwise None

        """
        import re

        if str_in is None:
            return None
        try:
            return int(re.search(r"\d+", str_in).group())
        except (ValueError, IndexError):
            logger.error(f"Could not extract level from string: {str_in}")
            return None

    @property
    def _label(self) -> str:
        """Human-readable label for log messages; subclasses override."""
        return self.url_query or "query"

    def annotate_highest_level(self):
        """Annotate the highest level of evidence into ``dict_highest_level``.

        Shared by :class:`OncoKBProteinChange` and :class:`OncoKBStructuralVariant`;
        both expose the same ``highest*Level`` response fields.
        """
        for key in self.dict_highest_level.keys():
            key_orig = (
                "highest" + "".join([i.title() for i in key.split("_")]) + "Level"
            )
            if key_orig in self._json:
                level = self.extract_level_as_int(self._json[key_orig])
                if level is not None:
                    self.dict_highest_level[key] = level
            else:
                if self.verbose:
                    logger.warning(
                        f"No '{key_orig}' found in response for {self._label}."
                    )

    def get_treatments(self):
        """Extract the list of treatments associated with the alteration."""
        if "treatments" in self._json:
            try:
                self.list_treatment = [
                    [j["drugName"] for j in i["drugs"]]
                    for i in self._json["treatments"]
                ]
            except Exception as e:
                if self.verbose:
                    logger.error(f"Error extracting treatments for {self._label}: {e}")
        else:
            if self.verbose:
                logger.warning(f"No 'treatments' found in response for {self._label}.")


class OncoKBInfo(OncoKB):
    """OncoKB API client for OncoKB information."""

    def update_url(self):
        """Update the URL for the OncoKB API query based on the gene name."""
        self.url_query = f"{self.url}/info"


@dataclass
class OncoKBProteinChange(OncoKB):
    """OncoKB API client for protein changes."""

    gene_name: str | None = None
    """Gene associated with the protein change."""
    alteration: str | None = None
    """Alteration type (e.g., V600E if BRAF is gene)."""
    dict_highest_level: dict[str, int] = field(
        default_factory=lambda: {
            "Sensitive": None,
            "Resistance": None,
            "Diagnostic_Implication": None,
            "Prognostic_Implication": None,
            "FDA": None,
        }
    )
    """Dictionary to store the highest level of evidence for each alteration."""
    list_treatment: list[str] = field(default_factory=list)
    """List of treatments associated with the alteration."""
    oncogenic: str | None = None
    """Oncogenic status of the alteration."""
    vus: bool | None = None
    """Whether the alteration is a Variant of Uncertain Significance (VUS)."""
    known_effect: str | None = None
    """Effect of the mutation on the protein (e.g., missense, nonsense)."""
    verbose: bool = True
    """Whether to log warnings for missing data."""

    def __post_init__(self):
        """Initialize the OncoKBProteinChange client."""
        if self.gene_name is None or self.alteration is None:
            logger.error("Gene name and alteration must be provided.")
        else:
            super().__post_init__()
            if not self.has_json():
                return
            self.annotate_response()

    def update_url(self):
        """Update the URL for the OncoKB API query based on the UniProt ID."""
        if self.gene_name is None or self.alteration is None:
            logger.error("Gene name and alteration must be provided.")
        else:
            self.url_query = (
                f"{self.url}/annotate/mutations/byProteinChange"
                f"?hugoSymbol={self.gene_name}&alteration={self.alteration}"
            )

    @property
    def _label(self) -> str:
        """Gene/alteration label for log messages."""
        return f"{self.gene_name}_{self.alteration}"


@dataclass
class OncoKBStructuralVariant(OncoKB):
    """OncoKB API client for structural variants (gene fusions).

    Annotates a fusion via ``/annotate/structuralVariants``. The response schema
    mirrors :class:`OncoKBProteinChange` (same ``highest*Level`` / ``treatments``
    fields), so :meth:`OncoKB.annotate_highest_level` and
    :meth:`OncoKB.get_treatments` are reused. ``gene_a`` is the 5' partner and
    ``gene_b`` the 3' partner; omit ``gene_b`` for a single-gene / unknown-partner
    fusion (still annotatable). ``structuralVariantType`` is required by the API,
    so it defaults to ``"FUSION"``.
    """

    gene_a: str | None = None
    """5' fusion partner (HGNC symbol); required."""
    gene_b: str | None = None
    """3' fusion partner (HGNC symbol); None for a single-gene/unknown-partner fusion."""
    sv_type: str = "FUSION"
    """Structural-variant type; required by the API (FUSION, DELETION, ...)."""
    is_functional: bool = True
    """Whether to treat the fusion as functional (kinase domain retained)."""
    tumor_type: str | None = None
    """OncoTree code to sharpen therapeutic levels; None for tissue-agnostic."""
    dict_highest_level: dict[str, int] = field(
        default_factory=lambda: {
            "Sensitive": None,
            "Resistance": None,
            "Diagnostic_Implication": None,
            "Prognostic_Implication": None,
            "FDA": None,
        }
    )
    """Dictionary to store the highest level of evidence for the fusion."""
    list_treatment: list[str] = field(default_factory=list)
    """List of treatments associated with the fusion."""
    oncogenic: str | None = None
    """Oncogenic status of the fusion."""
    vus: bool | None = None
    """Whether the fusion is a Variant of Uncertain Significance (VUS)."""
    known_effect: str | None = None
    """Effect of the fusion on the protein."""
    verbose: bool = True
    """Whether to log warnings for missing data."""

    def __post_init__(self):
        """Initialize the OncoKBStructuralVariant client."""
        if self.gene_a is None:
            logger.error("gene_a (5' fusion partner) must be provided.")
            return
        super().__post_init__()
        if not self.has_json():
            return
        self.annotate_response()

    def update_url(self):
        """Build the structural-variant annotation URL."""
        if self.gene_a is None:
            logger.error("gene_a (5' fusion partner) must be provided.")
            return
        params = [f"hugoSymbolA={self.gene_a}"]
        if self.gene_b is not None:
            params.append(f"hugoSymbolB={self.gene_b}")
        params.append(f"structuralVariantType={self.sv_type}")
        params.append(f"isFunctionalFusion={str(self.is_functional).lower()}")
        if self.tumor_type is not None:
            params.append(f"tumorType={self.tumor_type}")
        self.url_query = f"{self.url}/annotate/structuralVariants?" + "&".join(params)

    @property
    def _label(self) -> str:
        """Fusion label for log messages."""
        partner = self.gene_b if self.gene_b is not None else "?"
        return f"{self.gene_a}-{partner}"


@dataclass
class OncoKBGenomicChange(OncoKB):
    """OncoKB API client for a mutation annotated by genomic change.

    Annotates via ``/annotate/mutations/byGenomicChange``, which takes a
    ``genomicLocation`` of ``chromosome,start,end,ref,alt`` and resolves the
    alteration on **OncoKB's own transcript**. This matters because OncoKB does
    not use one frame for every gene: FGFR1 is annotated on the MSKCC-override
    isoform (N577K) while TGFBR2 is annotated on the UniProt canonical (R528H),
    so a protein change taken from one study's transcript is queried against the
    wrong residue for some genes. Genomic coordinates are transcript-independent,
    so the same input is correct for every gene.

    The response schema mirrors :class:`OncoKBProteinChange` (same ``highest*Level``
    / ``treatments`` fields), so :meth:`OncoKB.annotate_highest_level` and
    :meth:`OncoKB.get_treatments` are reused. The alteration OncoKB resolved is
    kept in :attr:`alteration`, since it is the caller's only way to know which
    frame the annotation refers to.
    """

    genomic_location: str | None = None
    """``chromosome,start,end,ref,alt`` (e.g. ``"7,140453136,140453136,A,T"``); required."""
    reference_genome: str = "GRCh37"
    """Genome build the coordinates are on (GRCh37 or GRCh38)."""
    tumor_type: str | None = None
    """OncoTree code to sharpen therapeutic levels; None for tissue-agnostic."""
    dict_highest_level: dict[str, int] = field(
        default_factory=lambda: {
            "Sensitive": None,
            "Resistance": None,
            "Diagnostic_Implication": None,
            "Prognostic_Implication": None,
            "FDA": None,
        }
    )
    """Dictionary to store the highest level of evidence for the mutation."""
    list_treatment: list[str] = field(default_factory=list)
    """List of treatments associated with the mutation."""
    gene_name: str | None = None
    """HGNC symbol OncoKB resolved the coordinates to."""
    alteration: str | None = None
    """Protein change OncoKB resolved, in OncoKB's transcript frame."""
    oncogenic: str | None = None
    """Oncogenic status of the mutation."""
    vus: bool | None = None
    """Whether the mutation is a Variant of Uncertain Significance (VUS)."""
    known_effect: str | None = None
    """Effect of the mutation on the protein."""
    verbose: bool = True
    """Whether to log warnings for missing data."""

    def __post_init__(self):
        """Initialize the OncoKBGenomicChange client."""
        if self.genomic_location is None:
            logger.error("genomic_location must be provided.")
            return
        super().__post_init__()
        if not self.has_json():
            return

        json_data = self._json

        # the query echo names the gene/alteration OncoKB mapped the coordinates
        # to; a location outside any annotated gene echoes empty values
        dict_query = json_data.get("query") or {}
        self.gene_name = dict_query.get("hugoSymbol", None)
        self.alteration = dict_query.get("alteration", None)
        self.annotate_response()

    def update_url(self):
        """Build the genomic-change annotation URL."""
        if self.genomic_location is None:
            logger.error("genomic_location must be provided.")
            return
        self.url_query = (
            f"{self.url}/annotate/mutations/byGenomicChange"
            f"?genomicLocation={self.genomic_location}"
            f"&referenceGenome={self.reference_genome}"
        )
        if self.tumor_type is not None:
            self.url_query += f"&tumorType={self.tumor_type}"

    @property
    def _label(self) -> str:
        """Genomic-location label for log messages."""
        if self.gene_name is not None and self.alteration is not None:
            return f"{self.gene_name}_{self.alteration} ({self.genomic_location})"
        return str(self.genomic_location)


# record keys whose values are lists (gene aliases); json-encoded when writing to CSV
LIST_COLUMNS = ("geneAliases",)
"""Record keys whose values are lists; json-encoded when writing to CSV."""


@dataclass
class OncoKBCancerGeneList(RESTAPIClient):
    """Client for the OncoKB cancer gene list endpoint.

    Fetches the full OncoKB cancer gene list (``/utils/cancerGeneList``) in a
    single network call, exposing the raw JSON in ``_json`` and a tidy table in
    ``_df``. The endpoint is public (no token required), so this subclasses the
    plain :class:`RESTAPIClient` rather than the token-bearing :class:`OncoKB`
    hierarchy used for therapeutic-level/variant annotations. Mirrors the
    cancerhotspots client: query once, filter client-side via :meth:`get_gene`,
    and round-trip to CSV via :meth:`to_csv` / :meth:`from_csv`.
    """

    url: str = "https://www.oncokb.org/api/v1/utils/cancerGeneList"
    """URL for the OncoKB cancer gene list endpoint."""
    _json: list | None = field(init=False, default=None)
    _df: pd.DataFrame | None = field(init=False, default=None)

    def __post_init__(self):
        self.query_api()

    def query_api(self) -> None:
        """Query the OncoKB cancer gene list endpoint and populate ``_json`` and ``_df``."""
        res = requests_wrapper.get_cached_session().get(self.url)
        self._stamp_from_response(res)
        self.check_response(res)

        if res.ok:
            self._json = res.json()
            self._df = pd.DataFrame(self._json)
        else:
            logger.error("Error querying OncoKB cancer gene list: %s", res.status_code)
            self._json = None
            self._df = None

    @property
    def df(self) -> pd.DataFrame | None:
        """Cancer gene list as a DataFrame (one row per gene)."""
        return self._df

    def get_gene(self, hugo_symbol: str) -> pd.DataFrame:
        """Return the cancer gene list record(s) for a single gene.

        Parameters
        ----------
        hugo_symbol : str
            HGNC gene symbol to filter on (e.g. ``"BRAF"``).

        Returns
        -------
        pd.DataFrame
            Rows of :attr:`df` whose ``hugoSymbol`` matches; empty if none.
        """
        if self._df is None:
            return pd.DataFrame()
        return self._df[self._df["hugoSymbol"] == hugo_symbol].reset_index(drop=True)

    def to_csv(self, path: str) -> None:
        """Write the cancer gene list to CSV, json-encoding list-valued columns.

        Parameters
        ----------
        path : str
            Output CSV path.
        """
        if self._df is None:
            logger.warning("No data to write; query returned no records.")
            return
        df = self._df.copy()
        for col in LIST_COLUMNS:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: json.dumps(x) if isinstance(x, list) else x
                )
        df.to_csv(path, index=False)

    @staticmethod
    def read_csv(path: str) -> pd.DataFrame:
        """Read a cancer gene list written by :meth:`to_csv` back into a DataFrame.

        Inverts :meth:`to_csv`: json-decodes the list-valued columns.

        Parameters
        ----------
        path : str
            Path to a CSV previously written by :meth:`to_csv`.

        Returns
        -------
        pd.DataFrame
            Cancer gene list equivalent to :attr:`df`.
        """
        df = pd.read_csv(path)
        for col in LIST_COLUMNS:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: json.loads(x) if isinstance(x, str) else x
                )
        return df

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "OncoKBCancerGeneList":
        """Build a client from an existing table without querying the API.

        Bypasses ``__post_init__`` (which would issue the network query) via
        ``object.__new__`` and sets ``_df`` directly, so cached data can be
        reloaded offline. ``_json`` is left None.

        Parameters
        ----------
        df : pd.DataFrame
            Cancer gene list table (e.g. from :meth:`read_csv` or :attr:`df`).

        Returns
        -------
        OncoKBCancerGeneList
            Instance backed by ``df``; :meth:`get_gene` works as usual.
        """
        obj = object.__new__(cls)
        obj.query_datetime = None
        obj.from_cache = None
        obj._json = None
        obj._df = df
        return obj

    @classmethod
    def from_csv(cls, path: str) -> "OncoKBCancerGeneList":
        """Build a client from a CSV written by :meth:`to_csv`, without querying.

        Parameters
        ----------
        path : str
            Path to a CSV previously written by :meth:`to_csv`.

        Returns
        -------
        OncoKBCancerGeneList
            Instance backed by the cached table.
        """
        return cls.from_dataframe(cls.read_csv(path))
