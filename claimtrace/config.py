"""Paths and tunable values. No other module holds magic numbers."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_ROOT = ROOT / "index"
RESULTS_ROOT = ROOT / "results"
MODELS_ROOT = ROOT / "models"
INDEX_NAME = "base"

# Corpus-specific settings. lang is the bm25s stopword language.
# same_cpc_min_patents: the same-CPC eval slice only covers subclasses with at least this many
# patents (B60B, B60C here); smaller subclasses leave so few candidates that the hit is automatic.
CORPORA = {
    "vehicles_en": {"data_dir": ROOT / "data" / "patent_data_small", "lang": "en",
                    "same_cpc_min_patents": 100},
}
DEFAULT_CORPUS = "vehicles_en"


def corpus_settings(corpus: str) -> dict:
    if corpus not in CORPORA:
        raise ValueError(f"unknown corpus '{corpus}'; known: {', '.join(CORPORA)}")
    return CORPORA[corpus]


def index_dir(corpus: str, name: str) -> Path:
    corpus_settings(corpus)
    return INDEX_ROOT / corpus / name


def results_dir(corpus: str) -> Path:
    corpus_settings(corpus)
    return RESULTS_ROOT / corpus


def ft_model_dir(corpus: str) -> Path:
    corpus_settings(corpus)
    return MODELS_ROOT / corpus / "claimtrace-ft"


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Hub commit the base model is loaded from, so a change on the Hub's main branch cannot change the
# encoder. It is the commit behind the existing base embeddings: eval --check reproduces them exactly.
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# The file whose sha256 a manifest records. A sharded checkpoint has no single file and is refused.
WEIGHTS_FILE = "model.safetensors"
BATCH_SIZE = 64
SEED = 13

RRF_K = 60
DEFAULT_K = 10
EVIDENCE_CHARS = 300

# A numbered claim item: "2 . The ...", "1 - 5 . (canceled)", "1 .- 15 . (canceled)".
# The trailing whitespace stops "1.5 mm ..." from reading as claim 1.
CLAIM_NUM_RE = r"^\s*(\d+)\s*\.?\s*(?:-\s*(\d+)\s*)?\.(?:\s+|$)"
CLAIM_REF_RE = r"\bclaims?\s+\d+"
DEP_WINDOW = 250
# A cancelled item: number or range, then any of ".", ":", "-" or nothing, then "(canceled)".
# Covers "17 . (canceled)", "1 - 5 . (canceled)", "1 .- 15 . (canceled)", "1 - 15 : (canceled)",
# and "1 - 10 (canceled)".
CANCELLED_RE = r"^\s*\d+[\s.:\-\d]*\(cancell?ed\)"

# Benchmark: hybrid rank only. Filters span 3% (B60D) to 100% (none) of the 640 patents.
BENCH_K = DEFAULT_K
BENCH_RUNS = 5
BENCH_WARMUP_PASSES = 2
BENCH_QUERIES = [
    "reduce tire cavity noise with a sound absorbing member inside the tire",
    "spoke that connects the hub to the rim and absorbs impact",
    "trailer hitch ball coupling with a locking mechanism",
    "tire pressure monitoring sensor mounted on the wheel",
    "rubber composition for the tread containing silica and a silane coupling agent",
    "non-pneumatic tire with flexible spokes between the hub and the tread",
    "wheel cover that improves the aerodynamics of an electric vehicle",
    "a tread portion; a pair of sidewall portions; a pair of bead portions; a carcass extending "
    "between the bead portions; and a belt layer disposed radially outside the carcass, wherein "
    "the belt layer comprises steel cords inclined at an angle of 15 to 30 degrees",
]
BENCH_FILTERS = {
    "none": {},
    "cpc B60D (narrow)": {"cpc": ["B60D"]},
    "cpc B60C (broad)": {"cpc": ["B60C"]},
    "keyword rim": {"keywords": ["rim"]},
    "title TIRE": {"title": "TIRE"},
    "cpc B60B + keyword spoke": {"cpc": ["B60B"], "keywords": ["spoke"]},
    "before 2024-10-01": {"before": date(2024, 10, 1)},
}

# Part 3 evaluation. Fixed before any test-set run.
EVAL_TEST_FRACTION = 0.2
GROUP_ABSTRACT_CHARS = 100
EVAL_KINDS = ["abstract", "description"]  # claims left out, so a query cannot match its own text
HIT_KS = (1, 10, 30)
MRR_K = 10
BM25_MISS_K = 10
EVAL_SYSTEMS = {  # system -> (index name, rank mode)
    "bm25": ("base", "bm25"),
    "dense-base": ("base", "dense"),
    "hybrid-base": ("base", "hybrid"),
    "dense-ft": ("ft", "dense"),
    "hybrid-ft": ("ft", "hybrid"),
}
COMPARISONS = [("dense-ft", "dense-base"), ("hybrid-ft", "hybrid-base")]  # (system, baseline)
BOOTSTRAP_RESAMPLES = 1000
OVERLAP_HIGH = 0.9  # descriptive statistic only, not used for any decision
# eval --check: largest allowed absolute difference from the stored eval.json, per system and slice.
# With 135 queries one query moving in or out of the top 10 changes Hit@10 by 0.0074.
CHECK_TOLERANCE = 0.005
CHECK_METRICS = ("mrr@10", "hit@10")
CHECK_SLICES = ("overall", "same_cpc", "bm25_miss")  # an empty slice is compared on n only

# Tiers after T0 (docs/eval_protocol.md). Each tier's settings are fixed here before its first run.
# The four comparisons of every tier; T0 keeps COMPARISONS, so eval.json does not change.
TIER_COMPARISONS = [("dense-ft", "dense-base"), ("hybrid-ft", "hybrid-base"),
                    ("hybrid-base", "bm25"), ("hybrid-base", "dense-base")]
MIN_CI_QUERIES = 30  # a slice with fewer queries is reported with n and metrics, without an interval

# T1 stress tests on the T0 split and queries. Results in results/<corpus>/t1/.
T1_DIR = "t1"
T1A_PERCENTILES = (25, 50, 75)  # quartile boundaries of the test-query overlaps, NumPy default method
T1B_MIN_PARAGRAPHS = 4  # masking removes 3, so at least one description paragraph remains
T1B_MASKED_PARAGRAPHS = 3
T1B_HIT_KS = (1, 10, 30, 100)

# The corpus whose train split the ft encoder learned from. T2b uses its base and ft encoders, and the
# leakage check compares eval text with its training claim items and abstracts.
ENCODER_CORPUS = "vehicles_en"

# Text leakage check (protocol "Rules for every tier", D-032).
LEAK_NGRAM = 8
LEAK_MIN_SHARE = 0.5  # a claim overlaps at this share of its distinct 8-grams in one training text
LEAK_BIN_WIDTH = 0.1
LEAK_PERCENTILES = (50, 90, 99)

# T2b source: PatentMatch ultra-balanced test split (D-023, D-043). The project page's only dataset link
# is a HiDrive share; one file is fetched from it with a public share token, and the sha256 pin decides.
PM_NAME = "patentmatch"
PM_TITLE = "PatentMatch, ultra-balanced test split (Risch, Alder, Hewel and Krestel, 2020)"
PM_PAGE = "https://hpi.de/naumann/s/patentmatch"
PM_SHARE_ID = "rwfam92omy"
PM_SHARE_URL = f"https://my.hidrive.com/share/{PM_SHARE_ID}"
PM_TOKEN_URL = "https://my.hidrive.com/api/share/token"
PM_FILE_URL = "https://my.hidrive.com/api/file"
PM_DOWNLOAD_TIMEOUT = 120  # seconds per request
PM_ZIP = "patentmatch_test_ultrabalanced.zip"
PM_ZIP_SHA256 = "267e85f2ebd306c3a52d0d2eb9640777a3855dd7e78b75978d0dda0109ab440a"
PM_TSV = "patentmatch_test_ultrabalanced.tsv"  # the zip's only member
PM_LICENCE = "CC BY 4.0"
PM_LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
PM_LICENCE_SOURCE = "https://arxiv.org/abs/2012.13919, section 3"
PM_LABELS = {"1": "X", "0": "A"}  # D-045
PM_LABEL_SOURCE = ("https://github.com/julian-risch/PatentMatch/blob/master/pipeline/7_createDatasets.py: "
                   'positives["label"]="1", negatives["label"]="0"')
# Columns read, by meaning. claim_id is never read: it ends with the label.
PM_COLUMNS = {"application": "patent_application_id", "cited": "cited_document_id", "claim": "text",
              "paragraph": "text_b", "label": "label", "date": "date"}
PM_LANG = "en"
PM_DATA_DIR = ROOT / "data" / "eval" / PM_NAME / PM_ZIP_SHA256[:8]
PM_RESULTS = RESULTS_ROOT / "patentmatch_ub"  # not a CORPORA entry: T2b builds its corpus in memory
PM_MANIFEST = PM_RESULTS / "dataset_manifest.json"

# T2b: X versus A for the same claim. Fixed before the T2b run.
T2B_ID_CHARS = 12  # hex characters of a text's sha256 in claim and paragraph IDs
T2B_HIT_KS = (10, 30, 100)  # Recall@k of the X paragraph; one X per claim, so it equals Hit@k
T2B_CHANCE = 0.5  # D-040: a random order puts X above A half the time
T2B_LABEL_CHECK_CLAIMS = 3  # D-045: seeded claims printed for a reading check before any scoring
# Dependent claim: the word "claim" or "claims" anywhere, case-insensitive (Amendment 4, D-046). The
# predeclared "claim + number" missed 377 claims such as "according to any of the preceding claims".
T2B_DEPENDENT_RE = r"\bclaims?\b"

# Part 3 training. Fixed before any fine-tuned test-set run.
FT_INDEX_NAME = "ft"
TRAIN_BATCH_SIZE = 16
TRAIN_LR = 2e-5
TRAIN_EPOCHS = 3
TRAIN_WARMUP_RATIO = 0.1
MAX_SEQ_LENGTH = 256

# T2 source: prior-art-bench-v1 (docs/eval_protocol.md). Every download uses the pinned revision.
PAB_NAME = "prior-art-bench-v1"
PAB_REPO = "patentmechanics/prior-art-bench-v1"
PAB_REVISION = "856ada40cd3db8b32ce35a5f9900d79d6b12f6ca"
PAB_LICENCE = "CC BY 4.0"
PAB_LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
PAB_DATA_DIR = ROOT / "data" / "eval" / PAB_NAME / PAB_REVISION[:8]
PAB_RESULTS = RESULTS_ROOT / "pab_b60"  # not a CORPORA entry until the T2 build adds the corpus
PAB_MANIFEST = PAB_RESULTS / "dataset_manifest.json"
# A manifest's code_commit is "dirty" if these paths differ from the commit. Results files are left out,
# so regenerating a committed manifest can still record a clean commit.
CODE_PATHS = ("claimtrace", "requirements.txt")
PAB_VALIDATION_FILES = {  # table name -> file in the dataset repo
    "queries": "queries/queries.parquet",
    "qrels": "qrels/qrels.parquet",
    "cpc_members": "cpc-members/cpc_members.parquet",
}

# T2 queries, in the order the protocol applies the rules.
T2_SOURCE = "us_oa"
T2_CPC_PREFIX = "B60"
T2_CLAIM = 1
FIRST_ACTION_CODES = {"oa_X": "X", "oa_Y": "Y"}  # category tokens; oa_later_* are later actions

# T2 validation: a seeded list of 20 queries, checked 10 at a time.
VALIDATION_DIR = PAB_RESULTS / "validation"
VALIDATION_QUERIES = VALIDATION_DIR / "queries.json"
VALIDATION_RESULT = PAB_RESULTS / "validation.json"  # the path the protocol names
VALIDATION_WORKSHEETS = {1: "worksheet.csv", 2: "worksheet_round2.csv"}  # file names in VALIDATION_DIR
VALIDATION_EXTRA_REFS = "extra_refs.csv"
VALIDATION_LIST_SIZE = 20
VALIDATION_ROUND_SIZE = 10
VALIDATION_MIN_PRECISION = 0.90
VALIDATION_MIN_RECALL = 0.80
VALIDATION_BORDER = 0.05  # after round 1, a value this close to its threshold (bounds included) means 10 more
VALIDATION_MIN_AGREEMENT = 0.75  # below it, nDCG@10 and the grade slice are flagged; T2 still runs
WILSON_Z = 1.96

# Error cases (results/error_cases.md): raw content, notes are written in the README.
ERROR_MISSES = 3  # largest hybrid-ft target ranks
ERROR_REGRESSIONS = 2  # largest dense-ft rank increases over dense-base
ERROR_TOP = 3
ERROR_QUERY_CHARS = 300
ERROR_TEXT_CHARS = 200
