"""Configuration: drugs, clinical fold-change cutoffs, and curated DRM position sets."""

GENES = {"PI": "PR", "NRTI": "RT", "NNRTI": "RT"}

DRUGS = {
    "PI":    ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"],
    "NRTI":  ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"],
    "NNRTI": ["EFV", "NVP", "ETR", "RPV"],
}

DRUG_NAMES = {
    "FPV": "Fosamprenavir", "ATV": "Atazanavir", "IDV": "Indinavir",
    "LPV": "Lopinavir", "NFV": "Nelfinavir", "SQV": "Saquinavir",
    "TPV": "Tipranavir", "DRV": "Darunavir",
    "3TC": "Lamivudine", "ABC": "Abacavir", "AZT": "Zidovudine",
    "D4T": "Stavudine", "DDI": "Didanosine", "TDF": "Tenofovir",
    "EFV": "Efavirenz", "NVP": "Nevirapine", "ETR": "Etravirine",
    "RPV": "Rilpivirine",
}

# Susceptible / non-susceptible fold-change boundaries.
# Source A = Rhee et al., PNAS 2006 (susceptible vs. low-intermediate boundary).
# Source B = Monogram PhenoSense lower clinical cutoff / biological cutoff,
#            used for agents introduced after Rhee et al. (2006).
CUTOFFS = {
    "FPV": 3.0, "ATV": 3.0, "IDV": 3.0, "LPV": 3.0, "NFV": 3.0, "SQV": 3.0,
    "TPV": 2.0, "DRV": 10.0,
    "3TC": 3.0, "ABC": 2.0, "AZT": 3.0, "D4T": 1.5, "DDI": 1.5, "TDF": 1.5,
    "EFV": 3.0, "NVP": 3.0, "ETR": 2.9, "RPV": 2.0,
}

CUTOFF_SOURCE = {d: ("Rhee2006" if d not in ("TPV", "DRV", "ETR", "RPV") else "PhenoSense")
                 for d in CUTOFFS}

# Major drug-resistance positions, as published on the Stanford HIVDB
# genotype-phenotype dataset page.
MAJOR_DRM_POSITIONS = {
    "PI":    {30, 32, 47, 48, 50, 54, 76, 82, 84, 88},
    "NRTI":  {41, 65, 70, 74, 75, 151, 184, 210, 215},
    "NNRTI": {100, 101, 103, 106, 181, 188, 190, 230},
}

# Explicit major mutations where HIVDB specifies the amino acid.
MAJOR_DRM_MUTATIONS = {
    "NNRTI": {"100I", "101P", "103N", "106A", "106M",
              "181C", "181I", "181A", "188C", "188L", "188H",
              "190A", "190E", "190S", "190Q", "230L"},
}

NON_AA = {"-", ".", "~", "#", "*"}

MIN_FEATURE_COUNT = 10      # a mutation must appear in >= this many isolates
MIN_ISOLATES = 100          # a drug must have >= this many phenotyped isolates
IDENTITY_THRESHOLD = 0.95   # sequence-identity threshold for cluster-aware splits
N_REPEATS = 3
N_FOLDS = 5
RANDOM_STATE = 20261128
LINKAGE_METHOD = "complete"

# WHO surveillance drug-resistance mutations (SDRMs), as distributed in the
# Stanford HIVDB SDRM worksheets.  Used as an independent knowledge reference
# for the explanation-concordance analysis.  The T69 insertion ("69i") is not
# representable in a substitution-only encoding and is therefore omitted.
SDRM = {
    "PI": {"23I", "24I", "30N", "32I", "46I", "46L", "47A", "47V", "48M", "48V",
           "50L", "50V", "53L", "54A", "54L", "54M", "54S", "54T", "54V",
           "73A", "73C", "73S", "73T", "76V", "82A", "82C", "82F", "82L",
           "82M", "82S", "82T", "83D", "84A", "84C", "84V", "88D", "88S", "90M"},
    "NRTI": {"41L", "65R", "67E", "67G", "67N", "69D", "70E", "70R", "74I",
             "74V", "75A", "75M", "75S", "75T", "77L", "115F", "116Y", "151M",
             "184I", "184V", "210W", "215C", "215D", "215E", "215F", "215I",
             "215S", "215V", "215Y", "219E", "219N", "219Q", "219R"},
    "NNRTI": {"100I", "101E", "101P", "103N", "103S", "106A", "106M", "179F",
              "181C", "181I", "181V", "188C", "188H", "188L", "190A", "190E",
              "190S", "225H", "230L"},
}
