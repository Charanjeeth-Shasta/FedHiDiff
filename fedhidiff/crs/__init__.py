"""CRS (Clinical Realism Score) gate: KID + radiomic distance + morphology."""
from fedhidiff.crs.gate import SIGNALS, CRSGate
from fedhidiff.crs.kid import KIDScorer, kid
from fedhidiff.crs.morphology import MorphScorer
from fedhidiff.crs.radiomics_feats import RadiomicsExtractor, RadiomicsScorer