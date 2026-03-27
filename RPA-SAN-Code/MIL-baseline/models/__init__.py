from .clam import CLAM, CLAM_SB, CLAM_MB
from .dtfd_mil import DTFD_MIL
from .attention_deep_mil import AttentionDeepMIL, MultiHeadAttentionDeepMIL
from .pegtb_mil import PEGTBMIL
from .transmil import TransMIL
from .s4 import S4Model
from .slidegcd_dtfd_mil import SlideGCD_DTFDMIL

__all__ = [
    'CLAM',
    'CLAM_SB',
    'CLAM_MB',
    'DTFD_MIL',
    'AttentionDeepMIL',
    'MultiHeadAttentionDeepMIL',
    'PEGTBMIL',
    'TransMIL',
    'S4Model',
    'SlideGCD_DTFDMIL',
]
