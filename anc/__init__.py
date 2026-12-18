"""UpperMoons ML-enabled Adaptive Noise Cancellation (SIH26052).

Pipeline: dual-mic capture -> STFT -> CNN (speech presence per subband + noise class)
-> Subband Two-Step Decision-Directed (TSDD) gain with adaptive weighting factor
and perceptual gain factor -> overlap-add -> clean speech.
"""

from .config import ANCConfig, NOISE_CLASSES
from .engine import ANCEngine, StreamEnhancer, enhance

__all__ = ["ANCConfig", "NOISE_CLASSES", "ANCEngine", "StreamEnhancer", "enhance"]
__version__ = "0.1.0"
