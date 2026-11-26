"""refract: model-agnostic refusal-direction editing with exact residual-stream accounting."""

__version__ = "0.1.0"

from .directions import DirectionSet, estimate  # noqa: E402,F401
from .discovery import discover, verify_writer_map  # noqa: E402,F401
from .edit import EditSpec, Editor, Kernel, project_out  # noqa: E402,F401
from .model import ModelHandle  # noqa: E402,F401
from .wmap import WriterMap  # noqa: E402,F401
