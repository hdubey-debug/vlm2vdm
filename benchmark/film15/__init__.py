"""Questions about what happens over time in 15-second film clips (benchmark package; the name is a working name).

Python API:
    load_clips(data_dir=None)          the clips (clips.jsonl), one dict per clip
    load_items(data_dir=None)          the items (items.jsonl), one dict per item
    load_metadata(data_dir=None)       name, version, validated flag, counts, file hashes
    evaluate(predictions, data_dir=None)   metrics for a list of {"item_id", "answer", optional "probs"} dicts

data_dir=None means the data bundled with the package.
"""

# The benchmark's working name. The command line, the reports and the maintainers' data build all take it from
# here; renaming also means renaming this folder and editing pyproject.toml (see README, "Working name").
NAME = "film15"

# Version of this Python package (PEP 440). The version of the data is in data/metadata.json ("0.1.0-draft").
__version__ = "0.1.0.dev0"

from .data import DataError, load_clips, load_items, load_metadata  # noqa: E402
from .metrics import InvalidPredictions, evaluate  # noqa: E402

__all__ = ["NAME", "__version__", "DataError", "InvalidPredictions", "load_clips", "load_items", "load_metadata",
           "evaluate"]
