"""Shared data contracts and codecs used by Hi3R-VLA data-generation pipelines.

    contract.py   RGB-D camera columns and depth ranges (Hi3R-VLA contract)
    features.py   DatasetSpec -> LeRobot ``features`` (parquet columns), column-name constants
    segmasks.py  shared LMDB codec for segmentation masks

Dataset writers, validators, and dataset-specific annotation records live with their
data-generation adapters. numpy / json / pydantic / lmdb / msgpack only: no simulator imports.
"""
SCHEMA_VERSION = 1
