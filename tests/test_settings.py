from pathlib import Path
from src.utils import settings

def test_settings_paths_existish():
    assert isinstance(settings.BASE_DIR, Path)
    assert isinstance(settings.DATA_DIR, Path)
    assert isinstance(settings.MODEL_DIR, Path)