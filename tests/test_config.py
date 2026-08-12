"""Tests for config.get_anthropic_api_key."""
import os
from unittest.mock import patch

import pytest

from config import get_anthropic_api_key


def test_get_anthropic_api_key_returns_key_when_set():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test123"}):
        assert get_anthropic_api_key() == "sk-ant-test123"


def test_get_anthropic_api_key_exits_when_missing():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(SystemExit):
            get_anthropic_api_key()
