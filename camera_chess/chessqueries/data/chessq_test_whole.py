"""Uncropped (whole-photo) variant of joelseytre/chessq-test."""

from __future__ import annotations

from typing import ClassVar

from camera_chess.chessqueries.data.base import DatasetName
from camera_chess.chessqueries.data.chessq_test import ChessQTest


class ChessQTestWhole(ChessQTest):
    name = DatasetName.CHESSQ_TEST_WHOLE
    cropped: ClassVar[bool] = False
