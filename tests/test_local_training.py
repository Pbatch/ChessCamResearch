"""The local training script's recipe stays valid as TrainingConfig's rules change."""

from camera_chess.chessqueries.train.training_job import ALL_TRAIN_DATASETS, TrainingConfig
from scripts.train_chessqueries_local import RECIPE


def test_the_local_recipe_trains_on_every_dataset() -> None:
    config = TrainingConfig(dataset="local", run_name="test", **RECIPE)
    assert set(config.sources()) == set(ALL_TRAIN_DATASETS)
