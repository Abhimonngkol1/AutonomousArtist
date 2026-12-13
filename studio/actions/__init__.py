"""Action registry for the studio scheduler."""

from .base import StubAction
from .critique import CritiqueAction
from .decide import DecideAction
from .develop import DevelopAction
from .experiment import ExperimentAction
from .publish import PublishAction
from .read_book import ReadBookAction
from .reflect import ReflectAction
from .research import ResearchAction
from .rest import RestAction
from .seek_inspiration import SeekInspirationAction
from .series import EndSeriesAction, StartSeriesAction
from .study_artwork import StudyArtworkAction


def get_actions() -> dict[str, StubAction]:
    """Create the Phase 0 action menu."""
    actions = (
        SeekInspirationAction(),
        StudyArtworkAction(),
        ResearchAction(),
        ReadBookAction(),
        ReflectAction(),
        StartSeriesAction(),
        EndSeriesAction(),
        ExperimentAction(),
        DevelopAction(),
        CritiqueAction(),
        DecideAction(),
        PublishAction(),
        RestAction(),
    )
    return {action.name: action for action in actions}
