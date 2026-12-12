"""Cross-lane (search T3.6): the bot-step analysis response model matches the search contract."""

from typing import get_type_hints

from catan_api.schemas import AnalysisAgentModel, AnalysisCandidateModel, DecisionAnalysisModel
from catan_bots.search.analysis import AnalysisAgent, AnalysisCandidate, DecisionAnalysis


def test_response_models_mirror_the_analysis_contract():
    for model, contract in (
        (DecisionAnalysisModel, DecisionAnalysis),
        (AnalysisAgentModel, AnalysisAgent),
        (AnalysisCandidateModel, AnalysisCandidate),
    ):
        assert set(model.model_fields) == set(get_type_hints(contract))
        assert all(field.is_required() for field in model.model_fields.values())
