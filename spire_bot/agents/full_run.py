from .base import CompositeAgent
from spire_bot.macro import WatcherMacroAgent
from spire_bot.search.combat_search import WatcherCombatSearchAgent


class SearchFullRunAgent(CompositeAgent):
    def __init__(self):
        super().__init__(WatcherCombatSearchAgent(), WatcherMacroAgent())


class ImitationFullRunAgent(CompositeAgent):
    def __init__(self, checkpoint="artifacts/watcher_imitation_best.pt"):
        from spire_bot.ml.imitation_agent import ImitationWatcherCombatAgent
        super().__init__(ImitationWatcherCombatAgent(checkpoint, confidence=.62), WatcherMacroAgent())
