"""riverload -- the RIVERLOAD competition package (Odyssea datathon, World AI Week 2026).

    from riverload import Env
    env = Env("data")                       # the competition data folder
    s = env.scenario("TR-...")              # one scenario
    env.itinerary(s.id, "B1", 12)           # when the ship is where, for any route/slot
    env.evaluate(decision, loadplan)        # cost breakdown against the real river (TRAIN only)

Everything the scorer uses is in this package: ship physics (ship.py), the timetable
(itinerary.py), the five stowage rules (stowage.py) and both metrics (metrics.py).
Participants and organisers run exactly the same code.
"""
from .constants import SHIP, COST, SLOTS
from .env import Env

__all__ = ["Env", "SHIP", "COST", "SLOTS"]
__version__ = "1.0.0"
