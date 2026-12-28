"""The stock user simulator with one fix: it cannot leave in the same message where it agrees or asks for something.

The stock simulator often says "Yes, go ahead" and ends the dialog at once, so the agent never gets a turn
to make the change. Here the code removes that ###STOP### and the simulator waits for the answer.
Everything else, including the prompt, stays the same.
"""

import re

from loguru import logger

from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import STOP

# A consent or a new request: the customer still expects the agent to do something.
PENDING = re.compile(
    r"\b(yes|yeah|yep|go ahead|confirm(ed)?|proceed|do it|actually|just do|instead|i want|i'd like|can you|please)\b",
    re.IGNORECASE,
)


def hold_stop(text):
    """The text without STOP if the customer still expects an action, otherwise the text as it was."""
    if not text or STOP not in text:
        return text
    said = text.split(STOP)[0].strip()  # after STOP the model sometimes thinks aloud
    return said if PENDING.search(said) else text


class PatientUser(UserSimulator):
    def _generate_next_message(self, message, state):
        reply = super()._generate_next_message(message, state)
        kept = hold_stop(reply.content)
        if kept != reply.content:
            logger.warning(f"Simulator tried to leave too early: {kept[-80:]!r}")
            reply.content = kept
        return reply
