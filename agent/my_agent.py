"""Retail support agent with a confirmation gate.

The policy says: list the action details and get an explicit "yes" before any write.
The stock agent only reads this rule in the prompt. Here the code enforces it.
"""

import re

from loguru import logger

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import generate

# Tools that change the database. Reading tools are never blocked.
WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}

YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|go ahead|confirm(ed)?|proceed|do it|do the|get it done"
    r"|sounds good|that's right|correct)\b",
    re.IGNORECASE,
)
NOT_YET = re.compile(
    r"\b(don't|do not|not|before you|before we)\s+(\w+\s+)?(go ahead|confirm|proceed|do it|cancel)\b",
    re.IGNORECASE,
)

MAX_RETRIES = 2
BLOCKED = (
    "BLOCKED: the user has not confirmed this action yet. Do not call the tool now. "
    "Write to the user: the order id, a short description of the items, what will change, "
    "and ask for an explicit yes."
)
FALLBACK = (
    "Before I change anything, please confirm: should I proceed with the action we discussed? "
    "Reply yes to continue."
)


def is_confirmed(tool_call, messages):
    """True if the agent named the order and the user's latest message says yes."""
    user_texts = [m.content for m in messages if isinstance(m, UserMessage) and m.content]
    agent_texts = [m.content for m in messages if isinstance(m, AssistantMessage) and m.content]
    if not user_texts:
        return False

    last = user_texts[-1].replace("\u2019", "'")
    said_yes = bool(YES.search(last)) and not NOT_YET.search(last)

    order_id = str(tool_call.arguments.get("order_id", "")).lstrip("#")
    order_named = any(order_id in text for text in agent_texts)  # no order_id: any agent text
    return said_yes and order_named


class MyAgent(LLMAgent):
    def _generate_next_message(self, message, state):
        # 1. Remember what just came in: a user message or tool results.
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        # 2. Ask the model. Blocked attempts live only in `attempts`, not in the real history.
        attempts = []
        for _ in range(MAX_RETRIES + 1):
            answer = generate(
                model=self.llm,
                tools=self.tools,
                messages=state.system_messages + state.messages + attempts,
                call_name="agent_response",
                **self.llm_args,
            )

            # 3. The gate: a write without a confirmation does not leave the agent.
            calls = answer.tool_calls or []
            blocked = [
                c for c in calls if c.name in WRITE_TOOLS and not is_confirmed(c, state.messages)
            ]
            if not blocked:
                return answer
            logger.warning(f"Gate blocked: {[c.name for c in blocked]}")
            attempts.append(answer)
            attempts += [ToolMessage(id=c.id, role="tool", content=BLOCKED, error=True) for c in calls]

        # 4. The model kept insisting: ask the user ourselves.
        return AssistantMessage(role="assistant", content=FALLBACK)


def create_my_agent(tools, domain_policy, **kwargs):
    return MyAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )
