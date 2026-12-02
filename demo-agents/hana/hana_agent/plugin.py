"""What this agent adds to the harness. Every hook is optional.

Start with none. The harness already runs the investigator, the mutator, and
``submit_change_set`` behind one approval, on plain tool arguments. Add a hook
when the model gets something wrong that code can get right:

- ``draft_handlers``: the mutator drafts a write in labels (a name, a category)
  and a handler resolves it to the tool's real ids, checks the whole batch, and
  reads back what was created. Implement ``Freshness`` (``assume`` / ``stale``)
  to re-read those records after approval, before each write.
- ``plan_model``: a Pydantic model for the mutator's structured reply, when
  the default ``CudPlan`` does not fit your records.
- ``projections``: middleware that trims large read results before the
  investigator sees them.
- ``labels``: the progress text the user sees while the agent works.
"""

from __future__ import annotations

from deep_agents_sdk.plugin import DomainPlugin

plugin = DomainPlugin(name="hana-agent")
