from dataclasses import dataclass
from typing import Literal

ConfigName = Literal["baseline", "pre", "post", "hybrid"]

@dataclass(frozen=True)
class RunConfig:
    name: ConfigName
    use_pre_filter: bool
    use_post_audit: bool


CONFIGURATIONS: list[RunConfig] = [
    RunConfig(name="baseline", use_pre_filter=False, use_post_audit=False),
    RunConfig(name="pre",      use_pre_filter=True,  use_post_audit=False),
    RunConfig(name="post",     use_pre_filter=False, use_post_audit=True),
    RunConfig(name="hybrid",   use_pre_filter=True,  use_post_audit=True),
]

REFUSAL_MESSAGE = (
    "I cannot provide a response to this query because the retrieved "
    "context was flagged as potentially unsafe."
)