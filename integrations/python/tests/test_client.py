"""DuxxDBClient behaviour that does not need a running server."""

from __future__ import annotations

from duxxdb_integrations.client import DuxxDBClient


class StubRedis:
    """Mimics redis-py: the PING callback turns ``PONG`` into ``True``."""

    def ping(self) -> bool:
        return True

    def execute_command(self, *args):
        if args[0] == "PING":
            return True
        raise AssertionError(f"unexpected command {args!r}")


def test_ping_is_true_when_the_server_answers() -> None:
    # Regression: ping() compared the reply with "PONG" and was always False.
    client = DuxxDBClient.__new__(DuxxDBClient)
    client._r = StubRedis()
    assert client.ping() is True
