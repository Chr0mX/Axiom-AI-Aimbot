"""core/port_probe.py: the "is something already listening here?" check both servers run before they bind."""
import socket

from core.port_probe import describe_port_conflict, port_in_use


def _listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock


def test_true_while_a_listener_exists_false_after_it_closes():
    sock = _listener()
    port = sock.getsockname()[1]
    try:
        assert port_in_use(port) is True
    finally:
        sock.close()
    assert port_in_use(port) is False


def test_a_free_port_is_not_in_use():
    sock = _listener()
    port = sock.getsockname()[1]
    sock.close()
    assert port_in_use(port) is False


def test_nonsense_ports_are_simply_not_in_use():
    for bad in (0, -1, 70000, "abc", None):
        assert port_in_use(bad) is False


def test_works_even_when_the_listener_set_so_reuseaddr():
    """The reason the probe exists: with SO_REUSEADDR a Windows bind succeeds on a port that already has a listener,
    so a bind attempt cannot be trusted; the connect probe does not care how the listener was bound."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    try:
        assert port_in_use(sock.getsockname()[1]) is True
    finally:
        sock.close()


def test_description_names_the_port_and_the_server():
    text = describe_port_conflict(8090, "Web Control")
    assert "8090" in text and "Web Control" in text and "already in use" in text
