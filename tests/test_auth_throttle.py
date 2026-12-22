from core.auth_throttle import AuthThrottle, TicketBook


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class TestAuthThrottle:
    def test_a_client_is_blocked_after_too_many_failures_and_freed_later(self):
        clock = Clock()
        t = AuthThrottle(max_failures=5, window_s=60, block_s=60, clock=clock)
        for _ in range(4):
            t.failure("10.0.0.7")
        assert t.blocked_for("10.0.0.7") == 0
        t.failure("10.0.0.7")
        assert 0 < t.blocked_for("10.0.0.7") <= 60
        clock.t += 61
        assert t.blocked_for("10.0.0.7") == 0
        t.failure("10.0.0.7")                                      # a fresh count after the block
        assert t.blocked_for("10.0.0.7") == 0

    def test_failures_spread_over_a_long_time_do_not_add_up(self):
        clock = Clock()
        t = AuthThrottle(max_failures=5, window_s=60, clock=clock)
        for _ in range(20):
            t.failure("10.0.0.7")
            clock.t += 30
        assert t.blocked_for("10.0.0.7") == 0

    def test_other_clients_are_not_affected(self):
        clock = Clock()
        t = AuthThrottle(max_failures=3, clock=clock)
        for _ in range(3):
            t.failure("10.0.0.7")
        assert t.blocked_for("10.0.0.7") > 0 and t.blocked_for("10.0.0.8") == 0

    def test_a_success_forgets_the_failures(self):
        t = AuthThrottle(max_failures=3, clock=Clock())
        t.failure("10.0.0.7"); t.failure("10.0.0.7")
        t.success("10.0.0.7")
        t.failure("10.0.0.7"); t.failure("10.0.0.7")
        assert t.blocked_for("10.0.0.7") == 0

    def test_loopback_is_never_blocked(self):
        t = AuthThrottle(max_failures=2, clock=Clock())
        for _ in range(50):
            t.failure("127.0.0.1")
            t.failure("::1")
        assert t.blocked_for("127.0.0.1") == 0 and t.blocked_for("::1") == 0

    def test_unknown_client_address_is_not_blocked(self):
        t = AuthThrottle(max_failures=1, clock=Clock())
        t.failure("")
        assert t.blocked_for("") == 0

    def test_memory_stays_bounded_when_addresses_are_sprayed(self):
        t = AuthThrottle(max_failures=3, clock=Clock(), max_clients=50)
        for i in range(5000):
            t.failure(f"10.1.{i // 250}.{i % 250}")
        assert len(t._failures) <= 50

    def test_defaults_are_generous_enough_for_a_page_load(self):
        """A browser with a stale token fires a few requests at once and then polls: that must not lock it out."""
        clock = Clock()
        t = AuthThrottle(clock=clock)
        for _ in range(12):                                         # a burst at page load
            t.failure("192.168.1.20")
        assert t.blocked_for("192.168.1.20") == 0


class TestTicketBook:
    def test_a_ticket_works_once(self):
        book = TicketBook(clock=Clock())
        ticket = book.issue()
        assert book.redeem(ticket) is True
        assert book.redeem(ticket) is False

    def test_it_expires(self):
        clock = Clock()
        book = TicketBook(ttl_s=30, clock=clock)
        ticket = book.issue()
        clock.t += 31
        assert book.redeem(ticket) is False

    def test_unknown_and_empty_tickets_are_refused(self):
        book = TicketBook(clock=Clock())
        assert book.redeem("") is False and book.redeem("nope") is False and book.redeem(None) is False

    def test_tickets_are_unique_and_unguessable(self):
        book = TicketBook(clock=Clock())
        tickets = {book.issue() for _ in range(200)}
        assert len(tickets) == 200 and all(len(t) >= 20 for t in tickets)

    def test_the_book_is_bounded(self):
        book = TicketBook(clock=Clock(), max_open=10)
        first = book.issue()
        for _ in range(30):
            book.issue()
        assert book.redeem(first) is False and len(book._open) <= 10
