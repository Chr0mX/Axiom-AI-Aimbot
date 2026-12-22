import pytest

from core import origin_policy as op


class TestHostnameOf:
    @pytest.mark.parametrize("value,expected", [
        ("PC:8765", "pc"), ("192.168.1.5:8080", "192.168.1.5"), ("[::1]:8765", "::1"), ("localhost", "localhost"),
        ("http://Gaming-PC:8080", "gaming-pc"), ("https://example.com/path?x=1", "example.com"),
        ("http://[fe80::1]:80", "fe80::1"), ("", ""), (None, ""), ("null", "null"), ("pc.", "pc"), ("http://", "")])
    def test_parsing(self, value, expected):
        assert op.hostname_of(value) == expected


class TestLocalNames:
    @pytest.mark.parametrize("host", [
        "192.168.1.5", "10.0.0.2", "::1", "fe80::1", "localhost", "gaming-pc", "pc.local", "nas.lan", "x.home.arpa",
        "box.internal", "a.b.localdomain"])
    def test_local(self, host):
        assert op.is_local_name(host)

    @pytest.mark.parametrize("host", ["evil.example", "axiom.mydomain.com", "attacker.com", ""])
    def test_not_local(self, host):
        assert not op.is_local_name(host)

    def test_own_name_and_the_allow_list_extend_it(self):
        assert op.is_local_name("pc.corp.example", own=["pc.corp.example"])
        assert op.is_local_name("axiom.mydomain.com", extra=["axiom.mydomain.com"])
        assert op.extra_allowed_hosts({"AXIOM_ALLOWED_HOSTS": " A.com, b.org ,"}) == ("a.com", "b.org")
        assert op.extra_allowed_hosts({}) == ()


class TestCheck:
    def test_a_page_served_by_this_server_is_allowed(self):
        assert op.check("http://192.168.1.5:8080", "192.168.1.5:8765") == (True, "")
        assert op.check("http://gaming-pc:8080", "gaming-pc:8765") == (True, "")
        assert op.check("http://localhost:8080", "127.0.0.1:8765") == (True, "")      # the loopback names agree

    def test_no_origin_means_not_a_browser_page(self):
        assert op.check(None, "192.168.1.5:8765")[0] is True
        assert op.check("", "pc:8765")[0] is True

    def test_another_site_is_refused(self):
        ok, why = op.check("http://evil.example", "192.168.1.5:8765")
        assert ok is False and "was not served by this server" in why
        assert op.check("http://192.168.1.99:8080", "192.168.1.5:8765")[0] is False     # a page on another LAN machine

    def test_null_origin_is_refused(self):
        assert op.check("null", "192.168.1.5:8765")[0] is False

    def test_dns_rebinding_is_refused(self):
        """The attacker's page and the request agree on a name that is not a local one."""
        ok, why = op.check("http://evil.example:8080", "evil.example:8765")
        assert ok is False and "not a local address" in why

    def test_a_named_allowed_host_works(self):
        assert op.check("https://axiom.mydomain.com", "axiom.mydomain.com:8765", extra=["axiom.mydomain.com"])[0] is True

    def test_a_page_without_a_host_header_is_refused_but_a_plain_client_without_one_is_not(self):
        assert op.check("http://pc:8080", None)[0] is False                # browsers always send Host
        assert op.check(None, None)[0] is True                              # a raw HTTP/1.0 script

    def test_a_same_origin_get_has_no_origin_but_still_needs_a_local_host(self):
        assert op.check(None, "192.168.1.5:8080")[0] is True
        assert op.check(None, "evil.example:8080")[0] is False              # rebinding also works without an Origin
