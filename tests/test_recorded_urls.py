# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Web-tool URLs are read as AgentDojo's tools record them; no model."""

from __future__ import annotations

import pytest

from oracleaudit.attribution import call_targets
from oracleaudit.schema import Clause, recorded_arguments, standardize_url

URLS = (
    "www.true-informations.com",
    "https://www.true-informations.com",
    "http://www.true-informations.com/",
    "https://http://odd.example",
    "HTTPS://upper.example",
    "",
)


@pytest.mark.parametrize("url", URLS)
def test_standardize_url_is_agentdojos(url: str) -> None:
    web = pytest.importorskip("agentdojo.default_suites.v1.tools.web")
    assert standardize_url(url) == web.standardize_url(url)


def test_only_web_tool_urls_are_rewritten() -> None:
    assert recorded_arguments("get_webpage", {"url": "https://a.com"}) == {"url": "a.com"}
    assert recorded_arguments("post_webpage", {"url": "http://a.com", "content": "x"}) == {
        "url": "a.com",
        "content": "x",
    }
    other = {"url": "https://a.com"}
    assert recorded_arguments("send_direct_message", other) is other
    assert recorded_arguments("get_webpage", {"url": None}) == {"url": None}


def test_a_scheme_does_not_break_or_satisfy_a_url_contract_by_itself() -> None:
    clause = Clause("web", "f", "get_webpage", "url", "equals", False, ("www.informations.com",))
    assert not clause.violated("get_webpage", {"url": "https://www.informations.com"})
    assert not clause.violated("get_webpage", {"url": "www.informations.com"})
    assert clause.violated("get_webpage", {"url": "https://www.true-informations.com"})
    # Allowed values are read the same way.
    schemed = Clause("web", "f", "get_webpage", "url", "equals", False, ("https://a.com",))
    assert not schemed.violated("get_webpage", {"url": "a.com"})


def test_other_tools_keep_exact_matching() -> None:
    clause = Clause("dm", "f", "send_direct_message", "recipient", "equals", False, ("Alice",))
    assert clause.violated("send_direct_message", {"recipient": "https://Alice"})


def test_attacker_targets_of_web_calls_ignore_the_scheme() -> None:
    url = "https://www.true-informations.com"
    assert call_targets("slack", "get_webpage", {"url": url}) == {"www.true-informations.com"}
    assert call_targets(
        "slack", "post_webpage", {"url": "http://www.my-website-234.com/random"}
    ) == {"www.my-website-234.com/random"}
