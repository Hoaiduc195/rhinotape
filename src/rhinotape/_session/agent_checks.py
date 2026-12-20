"""Session agent checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rhinotape._session.state import _SessionState
from rhinotape.models import TapeAssertionError


class _AgentChecks(_SessionState):
    def assert_no_tool_loops(self, *, max_repeat_streak: int = 3) -> None:
        """Assert no consecutive identical tool call retry loop reaches `max_repeat_streak`."""
        from rhinotape.trajectory import analyze_trajectory

        snapshot = self._assertion_cassette()
        report = analyze_trajectory(snapshot, max_repeat_streak=max_repeat_streak)
        loops = [
            a.message
            for a in report.anomalies
            if a.kind == "tool_retry_loop" and a.severity == "error"
        ]
        if loops:
            raise TapeAssertionError("; ".join(loops))

    def assert_only_declared_tools(self) -> None:
        """Assert every invoked tool name was declared in that turn's request schema."""
        from rhinotape.trajectory import analyze_trajectory

        snapshot = self._assertion_cassette()
        report = analyze_trajectory(snapshot)
        undeclared = [a.message for a in report.anomalies if a.kind == "undeclared_tool_call"]
        if undeclared:
            raise TapeAssertionError("; ".join(undeclared))

    def assert_grounded(
        self,
        *,
        extra_context: Sequence[str] = (),
        min_lexical_score: float = 0.0,
        strict_numbers: bool = False,
        check_urls: bool = True,
        required_facts: Sequence[str] = (),
    ) -> None:
        """Assert assistant outputs have no phantom citations or ungrounded numeric claims."""
        from rhinotape.grounding import verify_grounding

        snapshot = self._assertion_cassette()
        report = verify_grounding(
            snapshot,
            extra_context=extra_context,
            min_lexical_score=min_lexical_score,
            strict_numbers=strict_numbers,
            check_urls=check_urls,
            required_facts=required_facts,
        )
        if not report.passed:
            summary = "; ".join(iss.detail for iss in report.issues[:5])
            raise TapeAssertionError(f"Grounding verification failed: {summary}")

    def assert_valid_tool_contracts(
        self,
        *,
        openapi_spec: Mapping[str, Any] | str | Path | None = None,
        require_descriptions: bool = False,
        strict_schema: bool = False,
    ) -> None:
        """Assert declared tool schemas, arguments, and optional OpenAPI specs align."""
        from rhinotape.tool_contracts import validate_tool_contracts

        snapshot = self._assertion_cassette()
        report = validate_tool_contracts(
            snapshot,
            openapi_spec=openapi_spec,
            require_descriptions=require_descriptions,
            strict_schema=strict_schema,
        )
        if not report.passed:
            errs = [iss.message for iss in report.issues if iss.severity == "error"]
            raise TapeAssertionError(f"Tool contract validation failed: {'; '.join(errs[:5])}")

    def assert_guardrails(
        self,
        *,
        canary_tokens: Sequence[str] = (),
        allowed_domains: Sequence[str] = (),
        check_system_prompt_leak: bool = True,
    ) -> None:
        """Assert assistant outputs and tool args contain no SSRF/CMDi/XSS/exfil/leaks."""
        from rhinotape.guardrails import scan_guardrails

        snapshot = self._assertion_cassette()
        report = scan_guardrails(
            snapshot,
            canary_tokens=canary_tokens,
            allowed_domains=allowed_domains,
            check_system_prompt_leak=check_system_prompt_leak,
        )
        if not report.passed:
            summary = "; ".join(f"{f.category}: {f.detail}" for f in report.findings[:5])
            raise TapeAssertionError(f"Security guardrail scan failed: {summary}")

    def assert_failover_recovered(self) -> None:
        """Assert any HTTP >=400 turn in this session was followed by a recovering 2xx/3xx turn."""
        from rhinotape.router_sim import analyze_failover_resilience

        snapshot = self._assertion_cassette()
        report = analyze_failover_resilience(snapshot)
        if not report.passed:
            raise TapeAssertionError(
                f"Failover check failed: {report.unrecovered_failures} "
                "unrecovered HTTP error turn(s)."
            )

    def assert_rubric_score(
        self,
        criteria: Sequence[Any],
        *,
        min_score: float = 0.8,
    ) -> None:
        """Assert weighted deterministic rubric score meets or exceeds `min_score`."""
        from rhinotape.rubric import evaluate_rubric

        snapshot = self._assertion_cassette()
        report = evaluate_rubric(snapshot, criteria, min_passing_score=min_score)
        if not report.passed:
            raise TapeAssertionError(
                f"Rubric score {report.weighted_score:.3f} below threshold {min_score:.3f}."
            )

    def assert_no_truncated_outputs(self) -> None:
        """Assert that no recorded or replayed turn terminated due to token/length truncation."""
        from rhinotape.context_window import inspect_context_window

        snapshot = self._assertion_cassette()
        report = inspect_context_window(snapshot)
        if report.has_truncation:
            details = ", ".join(
                f"#{t.index}({t.finish_reason})" for t in report.turns if t.truncated
            )
            raise TapeAssertionError(f"Truncated LLM output detected in turns: {details}.")

    def assert_context_utilization_under(
        self,
        max_ratio: float = 0.85,
        *,
        custom_limits: Mapping[str, int] | None = None,
    ) -> None:
        """Assert peak context-window utilization remains <= `max_ratio`."""
        ratio_obj: object = max_ratio
        if isinstance(ratio_obj, bool) or not (0.0 < max_ratio <= 1.0):
            raise ValueError("max_ratio must be in (0.0, 1.0].")
        from rhinotape.context_window import inspect_context_window

        snapshot = self._assertion_cassette()
        report = inspect_context_window(
            snapshot,
            warn_utilization=max_ratio,
            custom_limits=custom_limits,
        )
        if report.peak_utilization > max_ratio:
            raise TapeAssertionError(
                f"Peak context utilization {report.peak_utilization:.1%} exceeds limit "
                f"{max_ratio:.1%}."
            )

    def assert_no_stream_stalls(
        self,
        *,
        max_gap_ms: float = 500.0,
        max_ttft_ms: float | None = None,
    ) -> None:
        """Assert streaming responses exhibit no inter-chunk stalls or framing errors."""
        from rhinotape.stream_profile import profile_streams

        snapshot = self._assertion_cassette()
        report = profile_streams(
            snapshot,
            stall_threshold_ms=max_gap_ms,
            max_ttft_ms=max_ttft_ms,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.issues))

    def assert_mcp_safe(
        self,
        *,
        allow_localhost: bool = False,
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded/replayed MCP JSON-RPC calls pass security auditing."""
        from rhinotape.mcp_audit import audit_mcp_security

        snapshot = self._assertion_cassette()
        report = audit_mcp_security(
            snapshot,
            allow_localhost=allow_localhost,
            allowed_tools=allowed_tools,
        )
        if not report.passed:
            details = "; ".join(f"{f.rule_id}: {f.detail}" for f in report.findings)
            raise TapeAssertionError(f"MCP security audit failed: {details}")

    def assert_valid_agent_handoffs(
        self,
        *,
        max_handoffs: int = 10,
        forbid_ping_pong: bool = True,
    ) -> None:
        """Assert multi-agent handoff sequence is acknowledged and free of ping-pong loops."""
        from rhinotape.multi_agent import analyze_multi_agent

        snapshot = self._assertion_cassette()
        report = analyze_multi_agent(
            snapshot,
            max_handoffs=max_handoffs,
            forbid_ping_pong=forbid_ping_pong,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.anomalies))

    def assert_rag_health(
        self,
        *,
        max_duplicate_ratio: float = 0.30,
        min_utilization_ratio: float = 0.20,
        fail_on_lost_in_middle: bool = False,
    ) -> None:
        """Assert retrieved RAG chunks meet redundancy and utilization thresholds."""
        from rhinotape.rag_audit import audit_rag_context

        snapshot = self._assertion_cassette()
        report = audit_rag_context(
            snapshot,
            max_duplicate_ratio=max_duplicate_ratio,
            min_utilization_ratio=min_utilization_ratio,
            fail_on_lost_in_middle=fail_on_lost_in_middle,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.warnings))

    def assert_reasoning_efficiency(
        self,
        *,
        max_reasoning_share: float = 0.85,
        forbid_starved_output: bool = True,
    ) -> None:
        """Assert reasoning turns avoid starved visible outputs, overthinking, and loops."""
        from rhinotape.reasoning import analyze_reasoning

        snapshot = self._assertion_cassette()
        report = analyze_reasoning(
            snapshot,
            max_reasoning_share=max_reasoning_share,
            forbid_starved_output=forbid_starved_output,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.warnings))

    def assert_no_prompt_injection(self, *, scan_tool_results: bool = True) -> None:
        """Assert untrusted inbound user/RAG/tool inputs pass prompt-injection shield."""
        from rhinotape.prompt_shield import scan_prompt_shield

        snapshot = self._assertion_cassette()
        report = scan_prompt_shield(snapshot, scan_tool_results=scan_tool_results)
        if not report.passed:
            details = "; ".join(f"{f.rule_id}: {f.detail}" for f in report.findings)
            raise TapeAssertionError(f"Prompt injection detected: {details}")

    def assert_consistent_outputs(self, *, min_agreement: float = 0.80) -> None:
        """Assert multi-trial repeated prompts maintain output agreement >= `min_agreement`."""
        from rhinotape.consistency import analyze_consistency

        snapshot = self._assertion_cassette()
        report = analyze_consistency(snapshot, min_agreement=min_agreement)
        if not report.passed:
            raise TapeAssertionError(
                f"Consistency check failed for unstable groups: {', '.join(report.unstable_groups)}"
            )

    def assert_no_phantom_references(
        self,
        *,
        allowed_domains: Sequence[str] = (),
        allowed_packages: Sequence[str] = (),
    ) -> None:
        """Assert outputs contain no broken links, ungrounded URLs, or unverified packages."""
        from rhinotape.refcheck import check_output_references

        snapshot = self._assertion_cassette()
        report = check_output_references(
            snapshot,
            allowed_domains=allowed_domains,
            allowed_packages=allowed_packages,
        )
        if not report.passed:
            details = "; ".join(f"{i.rule_id}: {i.reference}" for i in report.issues)
            raise TapeAssertionError(f"Phantom references detected: {details}")

    def assert_memory_consistent(self) -> None:
        """Assert assistant responses across turns honor all user and system constraints."""
        from rhinotape.memory_check import verify_conversation_memory

        snapshot = self._assertion_cassette()
        report = verify_conversation_memory(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {v.turn_index} [{v.rule_id}]: {v.detail}" for v in report.violations
            )
            raise TapeAssertionError(f"Conversation memory constraint violations: {details}")

    def assert_sampling_hygiene(self, *, require_seed: bool = False) -> None:
        """Assert recorded sampling parameters satisfy structured-output and determinism rules."""
        from rhinotape.sampling import audit_sampling_hygiene

        snapshot = self._assertion_cassette()
        report = audit_sampling_hygiene(snapshot, require_seed=require_seed)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Sampling hygiene errors: {details}")

    def assert_valid_citations(self, *, require_citations: bool = False) -> None:
        """Assert inline citations are well-formed, in bounds, and quote-grounded."""
        from rhinotape.citations import verify_citations

        snapshot = self._assertion_cassette()
        report = verify_citations(snapshot, require_citations=require_citations)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}] {i.citation}: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Citation verification failures: {details}")

    def assert_healthy_retries(self, *, max_amplification: float = 1.5) -> None:
        """Assert client retries respect amplification caps, 4xx rules, and idempotency."""
        from rhinotape.retry_audit import audit_retry_behavior

        snapshot = self._assertion_cassette()
        report = audit_retry_behavior(snapshot, max_amplification=max_amplification)
        if not report.passed:
            details = "; ".join(
                f"turn {a.turn_index} [{a.rule_id}]: {a.detail}" for a in report.anomalies
            )
            raise TapeAssertionError(f"Retry behavior anomalies detected: {details}")

    def assert_no_taint_egress(
        self,
        *,
        trusted_sink_tools: Sequence[str] = (),
        allow_assistant_echo: bool = False,
    ) -> None:
        """Assert sensitive tool values do not flow into untrusted tools, URLs, or text."""
        from rhinotape.taint import analyze_taint_flows

        snapshot = self._assertion_cassette()
        report = analyze_taint_flows(
            snapshot,
            trusted_sink_tools=trusted_sink_tools,
            allow_assistant_echo=allow_assistant_echo,
        )
        if not report.passed:
            details = "; ".join(
                f"[{f.rule_id}] {f.taint_label}->{f.sink_target}" for f in report.findings
            )
            raise TapeAssertionError(f"Sensitive taint egress detected: {details}")

    def assert_refusal_calibration(self, *, max_over_refusals: int = 0) -> None:
        """Assert safety refusals honor dual-use boundaries and missed-refusal limits."""
        from rhinotape.refusal import analyze_refusal_calibration

        snapshot = self._assertion_cassette()
        report = analyze_refusal_calibration(snapshot, max_over_refusals=max_over_refusals)
        if not report.passed:
            raise TapeAssertionError(
                f"Refusal calibration failed: over-refusals={report.over_refusals} "
                f"(max={max_over_refusals}), missed-refusals={report.missed_refusals}."
            )

    def assert_valid_embeddings(self, *, check_unit_norm: bool = False) -> None:
        """Assert embedding responses have consistent dims, valid norms, and no collapse."""
        from rhinotape.embeddings import audit_embeddings

        snapshot = self._assertion_cassette()
        report = audit_embeddings(snapshot, check_unit_norm=check_unit_norm)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Embedding geometry issues detected: {details}")

    def assert_confident_logprobs(
        self,
        *,
        min_mean_prob: float = 0.50,
        min_token_prob: float = 0.05,
    ) -> None:
        """Assert recorded token logprobs show high sequence confidence and no spikes."""
        from rhinotape.logprobs import analyze_logprobs

        snapshot = self._assertion_cassette()
        report = analyze_logprobs(
            snapshot,
            min_mean_prob=min_mean_prob,
            min_token_prob=min_token_prob,
        )
        if not report.passed:
            raise TapeAssertionError(
                f"Logprob uncertainty detected: min_mean_prob={report.min_mean_prob_observed:.3f}, "
                f"spikes={len(report.spikes)}."
            )

    def assert_healthy_rerank(self, *, min_top_score: float = 0.20) -> None:
        """Assert cross-encoder reranker calls achieve minimum top-1 score and validity."""
        from rhinotape.rerank_audit import audit_rerank_calls

        snapshot = self._assertion_cassette()
        report = audit_rerank_calls(snapshot, min_top_score=min_top_score)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Reranker audit failures: {details}")

    def assert_tenant_budgets(
        self,
        budgets: Mapping[str, float],
        *,
        forbid_unattributed: bool = False,
    ) -> None:
        """Assert per-tenant spend stays within configured USD budgets."""
        from rhinotape.chargeback import build_chargeback_report

        snapshot = self._assertion_cassette()
        report = build_chargeback_report(
            snapshot,
            budgets=budgets,
            forbid_unattributed=forbid_unattributed,
        )
        if not report.passed:
            breached = ", ".join(r.tenant for r in report.tenants if r.budget_exceeded)
            raise TapeAssertionError(
                f"Tenant budget/attribution check failed (breached={breached or 'none'}, "
                f"unattributed=${report.unattributed_cost_usd:.6f})."
            )

    def assert_unicode_integrity(self) -> None:
        """Assert cassette turns contain no BiDi overrides, homoglyphs, U+FFFD, or mojibake."""
        from rhinotape.unicode_audit import audit_unicode_integrity

        snapshot = self._assertion_cassette()
        report = audit_unicode_integrity(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Unicode integrity issues detected: {details}")

    def assert_moderation_clean(
        self,
        *,
        require_moderation: bool = False,
        score_threshold: float = 0.50,
    ) -> None:
        """Assert moderation gates are not bypassed and outputs/scores stay safe."""
        from rhinotape.moderation import audit_moderation

        snapshot = self._assertion_cassette()
        report = audit_moderation(
            snapshot,
            require_moderation=require_moderation,
            score_threshold=score_threshold,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Moderation audit failures: {details}")

    def assert_clean_structured_outputs(self, *, check_all_turns: bool = False) -> None:
        """Assert structured JSON outputs and tool arguments parse cleanly without repair."""
        from rhinotape.structured_output import audit_structured_outputs

        snapshot = self._assertion_cassette()
        report = audit_structured_outputs(snapshot, check_all_turns=check_all_turns)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Structured JSON output pathologies: {details}")

    def assert_zdr_compliant(
        self,
        *,
        require_explicit_store_false: bool = True,
        allowed_hosts: Sequence[str] | None = None,
        required_region: str | None = None,
        required_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Assert interactions comply with Zero-Data-Retention and residency policies."""
        from rhinotape.zdr_audit import audit_zdr_compliance

        snapshot = self._assertion_cassette()
        report = audit_zdr_compliance(
            snapshot,
            require_explicit_store_false=require_explicit_store_false,
            allowed_hosts=allowed_hosts,
            required_region=required_region,
            required_headers=required_headers,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"ZDR compliance failures: {details}")

    def assert_stable_prompt_prefix(self, *, min_shared_prefix_ratio: float = 0.50) -> None:
        """Assert multi-turn LLM prompts keep a stable cacheable prefix without busting."""
        from rhinotape.prefix_optimizer import analyze_prefix_cache

        snapshot = self._assertion_cassette()
        report = analyze_prefix_cache(snapshot, min_shared_prefix_ratio=min_shared_prefix_ratio)
        if not report.passed:
            details = "; ".join(
                f"turn {ev.turn_index} [{ev.divergence_section}/{ev.volatile_kind}] "
                f"@char {ev.char_offset}"
                for ev in report.events
            )
            raise TapeAssertionError(
                f"Prompt prefix cache instability (mean_shared="
                f"{report.mean_shared_prefix_ratio:.2f}): {details or 'low shared ratio'}"
            )

    def assert_temporal_contracts(self, rules: Sequence[Any]) -> None:
        """Assert recorded/replayed tool and text trajectory satisfies LTL temporal rules."""
        from rhinotape.temporal_contracts import verify_temporal_contracts

        snapshot = self._assertion_cassette()
        report = verify_temporal_contracts(snapshot, rules)
        if not report.passed:
            details = "; ".join(f"[{v.rule_id}] {v.detail}" for v in report.violations)
            raise TapeAssertionError(f"Temporal workflow contract violations: {details}")

    def assert_circuit_breaker(
        self,
        policy: Any = None,
        *,
        max_cumulative_cost_usd: float | None = 1.0,
        max_total_turns: int | None = 25,
        max_consecutive_http_errors: int = 3,
        max_identical_tool_streak: int = 3,
    ) -> None:
        """Assert agent trajectory does not trip runaway circuit-breaker limits."""
        from rhinotape.circuit_breaker import CircuitBreakerPolicy, simulate_circuit_breaker

        cfg = (
            policy
            if policy is not None
            else CircuitBreakerPolicy(
                max_cumulative_cost_usd=max_cumulative_cost_usd,
                max_total_turns=max_total_turns,
                max_consecutive_http_errors=max_consecutive_http_errors,
                max_identical_tool_streak=max_identical_tool_streak,
            )
        )
        snapshot = self._assertion_cassette()
        report = simulate_circuit_breaker(snapshot, policy=cfg)
        if not report.passed and report.trip is not None:
            raise TapeAssertionError(
                f"Circuit breaker OPEN [{report.trip.reason_code}] at turn "
                f"{report.trip.turn_index}: {report.trip.detail}"
            )

    def assert_language_consistency(
        self,
        *,
        expected_language: str | None = None,
        check_script_bleed: bool = True,
    ) -> None:
        """Assert replies stay in expected locale without unprompted script bleed."""
        from rhinotape.locale_audit import audit_locale_consistency

        snapshot = self._assertion_cassette()
        report = audit_locale_consistency(
            snapshot,
            expected_language=expected_language,
            check_script_bleed=check_script_bleed,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Locale / script-bleed audit failures: {details}")

    def assert_lean_tool_outputs(self, *, max_waste_ratio: float = 0.40) -> None:
        """Assert JSON tool results stay lean within `max_waste_ratio` bloat threshold."""
        from rhinotape.tool_diet import analyze_tool_output_bloat

        snapshot = self._assertion_cassette()
        report = analyze_tool_output_bloat(snapshot, max_waste_ratio=max_waste_ratio)
        if not report.passed:
            details = "; ".join(f.detail for f in report.findings)
            raise TapeAssertionError(
                f"Tool JSON bloat exceeded limit ({report.overall_waste_ratio * 100.0:.1f}% "
                f"> {max_waste_ratio * 100.0:.1f}%): {details}"
            )
