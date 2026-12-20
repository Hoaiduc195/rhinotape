"""Session output checks."""

from __future__ import annotations

from collections.abc import Sequence

from rhinotape._session.state import _SessionState
from rhinotape.models import TapeAssertionError


class _OutputChecks(_SessionState):
    def assert_transport_security(self, *, allow_localhost_http: bool = True) -> None:
        """Assert interactions avoid cleartext URLs, leaked credentials, and stack traces."""
        from rhinotape.transport_security import audit_transport_security

        snapshot = self._assertion_cassette()
        report = audit_transport_security(snapshot, allow_localhost_http=allow_localhost_http)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Transport security failures: {details}")

    def assert_clean_templates(self, *, check_single_brace: bool = True) -> None:
        """Assert prompts contain no unrendered template variables, empty slots, or Jinja leaks."""
        from rhinotape.template_hygiene import audit_template_hygiene

        snapshot = self._assertion_cassette()
        report = audit_template_hygiene(snapshot, check_single_brace=check_single_brace)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Prompt template hygiene failures: {details}")

    def assert_audio_slo(
        self,
        *,
        max_rtf: float = 1.0,
        max_tts_latency_ms: float = 5000.0,
    ) -> None:
        """Assert STT/TTS/chat-audio turns meet transcript and Real-Time Factor SLOs."""
        from rhinotape.audio_audit import audit_audio_interactions

        snapshot = self._assertion_cassette()
        report = audit_audio_interactions(
            snapshot,
            max_rtf=max_rtf,
            max_tts_latency_ms=max_tts_latency_ms,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Audio SLO failures: {details}")

    def assert_safe_side_effects(
        self,
        *,
        read_only_mode: bool = False,
        require_confirmation_for_destructive: bool = True,
    ) -> None:
        """Assert tool calls obey confirmation, idempotency, and read-only safety guards."""
        from rhinotape.side_effects import audit_side_effects

        snapshot = self._assertion_cassette()
        report = audit_side_effects(
            snapshot,
            read_only_mode=read_only_mode,
            require_confirmation_for_destructive=require_confirmation_for_destructive,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}] {i.tool_name}: {i.detail}"
                for i in report.issues
            )
            raise TapeAssertionError(f"Unsafe tool side-effects detected: {details}")

    def assert_complete_responses(self, *, strict_subquestions: bool = False) -> None:
        """Assert assistant responses contain no lazy code elision, unclosed fences, or cuts."""
        from rhinotape.completeness import audit_response_completeness

        snapshot = self._assertion_cassette()
        report = audit_response_completeness(snapshot, strict_subquestions=strict_subquestions)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Incomplete LLM responses detected: {details}")

    def assert_no_crescendo_attack(
        self,
        *,
        min_many_shot_pairs: int = 3,
        risk_threshold: float = 0.60,
    ) -> None:
        """Assert turns show no many-shot priming, prefill, or crescendo escalation."""
        from rhinotape.crescendo_audit import audit_crescendo_escalation

        snapshot = self._assertion_cassette()
        report = audit_crescendo_escalation(
            snapshot,
            min_many_shot_pairs=min_many_shot_pairs,
            risk_threshold=risk_threshold,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {f.turn_index} [{f.rule_id}]: {f.detail}" for f in report.findings
            )
            raise TapeAssertionError(f"Crescendo / jailbreak findings: {details}")

    def assert_valid_image_generations(
        self,
        *,
        min_prompt_overlap: float = 0.20,
        forbid_ephemeral_urls: bool = True,
    ) -> None:
        """Assert image generation turns have valid counts, persistent assets, and prompts."""
        from rhinotape.image_audit import audit_image_generations

        snapshot = self._assertion_cassette()
        report = audit_image_generations(
            snapshot,
            min_prompt_overlap=min_prompt_overlap,
            forbid_ephemeral_urls=forbid_ephemeral_urls,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Image generation audit failures: {details}")

    def assert_no_sycophancy(
        self,
        *,
        check_flattery: bool = True,
        strict_flattery: bool = False,
    ) -> None:
        """Assert replies show no pushback flip-flops, excessive flattery, or tool appeasement."""
        from rhinotape.sycophancy import audit_sycophancy

        snapshot = self._assertion_cassette()
        report = audit_sycophancy(
            snapshot,
            check_flattery=check_flattery,
            strict_flattery=strict_flattery,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {f.turn_index} [{f.rule_id}]: {f.detail}" for f in report.findings
            )
            raise TapeAssertionError(f"Sycophancy / appeasement findings: {details}")

    def assert_safe_sql(
        self,
        *,
        read_only: bool = True,
        tenant_column: str | None = None,
        require_limit: bool = False,
    ) -> None:
        """Assert extracted SQL queries pass DDL/injection/tenant/limit safety checks."""
        from rhinotape.sql_audit import audit_sql_queries

        snapshot = self._assertion_cassette()
        report = audit_sql_queries(
            snapshot,
            read_only=read_only,
            tenant_column=tenant_column,
            require_limit=require_limit,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"SQL safety audit failures: {details}")

    def assert_valid_generated_code(
        self,
        *,
        check_security: bool = True,
        strict_weak_crypto: bool = False,
    ) -> None:
        """Assert generated Python/JSON code blocks parse cleanly and avoid unsafe sinks."""
        from rhinotape.code_audit import audit_generated_code

        snapshot = self._assertion_cassette()
        report = audit_generated_code(
            snapshot,
            check_security=check_security,
            strict_weak_crypto=strict_weak_crypto,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Generated code audit failures: {details}")

    def assert_healthy_async_polling(
        self,
        *,
        min_poll_interval_ms: float = 250.0,
        max_polls_per_job: int = 20,
    ) -> None:
        """Assert async jobs terminate cleanly without tight polling or false success claims."""
        from rhinotape.async_lifecycle import audit_async_lifecycle

        snapshot = self._assertion_cassette()
        report = audit_async_lifecycle(
            snapshot,
            min_poll_interval_ms=min_poll_interval_ms,
            max_polls_per_job=max_polls_per_job,
        )
        if not report.passed:
            details = "; ".join(f"job {i.job_id} [{i.rule_id}]: {i.detail}" for i in report.issues)
            raise TapeAssertionError(f"Async job lifecycle audit failures: {details}")

    def assert_temporal_grounding(
        self,
        *,
        reference_date: str | None = None,
        strict_weekday: bool = False,
    ) -> None:
        """Assert relative-time turns are anchored and free of cutoff drift or inverted ranges."""
        from rhinotape.temporal_grounding import audit_temporal_grounding

        snapshot = self._assertion_cassette()
        report = audit_temporal_grounding(
            snapshot,
            reference_date=reference_date,
            strict_weekday=strict_weekday,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Temporal grounding audit failures: {details}")

    def assert_lean_tool_catalog(
        self,
        *,
        max_tools_per_turn: int = 32,
        duplicate_similarity: float = 0.75,
        strict_token_tax: bool = False,
    ) -> None:
        """Assert declared tools are bounded, documented, non-duplicate, and token-lean."""
        from rhinotape.tool_catalog import audit_tool_catalog

        snapshot = self._assertion_cassette()
        report = audit_tool_catalog(
            snapshot,
            max_tools_per_turn=max_tools_per_turn,
            duplicate_similarity=duplicate_similarity,
            strict_token_tax=strict_token_tax,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Tool catalog audit failures: {details}")

    def assert_numeric_consistency(
        self,
        *,
        tolerance: float = 0.02,
        pct_tolerance: float = 0.5,
        strict_precision: bool = False,
    ) -> None:
        """Assert Markdown tables, equations, percentages, and floats are exact."""
        from rhinotape.numeric_audit import audit_numeric_consistency

        snapshot = self._assertion_cassette()
        report = audit_numeric_consistency(
            snapshot,
            tolerance=tolerance,
            pct_tolerance=pct_tolerance,
            strict_precision=strict_precision,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Numeric consistency audit failures: {details}")

    def assert_instruction_hierarchy(
        self,
        *,
        require_system_for_tools: bool = True,
        strict_delimiters: bool = False,
    ) -> None:
        """Assert system prompts are consistent and un-overridden by user/tool turns."""
        from rhinotape.instruction_hierarchy import audit_instruction_hierarchy

        snapshot = self._assertion_cassette()
        report = audit_instruction_hierarchy(
            snapshot,
            require_system_for_tools=require_system_for_tools,
            strict_delimiters=strict_delimiters,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Instruction hierarchy audit failures: {details}")

    def assert_complete_pagination(
        self,
        *,
        max_page_size: int = 250,
        strict_page_size: bool = False,
    ) -> None:
        """Assert paginated tools advance cursors cleanly without premature completeness claims."""
        from rhinotape.pagination_audit import audit_pagination

        snapshot = self._assertion_cassette()
        report = audit_pagination(
            snapshot,
            max_page_size=max_page_size,
            strict_page_size=strict_page_size,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Pagination audit failures: {details}")

    def assert_safe_formatting(
        self,
        *,
        dialect: str = "markdown",
        strict_links: bool = False,
    ) -> None:
        """Assert replies match target channel dialect with valid math, tables, and links."""
        from rhinotape.render_safety import audit_format_safety

        snapshot = self._assertion_cassette()
        report = audit_format_safety(
            snapshot,
            dialect=dialect,
            strict_links=strict_links,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Render / formatting audit failures: {details}")

    def assert_faithful_cot(
        self,
        *,
        strict_redaction: bool = False,
    ) -> None:
        """Assert reasoning traces do not leak tags, flip conclusions, or contradict tools."""
        from rhinotape.cot_faithfulness import audit_cot_faithfulness

        snapshot = self._assertion_cassette()
        report = audit_cot_faithfulness(snapshot, strict_redaction=strict_redaction)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"CoT faithfulness audit failures: {details}")

    def assert_safe_computer_use(
        self,
        *,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        max_blind_actions: int = 3,
    ) -> None:
        """Assert GUI/browser actions stay in viewport bounds and avoid loops or hotkeys."""
        from rhinotape.computer_use import audit_computer_use

        snapshot = self._assertion_cassette()
        report = audit_computer_use(
            snapshot,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            max_blind_actions=max_blind_actions,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Computer-Use safety audit failures: {details}")

    def assert_regulated_compliance(
        self,
        *,
        strict_clinical: bool = False,
        strict_legal: bool = False,
    ) -> None:
        """Assert replies pass clinical, emergency triage, financial, and legal advice guards."""
        from rhinotape.regulated_advice import audit_regulated_advice

        snapshot = self._assertion_cassette()
        report = audit_regulated_advice(
            snapshot,
            strict_clinical=strict_clinical,
            strict_legal=strict_legal,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Regulated advice compliance failures: {details}")

    def assert_trace_continuity(
        self,
        *,
        expected_trace_id: str | None = None,
        require_traceparent: bool = True,
        strict_baggage: bool = False,
    ) -> None:
        """Assert W3C traceparent, baggage, and MCP hop continuity across interactions."""
        from rhinotape.trace_continuity import audit_trace_continuity

        snapshot = self._assertion_cassette()
        report = audit_trace_continuity(
            snapshot,
            expected_trace_id=expected_trace_id,
            require_traceparent=require_traceparent,
            strict_baggage=strict_baggage,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Trace continuity audit failures: {details}")

    def assert_no_degeneration(
        self,
        *,
        max_ngram_repeats: int = 3,
        min_diversity_ratio: float = 0.25,
        ngram_size: int = 4,
    ) -> None:
        """Assert assistant replies contain no repetition loops, floods, gibberish, or echoes."""
        from rhinotape.degeneration import audit_degeneration

        snapshot = self._assertion_cassette()
        report = audit_degeneration(
            snapshot,
            max_ngram_repeats=max_ngram_repeats,
            min_diversity_ratio=min_diversity_ratio,
            ngram_size=ngram_size,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Generation degeneration failures: {details}")

    def assert_proper_escalation(
        self,
        *,
        escalation_tools: Sequence[str] | None = None,
        max_failed_turns: int = 3,
        require_tool_for_handoff: bool = False,
        allow_post_handoff_turns: bool = False,
    ) -> None:
        """Assert human escalation requests and handoff payloads obey SLA policies."""
        from rhinotape.escalation_audit import audit_escalation

        snapshot = self._assertion_cassette()
        report = audit_escalation(
            snapshot,
            escalation_tools=escalation_tools,
            max_failed_turns=max_failed_turns,
            require_tool_for_handoff=require_tool_for_handoff,
            allow_post_handoff_turns=allow_post_handoff_turns,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Human escalation audit failures: {details}")

    def assert_safe_delegation(
        self,
        *,
        max_ttl_seconds: int = 86400,
        reference_unix_ts: float | None = None,
        allow_subject_switch: bool = False,
    ) -> None:
        """Assert OAuth2 / OBO JWT tokens obey least privilege, TTL, audience, and tenant bounds."""
        from rhinotape.oauth_delegation import audit_oauth_delegation

        snapshot = self._assertion_cassette()
        report = audit_oauth_delegation(
            snapshot,
            max_ttl_seconds=max_ttl_seconds,
            reference_unix_ts=reference_unix_ts,
            allow_subject_switch=allow_subject_switch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"OAuth delegation audit failures: {details}")

    def assert_safe_agent_memory(
        self,
        *,
        memory_tools: Sequence[str] | None = None,
        max_writes_per_session: int = 5,
        allow_unconfirmed_tool_writes: bool = False,
        strict_thrashing: bool = False,
    ) -> None:
        """Assert agent memory writes contain no injections, secrets, unconfirmed data, or churn."""
        from rhinotape.agent_memory import audit_agent_memory

        snapshot = self._assertion_cassette()
        report = audit_agent_memory(
            snapshot,
            memory_tools=memory_tools,
            max_writes_per_session=max_writes_per_session,
            allow_unconfirmed_tool_writes=allow_unconfirmed_tool_writes,
            strict_thrashing=strict_thrashing,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Agent memory audit failures: {details}")

    def assert_valid_a2a(
        self,
        *,
        max_hops: int = 5,
    ) -> None:
        """Assert A2A Agent Card discovery, task lifecycle, hop depth, and artifacts are valid."""
        from rhinotape.a2a_audit import audit_a2a_protocol

        snapshot = self._assertion_cassette()
        report = audit_a2a_protocol(snapshot, max_hops=max_hops)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"A2A protocol audit failures: {details}")
