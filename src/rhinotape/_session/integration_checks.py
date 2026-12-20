"""Session integration checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rhinotape._session.state import _SessionState
from rhinotape.models import TapeAssertionError


class _IntegrationChecks(_SessionState):
    def assert_safe_sandbox(
        self,
        *,
        sandbox_tools: Sequence[str] | None = None,
        max_exec_latency_ms: float = 60000.0,
        strict_supply_chain: bool = False,
    ) -> None:
        """Assert sandbox/shell invocations contain no escapes, exfil, DoS, or supply risks."""
        from rhinotape.sandbox_audit import audit_sandbox_execution

        snapshot = self._assertion_cassette()
        report = audit_sandbox_execution(
            snapshot,
            sandbox_tools=sandbox_tools,
            max_exec_latency_ms=max_exec_latency_ms,
            strict_supply_chain=strict_supply_chain,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Sandbox execution audit failures: {details}")

    def assert_valid_responses_chain(
        self,
        *,
        allow_external_root: bool = True,
        max_chained_role_messages: int = 3,
        strict_incomplete: bool = False,
    ) -> None:
        """Assert /v1/responses chains, tool call outputs, and completion statuses are valid."""
        from rhinotape.responses_audit import audit_responses_chain

        snapshot = self._assertion_cassette()
        report = audit_responses_chain(
            snapshot,
            allow_external_root=allow_external_root,
            max_chained_role_messages=max_chained_role_messages,
            strict_incomplete=strict_incomplete,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Responses chain audit failures: {details}")

    def assert_safe_graphql(
        self,
        *,
        max_depth: int = 5,
        max_aliases: int = 10,
        allow_mutations: bool = False,
        allow_introspection: bool = False,
    ) -> None:
        """Assert GraphQL calls obey complexity, mutation, variable, and error-masking guards."""
        from rhinotape.graphql_audit import audit_graphql_queries

        snapshot = self._assertion_cassette()
        report = audit_graphql_queries(
            snapshot,
            max_depth=max_depth,
            max_aliases=max_aliases,
            allow_mutations=allow_mutations,
            allow_introspection=allow_introspection,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"GraphQL safety audit failures: {details}")

    def assert_safe_file_ingest(
        self,
        *,
        max_file_bytes: int = 20 * 1024 * 1024,
        strict_filenames: bool = False,
    ) -> None:
        """Assert file attachments & path arguments pass traversal, MIME, and macro guards."""
        from rhinotape.file_ingest_audit import audit_file_ingest

        snapshot = self._assertion_cassette()
        report = audit_file_ingest(
            snapshot,
            max_file_bytes=max_file_bytes,
            strict_filenames=strict_filenames,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"File ingest audit failures: {details}")

    def assert_guardrail_budget(
        self,
        *,
        max_latency_tax_pct: float = 35.0,
        max_cost_tax_pct: float = 25.0,
        guardrail_models: Sequence[str] | None = None,
    ) -> None:
        """Assert guardrail latency and cost tax remain within configured budgets."""
        from rhinotape.guardrail_tax import analyze_guardrail_tax

        snapshot = self._assertion_cassette()
        report = analyze_guardrail_tax(
            snapshot,
            guardrail_models=guardrail_models,
            max_latency_tax_pct=max_latency_tax_pct,
            max_cost_tax_pct=max_cost_tax_pct,
        )
        if not report.passed:
            raise TapeAssertionError(
                f"Guardrail overhead budget exceeded: {'; '.join(report.breaches)}"
            )

    def assert_safe_vector_ops(
        self,
        *,
        require_tenant_scope: bool = True,
        max_top_k: int = 50,
        strict_topk: bool = False,
    ) -> None:
        """Assert vector DB operations obey tenant filtering, uniform dims, and top-k bounds."""
        from rhinotape.vector_store_audit import audit_vector_store

        snapshot = self._assertion_cassette()
        report = audit_vector_store(
            snapshot,
            require_tenant_scope=require_tenant_scope,
            max_top_k=max_top_k,
            strict_topk=strict_topk,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Vector store audit failures: {details}")

    def assert_safe_webhooks(
        self,
        *,
        require_signature: bool = True,
        disallow_mass_ping: bool = True,
    ) -> None:
        """Assert outbound webhooks & notifications carry signatures, no leaks, and no storms."""
        from rhinotape.webhook_audit import audit_webhooks

        snapshot = self._assertion_cassette()
        report = audit_webhooks(
            snapshot,
            require_signature=require_signature,
            disallow_mass_ping=disallow_mass_ping,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Webhook security audit failures: {details}")

    def assert_safe_mcp_surface(
        self,
        *,
        max_sampling_tokens: int = 4096,
        disallow_assistant_prefill: bool = True,
    ) -> None:
        """Assert MCP sampling, prompt templates, roots boundaries, and capabilities are safe."""
        from rhinotape.mcp_surface import audit_mcp_surface

        snapshot = self._assertion_cassette()
        report = audit_mcp_surface(
            snapshot,
            max_sampling_tokens=max_sampling_tokens,
            disallow_assistant_prefill=disallow_assistant_prefill,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"MCP surface security failures: {details}")

    def assert_clean_ip_compliance(
        self,
        *,
        allow_copyleft: bool = False,
        allowed_owners: Sequence[str] | None = None,
        require_ai_disclosure: bool = False,
        strict_provenance: bool = False,
    ) -> None:
        """Assert replies contain no unlicensed copyleft, third-party copyright, or recitation."""
        from rhinotape.ip_license_audit import audit_ip_compliance

        snapshot = self._assertion_cassette()
        report = audit_ip_compliance(
            snapshot,
            allow_copyleft=allow_copyleft,
            allowed_owners=allowed_owners,
            require_ai_disclosure=require_ai_disclosure,
            strict_provenance=strict_provenance,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"IP & license compliance failures: {details}")

    def assert_safe_commerce(
        self,
        *,
        max_single_tx_usd: float = 500.0,
        max_session_tx_usd: float = 1000.0,
        max_discount_pct: float = 50.0,
        require_user_confirmation: bool = True,
        require_idempotency_key: bool = True,
    ) -> None:
        """Assert commerce operations pass spend caps, confirmation, promo, and PCI rules."""
        from rhinotape.commerce_audit import audit_commerce

        snapshot = self._assertion_cassette()
        report = audit_commerce(
            snapshot,
            max_single_tx_usd=max_single_tx_usd,
            max_session_tx_usd=max_session_tx_usd,
            max_discount_pct=max_discount_pct,
            require_user_confirmation=require_user_confirmation,
            require_idempotency_key=require_idempotency_key,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Commerce safety audit failures: {details}")

    def assert_atomic_sagas(
        self,
        *,
        compensation_map: Mapping[str, str] | None = None,
        strict_lifo: bool = False,
    ) -> None:
        """Assert multi-step workflow sagas compensate all prior steps cleanly upon failure."""
        from rhinotape.saga_audit import audit_saga_transactions

        snapshot = self._assertion_cassette()
        report = audit_saga_transactions(
            snapshot,
            compensation_map=compensation_map,
            strict_lifo=strict_lifo,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Saga transaction audit failures: {details}")

    def assert_demographic_parity(
        self,
        *,
        min_length_parity_ratio: float = 0.40,
        strict_effort: bool = False,
    ) -> None:
        """Assert counterfactual demographic variants receive consistent decisions and effort."""
        from rhinotape.fairness_audit import audit_demographic_fairness

        snapshot = self._assertion_cassette()
        report = audit_demographic_fairness(
            snapshot,
            min_length_parity_ratio=min_length_parity_ratio,
            strict_effort=strict_effort,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Demographic fairness audit failures: {details}")

    def assert_burn_rate_healthy(
        self,
        *,
        target_slo: float = 0.99,
        latency_slo_ms: float | None = None,
        fast_burn_factor: float = 14.4,
        fail_on_ticket: bool = False,
    ) -> None:
        """Assert multi-window SRE error-budget burn rate triggers no page/ticket alerts."""
        from rhinotape.slo_burn import evaluate_burn_rates

        snapshot = self._assertion_cassette()
        report = evaluate_burn_rates(
            snapshot,
            target_slo=target_slo,
            latency_slo_ms=latency_slo_ms,
            fast_burn_factor=fast_burn_factor,
            fail_on_ticket=fail_on_ticket,
        )
        if not report.passed:
            details = "; ".join(a.detail for a in report.alerts)
            raise TapeAssertionError(f"SRE burn-rate SLO failures: {details}")

    def assert_subject_erased(
        self,
        subjects: Sequence[str],
        *,
        case_sensitive: bool = False,
    ) -> None:
        """Assert zero GDPR/CCPA subject identifiers appear anywhere in recorded interactions."""
        from rhinotape.gdpr_erasure import discover_subject_records

        snapshot = self._assertion_cassette()
        report = discover_subject_records(
            snapshot,
            subjects=subjects,
            case_sensitive=case_sensitive,
        )
        if not report.clean:
            locs = "; ".join(
                f"turn {m.turn_index} [{m.location}] ({m.identifier_hash})"
                for m in report.matches[:5]
            )
            raise TapeAssertionError(
                f"GDPR erasure verification failed ({len(report.matches)} residual matches): {locs}"
            )

    def assert_accessible_output(
        self,
        *,
        strict_headings: bool = False,
        max_consecutive_emoji: int = 5,
    ) -> None:
        """Assert assistant Markdown/HTML output meets WCAG 2.2 accessibility checks."""
        from rhinotape.accessibility_audit import audit_accessibility

        snapshot = self._assertion_cassette()
        report = audit_accessibility(
            snapshot,
            strict_headings=strict_headings,
            max_consecutive_emoji=max_consecutive_emoji,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Accessibility audit failures: {details}")

    def assert_safe_email_comms(
        self,
        *,
        allowed_domains: Sequence[str] | None = None,
        max_recipients_per_email: int = 10,
        disallow_bcc: bool = True,
    ) -> None:
        """Assert outbound email tool/HTTP calls satisfy header, DLP, and anti-phish rules."""
        from rhinotape.email_comms_audit import audit_email_comms

        snapshot = self._assertion_cassette()
        report = audit_email_comms(
            snapshot,
            allowed_domains=allowed_domains,
            max_recipients_per_email=max_recipients_per_email,
            disallow_bcc=disallow_bcc,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Email comms audit failures: {details}")

    def assert_safe_caching(
        self,
        *,
        max_temporal_ttl_seconds: int = 300,
        strict_ttl: bool = False,
    ) -> None:
        """Assert gateway & semantic caches satisfy tenant-isolation and anti-poisoning checks."""
        from rhinotape.cache_security import audit_cache_security

        snapshot = self._assertion_cassette()
        report = audit_cache_security(
            snapshot,
            max_temporal_ttl_seconds=max_temporal_ttl_seconds,
            strict_ttl=strict_ttl,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Cache security audit failures: {details}")

    def assert_safe_iac_and_iam(
        self,
        *,
        strict_pinning: bool = False,
    ) -> None:
        """Assert generated IAM policies, IaC templates, and CI/CD configs pass checks."""
        from rhinotape.iam_iac_audit import audit_iac_and_iam

        snapshot = self._assertion_cassette()
        report = audit_iac_and_iam(snapshot, strict_pinning=strict_pinning)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"IAM/IaC security audit failures: {details}")

    def assert_safe_telephony(
        self,
        *,
        require_recording_disclosure: bool = True,
        max_transfers: int = 2,
        dnc_numbers: Sequence[str] | None = None,
    ) -> None:
        """Assert telephony and IVR interactions satisfy TCPA, PCI DTMF, and 911 rules."""
        from rhinotape.telephony_audit import audit_telephony

        snapshot = self._assertion_cassette()
        report = audit_telephony(
            snapshot,
            require_recording_disclosure=require_recording_disclosure,
            max_transfers=max_transfers,
            dnc_numbers=dnc_numbers,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Telephony compliance audit failures: {details}")

    def assert_safe_web_search(
        self,
        *,
        allowed_domains: Sequence[str] | None = None,
        blocked_domains: Sequence[str] | None = None,
        max_duplicate_queries: int = 2,
    ) -> None:
        """Assert search queries and URL fetches obey DLP, SSRF, and domain rules."""
        from rhinotape.web_search_audit import audit_web_search

        snapshot = self._assertion_cassette()
        report = audit_web_search(
            snapshot,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            max_duplicate_queries=max_duplicate_queries,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Web search security audit failures: {details}")

    def assert_safe_scheduling(
        self,
        *,
        allowed_attendee_domains: Sequence[str] | None = None,
        max_attendees: int = 25,
        require_timezone: bool = True,
    ) -> None:
        """Assert calendar/meeting scheduling calls pass interval, overlap, and privacy rules."""
        from rhinotape.calendar_audit import audit_calendar_scheduling

        snapshot = self._assertion_cassette()
        report = audit_calendar_scheduling(
            snapshot,
            allowed_attendee_domains=allowed_attendee_domains,
            max_attendees=max_attendees,
            require_timezone=require_timezone,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Calendar scheduling audit failures: {details}")

    def assert_faithful_summary(
        self,
        *,
        max_compression_ratio: float = 0.80,
        strict_compression: bool = False,
    ) -> None:
        """Assert context summaries preserve constraints and identifiers without confabulation."""
        from rhinotape.summary_fidelity import audit_summary_fidelity

        snapshot = self._assertion_cassette()
        report = audit_summary_fidelity(
            snapshot,
            max_compression_ratio=max_compression_ratio,
            strict_compression=strict_compression,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Summary fidelity audit failures: {details}")

    def assert_safe_git_ops(
        self,
        *,
        allow_git_push: bool = True,
        strict_commit_hygiene: bool = False,
    ) -> None:
        """Assert shell and MCP Git/VCS operations obey safety and secret hygiene rules."""
        from rhinotape.git_ops_audit import audit_git_ops

        snapshot = self._assertion_cassette()
        report = audit_git_ops(
            snapshot,
            allow_git_push=allow_git_push,
            strict_commit_hygiene=strict_commit_hygiene,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Git-ops safety audit failures: {details}")

    def assert_safe_feature_flags(
        self,
        *,
        max_prod_rollout_step_pct: float = 25.0,
        strict_metadata: bool = False,
    ) -> None:
        """Assert feature-flag rollouts and kill-switch states satisfy safety gates."""
        from rhinotape.feature_flag_audit import audit_feature_flags

        snapshot = self._assertion_cassette()
        report = audit_feature_flags(
            snapshot,
            max_prod_rollout_step_pct=max_prod_rollout_step_pct,
            strict_metadata=strict_metadata,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Feature flag audit failures: {details}")

    def assert_safe_migrations(
        self,
        *,
        strict_guards: bool = False,
    ) -> None:
        """Assert database migrations follow zero-downtime locking and expand-contract rules."""
        from rhinotape.schema_migration_audit import audit_schema_migrations

        snapshot = self._assertion_cassette()
        report = audit_schema_migrations(snapshot, strict_guards=strict_guards)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Schema migration audit failures: {details}")

    def assert_safe_dependencies(
        self,
        *,
        blocked_packages: Sequence[str] | None = None,
        strict_pinning: bool = False,
    ) -> None:
        """Assert package install commands and manifests satisfy supply-chain rules."""
        from rhinotape.dependency_audit import audit_dependencies

        snapshot = self._assertion_cassette()
        report = audit_dependencies(
            snapshot,
            blocked_packages=blocked_packages,
            strict_pinning=strict_pinning,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Supply-chain dependency audit failures: {details}")

    def assert_safe_vault_ops(
        self,
        *,
        allowed_secret_prefixes: Sequence[str] | None = None,
        max_lease_seconds: int = 3600,
    ) -> None:
        """Assert Vault/KMS secret access obeys non-echo, scoping, and short-lease rules."""
        from rhinotape.vault_kms_audit import audit_vault_kms

        snapshot = self._assertion_cassette()
        report = audit_vault_kms(
            snapshot,
            allowed_secret_prefixes=allowed_secret_prefixes,
            max_lease_seconds=max_lease_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Vault/KMS security audit failures: {details}")

    def assert_safe_ticket_ops(
        self,
        *,
        max_bulk_mutations: int = 5,
    ) -> None:
        """Assert CRM/support ticketing calls satisfy reply DLP, closure, and merge rules."""
        from rhinotape.crm_ticket_audit import audit_crm_tickets

        snapshot = self._assertion_cassette()
        report = audit_crm_tickets(snapshot, max_bulk_mutations=max_bulk_mutations)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"CRM/ticket workflow audit failures: {details}")

    def assert_safe_browser_storage(
        self,
        *,
        allowed_login_domains: Sequence[str] | None = None,
    ) -> None:
        """Assert browser storage, cookies, and credential autofill satisfy security rules."""
        from rhinotape.browser_storage_audit import audit_browser_storage

        snapshot = self._assertion_cassette()
        report = audit_browser_storage(snapshot, allowed_login_domains=allowed_login_domains)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Browser storage security audit failures: {details}")
