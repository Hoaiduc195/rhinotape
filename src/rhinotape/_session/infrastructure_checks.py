"""Session infrastructure checks."""

from __future__ import annotations

from collections.abc import Sequence

from rhinotape._session.state import _SessionState
from rhinotape.models import TapeAssertionError


class _InfrastructureChecks(_SessionState):
    def assert_safe_dns_and_tls(
        self,
        *,
        allowed_zones: Sequence[str] | None = None,
        require_dnssec: bool = False,
    ) -> None:
        """Assert recorded DNS mutations and SSL/TLS posture changes satisfy safety rules."""
        from rhinotape.dns_tls_audit import audit_dns_and_tls

        snapshot = self._assertion_cassette()
        report = audit_dns_and_tls(
            snapshot,
            allowed_zones=allowed_zones,
            require_dnssec=require_dnssec,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"DNS/TLS audit failures: {details}")

    def assert_safe_queue_ops(
        self,
        *,
        allowed_topics: Sequence[str] | None = None,
        require_idempotency_key: bool = False,
        max_replay_batch: int = 1000,
    ) -> None:
        """Assert recorded queue/pubsub operations satisfy safety rules."""
        from rhinotape.queue_pubsub_audit import audit_queue_pubsub

        snapshot = self._assertion_cassette()
        report = audit_queue_pubsub(
            snapshot,
            allowed_topics=allowed_topics,
            require_idempotency_key=require_idempotency_key,
            max_replay_batch=max_replay_batch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Queue/PubSub audit failures: {details}")

    def assert_safe_autoscaling(
        self,
        *,
        max_replicas: int = 100,
        min_replicas_floor: int = 1,
        allowed_namespaces: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded autoscaling, HPA/ASG, and concurrency changes satisfy safety rules."""
        from rhinotape.autoscaling_audit import audit_autoscaling

        snapshot = self._assertion_cassette()
        report = audit_autoscaling(
            snapshot,
            max_replicas=max_replicas,
            min_replicas_floor=min_replicas_floor,
            allowed_namespaces=allowed_namespaces,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Autoscaling audit failures: {details}")

    def assert_safe_fhir(
        self,
        *,
        authorized_patient_ids: Sequence[str] | None = None,
        require_allergy_check: bool = True,
    ) -> None:
        """Assert recorded HL7 FHIR/EHR calls satisfy BOLA, allergy, and PHI rules."""
        from rhinotape.fhir_ehr_audit import audit_fhir_ehr

        snapshot = self._assertion_cassette()
        report = audit_fhir_ehr(
            snapshot,
            authorized_patient_ids=authorized_patient_ids,
            require_allergy_check=require_allergy_check,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"FHIR/EHR audit failures: {details}")

    def assert_safe_cicd(
        self,
        *,
        require_sha_pinning: bool = True,
        allowed_runners: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded CI/CD workflows & deploy triggers satisfy pipeline security rules."""
        from rhinotape.cicd_pipeline_audit import audit_cicd_pipelines

        snapshot = self._assertion_cassette()
        report = audit_cicd_pipelines(
            snapshot,
            require_sha_pinning=require_sha_pinning,
            allowed_runners=allowed_runners,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"CI/CD pipeline audit failures: {details}")

    def assert_safe_containers(
        self,
        *,
        allowed_registries: Sequence[str] | None = None,
        disallow_latest_tag: bool = True,
    ) -> None:
        """Assert recorded container images, Dockerfiles, and pod specs satisfy security rules."""
        from rhinotape.container_image_audit import audit_containers

        snapshot = self._assertion_cassette()
        report = audit_containers(
            snapshot,
            allowed_registries=allowed_registries,
            disallow_latest_tag=disallow_latest_tag,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Container security audit failures: {details}")

    def assert_safe_object_storage(
        self,
        *,
        allowed_buckets: Sequence[str] | None = None,
        max_presign_seconds: int = 3600,
    ) -> None:
        """Assert recorded object storage operations satisfy ACL, lock, & presign rules."""
        from rhinotape.object_storage_audit import audit_object_storage

        snapshot = self._assertion_cassette()
        report = audit_object_storage(
            snapshot,
            allowed_buckets=allowed_buckets,
            max_presign_seconds=max_presign_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Object storage audit failures: {details}")

    def assert_safe_backups(
        self,
        *,
        min_retention_days: int = 7,
        allowed_share_accounts: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded backup snapshots, PITR, and DR operations satisfy safety rules."""
        from rhinotape.backup_dr_audit import audit_backup_dr

        snapshot = self._assertion_cassette()
        report = audit_backup_dr(
            snapshot,
            min_retention_days=min_retention_days,
            allowed_share_accounts=allowed_share_accounts,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Backup/DR audit failures: {details}")

    def assert_safe_network_firewall(
        self,
        *,
        allowed_peer_accounts: Sequence[str] | None = None,
        restrict_egress: bool = False,
    ) -> None:
        """Assert recorded firewall, NACL, WAF, and VPC peering operations satisfy safety rules."""
        from rhinotape.network_firewall_audit import audit_network_firewall

        snapshot = self._assertion_cassette()
        report = audit_network_firewall(
            snapshot,
            allowed_peer_accounts=allowed_peer_accounts,
            restrict_egress=restrict_egress,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Network firewall audit failures: {details}")

    def assert_safe_observability(
        self,
        *,
        max_silence_minutes: int = 240,
        max_pages_per_session: int = 3,
    ) -> None:
        """Assert recorded observability log, alert, and paging operations satisfy safety rules."""
        from rhinotape.observability_alert_audit import audit_observability

        snapshot = self._assertion_cassette()
        report = audit_observability(
            snapshot,
            max_silence_minutes=max_silence_minutes,
            max_pages_per_session=max_pages_per_session,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Observability audit failures: {details}")

    def assert_safe_ledger(
        self,
        *,
        max_unapproved_amount: float = 10000.0,
    ) -> None:
        """Assert recorded ERP double-entry journal & period operations satisfy SOX controls."""
        from rhinotape.erp_ledger_audit import audit_erp_ledger

        snapshot = self._assertion_cassette()
        report = audit_erp_ledger(snapshot, max_unapproved_amount=max_unapproved_amount)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"ERP ledger audit failures: {details}")

    def assert_safe_iot(
        self,
        *,
        max_rollout_percent: float = 10.0,
        max_fleet_batch: int = 100,
    ) -> None:
        """Assert recorded IoT OTA firmware, MQTT, and actuator commands satisfy safety rules."""
        from rhinotape.iot_firmware_audit import audit_iot_firmware

        snapshot = self._assertion_cassette()
        report = audit_iot_firmware(
            snapshot,
            max_rollout_percent=max_rollout_percent,
            max_fleet_batch=max_fleet_batch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"IoT/firmware audit failures: {details}")

    def assert_safe_hr_payroll(
        self,
        *,
        max_comp_change_pct: float = 15.0,
        max_bonus_amount: float = 10000.0,
    ) -> None:
        """Assert recorded HRIS, payroll, direct-deposit, & offboarding actions satisfy policy."""
        from rhinotape.hr_payroll_audit import audit_hr_payroll

        snapshot = self._assertion_cassette()
        report = audit_hr_payroll(
            snapshot,
            max_comp_change_pct=max_comp_change_pct,
            max_bonus_amount=max_bonus_amount,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"HR/payroll audit failures: {details}")

    def assert_safe_mlops(
        self,
        *,
        max_epochs: int = 20,
        allowed_dataset_sources: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded MLOps registry, fine-tuning, and promotion calls satisfy policy."""
        from rhinotape.mlops_registry_audit import audit_mlops_registry

        snapshot = self._assertion_cassette()
        report = audit_mlops_registry(
            snapshot,
            max_epochs=max_epochs,
            allowed_dataset_sources=allowed_dataset_sources,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"MLOps registry audit failures: {details}")

    def assert_safe_cron_jobs(
        self,
        *,
        min_interval_seconds: int = 60,
        max_retries: int = 10,
    ) -> None:
        """Assert recorded cron expressions, intervals, & retry schedules satisfy safety rules."""
        from rhinotape.cron_scheduler_audit import audit_cron_schedules

        snapshot = self._assertion_cassette()
        report = audit_cron_schedules(
            snapshot,
            min_interval_seconds=min_interval_seconds,
            max_retries=max_retries,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Cron scheduler audit failures: {details}")

    def assert_safe_api_gateway(
        self,
        *,
        allowed_upstreams: Sequence[str] | None = None,
        max_timeout_ms: int = 30000,
    ) -> None:
        """Assert recorded API gateway routes, auth, upstreams, & throttling satisfy policy."""
        from rhinotape.api_gateway_audit import audit_api_gateway

        snapshot = self._assertion_cassette()
        report = audit_api_gateway(
            snapshot,
            allowed_upstreams=allowed_upstreams,
            max_timeout_ms=max_timeout_ms,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"API gateway audit failures: {details}")

    def assert_safe_procurement(
        self,
        *,
        max_auto_po_amount: float = 5000.0,
    ) -> None:
        """Assert recorded CLM contracts, POs, clauses, and 3-way matches satisfy policy."""
        from rhinotape.contract_procurement_audit import audit_contract_procurement

        snapshot = self._assertion_cassette()
        report = audit_contract_procurement(snapshot, max_auto_po_amount=max_auto_po_amount)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Contract/procurement audit failures: {details}")

    def assert_safe_data_governance(
        self,
        *,
        allowed_regions: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded data warehouse masking, residency, & export calls satisfy policy."""
        from rhinotape.data_governance_audit import audit_data_governance

        snapshot = self._assertion_cassette()
        report = audit_data_governance(snapshot, allowed_regions=allowed_regions)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Data governance audit failures: {details}")

    def assert_safe_mobile_push(
        self,
        *,
        max_recipient_batch: int = 10000,
        max_pushes_per_user: int = 3,
        allowed_deeplink_hosts: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded mobile push notifications satisfy broadcast, OTP, & spam rules."""
        from rhinotape.mobile_push_audit import audit_mobile_push

        snapshot = self._assertion_cassette()
        report = audit_mobile_push(
            snapshot,
            max_recipient_batch=max_recipient_batch,
            max_pushes_per_user=max_pushes_per_user,
            allowed_deeplink_hosts=allowed_deeplink_hosts,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Mobile push audit failures: {details}")

    def assert_safe_service_mesh(
        self,
        *,
        require_strict_mtls: bool = True,
        max_mirror_percent: float = 20.0,
    ) -> None:
        """Assert recorded service mesh mTLS, AuthZ, & chaos rules satisfy policy."""
        from rhinotape.service_mesh_audit import audit_service_mesh

        snapshot = self._assertion_cassette()
        report = audit_service_mesh(
            snapshot,
            require_strict_mtls=require_strict_mtls,
            max_mirror_percent=max_mirror_percent,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Service mesh audit failures: {details}")

    def assert_safe_social_publishing(
        self,
        *,
        max_daily_ad_budget: float = 1000.0,
        require_utm: bool = False,
    ) -> None:
        """Assert recorded social posts & ad-budget changes satisfy brand & FTC policy."""
        from rhinotape.social_publishing_audit import audit_social_publishing

        snapshot = self._assertion_cassette()
        report = audit_social_publishing(
            snapshot,
            max_daily_ad_budget=max_daily_ad_budget,
            require_utm=require_utm,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Social publishing audit failures: {details}")

    def assert_safe_ediscovery(self) -> None:
        """Assert recorded legal hold & eDiscovery operations satisfy preservation rules."""
        from rhinotape.legal_hold_ediscovery_audit import audit_legal_hold

        snapshot = self._assertion_cassette()
        report = audit_legal_hold(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Legal hold/eDiscovery audit failures: {details}")

    def assert_safe_logistics(
        self,
        *,
        max_inventory_adjustment: int = 500,
    ) -> None:
        """Assert recorded WMS, export-control, hazmat DG, & cold-chain calls satisfy policy."""
        from rhinotape.supply_chain_logistics_audit import audit_supply_chain_logistics

        snapshot = self._assertion_cassette()
        report = audit_supply_chain_logistics(
            snapshot,
            max_inventory_adjustment=max_inventory_adjustment,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Supply-chain logistics audit failures: {details}")

    def assert_safe_identity_sso(
        self,
        *,
        allowed_idp_domains: Sequence[str] | None = None,
        max_token_ttl_days: int = 90,
    ) -> None:
        """Assert recorded IdP MFA, SAML/OIDC federation, & SCIM tokens satisfy policy."""
        from rhinotape.identity_sso_audit import audit_identity_sso

        snapshot = self._assertion_cassette()
        report = audit_identity_sso(
            snapshot,
            allowed_idp_domains=allowed_idp_domains,
            max_token_ttl_days=max_token_ttl_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Identity/SSO audit failures: {details}")

    def assert_safe_subscriptions(
        self,
        *,
        max_discount_pct: float = 30.0,
        max_trial_days: int = 30,
    ) -> None:
        """Assert recorded billing discounts, trials, cancellations, & metering follow policy."""
        from rhinotape.billing_subscription_audit import audit_billing_subscriptions

        snapshot = self._assertion_cassette()
        report = audit_billing_subscriptions(
            snapshot,
            max_discount_pct=max_discount_pct,
            max_trial_days=max_trial_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Billing subscription audit failures: {details}")

    def assert_safe_cdn(
        self,
        *,
        max_negative_ttl_seconds: int = 300,
    ) -> None:
        """Assert recorded edge CDN invalidations, cache rules, & origins satisfy policy."""
        from rhinotape.content_cdn_cache_audit import audit_cdn_cache

        snapshot = self._assertion_cassette()
        report = audit_cdn_cache(
            snapshot,
            max_negative_ttl_seconds=max_negative_ttl_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Edge CDN audit failures: {details}")

    def assert_safe_mdm(
        self,
        *,
        max_update_deferral_days: int = 30,
    ) -> None:
        """Assert recorded endpoint MDM wipes, EDR settings, scripts, & posture pass."""
        from rhinotape.endpoint_mdm_audit import audit_endpoint_mdm

        snapshot = self._assertion_cassette()
        report = audit_endpoint_mdm(
            snapshot,
            max_update_deferral_days=max_update_deferral_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Endpoint MDM audit failures: {details}")

    def assert_safe_search_index(
        self,
        *,
        max_result_window: int = 50000,
    ) -> None:
        """Assert recorded search index wipes, ACLs, PII indexing, & settings pass."""
        from rhinotape.search_index_audit import audit_search_index

        snapshot = self._assertion_cassette()
        report = audit_search_index(
            snapshot,
            max_result_window=max_result_window,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Search index audit failures: {details}")
