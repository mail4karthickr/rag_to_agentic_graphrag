"""
Domain Graph Schema for TechCorp Engineering Handbook
18-page synthetic document covering org structure, projects, incidents, vendors, customers.

Follows the pattern from neo4j-field/pubmed-knowledge-graph-generation:
- Unique field names across models (prevents LLM confusion)
- Nested ResponseModel with typed fields per entity/relationship
- Field validators for data quality
- json_schema_extra examples for few-shot learning
- ENTITY_FIELD_MAPPING + RELATIONSHIP_MAPPING for Neo4j ingestion
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator, ConfigDict
from pydantic.alias_generators import to_snake as _to_snake
from typing import List, Optional


# ═══════════════════════════════════════════════════════
# ENTITY MODELS (15 types)
# ═══════════════════════════════════════════════════════

class Person(BaseModel):
    """An employee, executive, or external contact mentioned in the handbook."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"person_name": "Arun Mehta", "person_role": "CEO & Founder", "person_team": "Executive",
         "person_reports_to": "Board of Directors", "person_location": "San Francisco",
         "person_joined": "2015", "person_previous_company": "Google"},
        {"person_name": "Rahul Sharma", "person_role": "Engineering Manager", "person_team": "Backend",
         "person_reports_to": "Sneha Patel", "person_location": "San Francisco",
         "person_joined": "2019", "person_previous_company": "Uber"},
        {"person_name": "Arjun Reddy", "person_role": "Team Lead", "person_team": "Backend",
         "person_reports_to": "Rahul Sharma", "person_specialization": "Backend API"},
    ]})

    person_name: str = Field(description="Full name, e.g. 'Rahul Sharma', 'Arjun Reddy'")
    person_role: str = Field(
        description=(
            "Job title **exactly as written in the handbook** for that person in this chunk (org tables, "
            "reporting lines, bios)—e.g. 'QA Team Lead', 'Engineering Manager, QA', 'VP of Engineering', 'CTO', "
            "'CEO'. Do **not** shorten to generic labels like 'Engineer', 'Manager', or 'QA Manager' if the text "
            "gives a more specific title. **CTO** and **VP of Engineering** are different roles; copy the correct one."
        )
    )
    person_team: Optional[str] = Field(default=None, description="Team name: Executive, Backend, Frontend, Data Engineering, Platform Infrastructure, Quality Assurance, Product, Sales")
    person_reports_to: Optional[str] = Field(default=None, description="Name of direct manager")
    person_location: Optional[str] = Field(default=None, description="City: San Francisco, Bangalore")
    person_joined: Optional[str] = Field(default=None, description="Year joined TechCorp")
    person_previous_company: Optional[str] = Field(default=None, description="Previous employer if mentioned")
    person_specialization: Optional[str] = Field(default=None, description="Area of expertise if mentioned")

    @field_validator("person_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        return v.strip()


class Team(BaseModel):
    """An engineering or business team at TechCorp."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"team_name": "Backend", "team_manager": "Rahul Sharma", "team_size": 28,
         "team_location": "San Francisco",
         "team_responsibilities": "server-side development, 45+ microservices, REST/GraphQL APIs, authentication, data ingestion, webhooks, background jobs"},
        {"team_name": "Data Engineering", "team_manager": "Neha Gupta", "team_size": 18,
         "team_location": "San Francisco",
         "team_responsibilities": "data pipelines, ETL, ML model serving, Customer 360 Pipeline"},
        {"team_name": "Quality Assurance", "team_manager": "Pooja Verma", "team_size": 15,
         "team_location": "Bangalore",
         "team_responsibilities": "automated testing, load testing, security testing, release validation"},
    ]})

    team_name: str = Field(description="Team name: Backend, Frontend, Data Engineering, Platform Infrastructure, Quality Assurance")
    team_manager: Optional[str] = Field(default=None, description="Engineering Manager name")
    team_lead: Optional[str] = Field(default=None, description="Team Lead name")
    team_size: Optional[int] = Field(default=None, description="Number of engineers")
    team_location: Optional[str] = Field(default=None, description="Primary office location")
    team_responsibilities: Optional[str] = Field(default=None, description="Key responsibilities")


class Project(BaseModel):
    """A product or project at TechCorp."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"project_name": "InsightHub", "project_type": "flagship_product", "project_launched": "2018",
         "project_status": "active", "project_revenue": "$30M ARR",
         "project_description": "business intelligence platform with real-time dashboards, custom reports, automated alerting",
         "project_customer_count": 180},
        {"project_name": "Project Atlas", "project_type": "product", "project_launched": "Q1 2023",
         "project_status": "active",
         "project_description": "customer analytics and churn prediction platform",
         "project_customer_count": 45},
        {"project_name": "Project Meridian", "project_type": "internal_initiative", "project_launched": "Q3 2024",
         "project_budget": "$1.2M",
         "project_description": "developer productivity initiative to reduce infrastructure overhead"},
        {"project_name": "Project Lighthouse", "project_type": "product", "project_launched": "January 2025",
         "project_status": "beta",
         "project_description": "AI-powered assistant using RAG pipeline with Claude API"},
    ]})

    project_name: str = Field(description="Project name: InsightHub, Project Atlas, Project Meridian, Project Lighthouse")
    project_type: Optional[str] = Field(default=None, description="Type: flagship_product, product, internal_initiative, beta")
    project_launched: Optional[str] = Field(default=None, description="Launch date or quarter")
    project_status: Optional[str] = Field(default=None, description="Status: active, beta, planned, completed")
    project_revenue: Optional[str] = Field(default=None, description="Annual recurring revenue if mentioned")
    project_budget: Optional[str] = Field(default=None, description="Budget if mentioned")
    project_description: Optional[str] = Field(default=None, description="Brief description")
    project_customer_count: Optional[int] = Field(default=None, description="Number of customers using this product")


class Technology(BaseModel):
    """A technology, framework, language, or tool used at TechCorp."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"tech_name": "Python 3.12 / FastAPI", "tech_category": "api_framework", "tech_owned_by": "Backend Team"},
        {"tech_name": "React / Next.js / TypeScript", "tech_category": "frontend", "tech_owned_by": "Frontend Team"},
        {"tech_name": "PostgreSQL 16", "tech_category": "database", "tech_owned_by": "Backend Team"},
        {"tech_name": "Neo4j 5.x", "tech_category": "graph_database", "tech_owned_by": "Data Engineering"},
        {"tech_name": "Redis 7.2", "tech_category": "cache", "tech_owned_by": "Platform Team"},
        {"tech_name": "Snowflake", "tech_category": "data_warehouse", "tech_owned_by": "Data Engineering"},
        {"tech_name": "AWS EKS", "tech_category": "container_orchestration", "tech_owned_by": "Platform Team"},
        {"tech_name": "MLflow / AWS SageMaker", "tech_category": "ml_serving", "tech_owned_by": "Data Engineering"},
    ]})

    tech_name: str = Field(description="Technology name and version if known")
    tech_category: Optional[str] = Field(default=None, description="Category: api_framework, frontend, database, graph_database, cache, data_warehouse, container_orchestration, monitoring, ml_serving, ci_cd, llm_api, cdn, messaging")
    tech_owned_by: Optional[str] = Field(default=None, description="Team that owns/manages this technology")
    tech_used_by: Optional[str] = Field(default=None, description="Products that use this technology")


class Vendor(BaseModel):
    """An external vendor, partner, or service provider."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"vendor_name": "Amazon Web Services (AWS)", "vendor_service": "cloud infrastructure (EKS, S3, SageMaker, CloudFront)",
         "vendor_contract_value": "$2.4M/year", "vendor_primary_contact": "Deepak Menon", "vendor_since": "2016"},
        {"vendor_name": "StreamPipe Inc", "vendor_service": "ETL pipeline tools",
         "vendor_contract_value": "$200K/year", "vendor_primary_contact": "Neha Gupta / Amit Tiwari",
         "vendor_since": "2024", "vendor_replaced": "DataFlow Corp"},
        {"vendor_name": "DataFlow Corp", "vendor_service": "ETL pipeline tools (replaced)",
         "vendor_status": "terminated", "vendor_termination_reason": "7 data quality incidents in 18 months"},
        {"vendor_name": "Anthropic", "vendor_service": "LLM API (Claude)",
         "vendor_contract_value": "$90K/year", "vendor_since": "2024"},
    ]})

    vendor_name: str = Field(description="Full vendor name")
    vendor_service: Optional[str] = Field(default=None, description="What service they provide")
    vendor_contract_value: Optional[str] = Field(default=None, description="Annual contract value")
    vendor_primary_contact: Optional[str] = Field(default=None, description="TechCorp person managing this vendor")
    vendor_since: Optional[str] = Field(default=None, description="Year relationship started")
    vendor_status: Optional[str] = Field(default=None, description="Status: active, terminated, under_evaluation")
    vendor_replaced: Optional[str] = Field(default=None, description="Previous vendor this one replaced")
    vendor_termination_reason: Optional[str] = Field(default=None, description="Why the vendor was terminated")


class Customer(BaseModel):
    """An enterprise customer of TechCorp."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"customer_name": "GlobalBank", "customer_products": "InsightHub, Atlas, Lighthouse (beta)",
         "customer_arr": "$3.2M", "customer_account_manager": "David Chen", "customer_satisfaction": 4.1},
        {"customer_name": "HealthFirst Insurance", "customer_products": "InsightHub, Atlas",
         "customer_arr": "$1.4M", "customer_account_manager": "David Chen", "customer_satisfaction": 2.8,
         "customer_issues": "3 data accuracy issues, 2 during DataFlow era"},
        {"customer_name": "RetailMax", "customer_products": "InsightHub",
         "customer_arr": "$950K", "customer_account_manager": "Sarah Wong", "customer_satisfaction": 3.2,
         "customer_issues": "reported unacceptable dashboard load times"},
    ]})

    customer_name: str = Field(description="Customer company name")
    customer_products: Optional[str] = Field(default=None, description="Products used")
    customer_arr: Optional[str] = Field(default=None, description="Annual recurring revenue")
    customer_account_manager: Optional[str] = Field(default=None, description="TechCorp account manager")
    customer_satisfaction: Optional[float] = Field(default=None, description="Satisfaction score out of 5")
    customer_issues: Optional[str] = Field(default=None, description="Known issues or complaints")


class Incident(BaseModel):
    """A production incident (P0 or P1) documented in the handbook."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"incident_id": "INC-2024-001", "incident_title": "Project Atlas Database Outage",
         "incident_date": "March 15, 2024", "incident_severity": "P0",
         "incident_duration": "4 hours 23 minutes", "incident_affected_product": "Project Atlas",
         "incident_impact": "Complete loss of Atlas analytics dashboard for all 45 enterprise customers",
         "incident_root_cause": "PostgreSQL connection pool exhaustion during planned migration",
         "incident_resolution": "Arjun Reddy rolled back migration, Karthik Raman cleared Mumbai Redis cache"},
        {"incident_id": "INC-2024-003", "incident_title": "Customer Data Loss Event",
         "incident_date": "August 2024", "incident_severity": "P1",
         "incident_affected_product": "Project Atlas",
         "incident_root_cause": "DataFlow Corp ETL bug silently dropped 2.3 million customer events",
         "incident_resolution": "triggered switch to StreamPipe Inc"},
    ]})

    incident_id: str = Field(description="Incident ID, e.g. 'INC-2024-001'")
    incident_title: Optional[str] = Field(default=None, description="Short title")
    incident_date: Optional[str] = Field(default=None, description="Date of incident")
    incident_severity: Optional[str] = Field(default=None, description="Severity: P0 (critical), P1 (major)")
    incident_duration: Optional[str] = Field(default=None, description="Duration of the incident")
    incident_affected_product: Optional[str] = Field(default=None, description="Product affected")
    incident_impact: Optional[str] = Field(default=None, description="Business impact")
    incident_root_cause: Optional[str] = Field(default=None, description="Root cause")
    incident_resolution: Optional[str] = Field(default=None, description="How it was resolved")
    incident_action_items: Optional[str] = Field(default=None, description="Follow-up actions or preventive measures")


class Component(BaseModel):
    """A software component, service, pipeline, or system within TechCorp's architecture."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"component_name": "Customer 360 Pipeline", "component_type": "data_pipeline",
         "component_owned_by": "Data Engineering (Neha Gupta)",
         "component_description": "aggregates customer behavior data from web analytics, CRM, support tickets into unified customer profile"},
        {"component_name": "Atlas Analytics Engine", "component_type": "backend_service",
         "component_owned_by": "Backend Team (Rahul Sharma)"},
        {"component_name": "Atlas Explorer UI", "component_type": "frontend",
         "component_owned_by": "Frontend Team (Priya Nair)"},
        {"component_name": "Churn Prediction ML Model", "component_type": "ml_model",
         "component_owned_by": "Data Engineering (Amit Tiwari)"},
        {"component_name": "Graph Sync Service", "component_type": "backend_service",
         "component_owned_by": "Backend (Divya Krishnan) + Data Engineering (Neha Gupta)"},
    ]})

    component_name: str = Field(description="Name of the component or service")
    component_type: Optional[str] = Field(default=None, description="Type: backend_service, frontend, data_pipeline, ml_model, infrastructure, api_gateway, cache_layer")
    component_owned_by: Optional[str] = Field(default=None, description="Team and person who own this component")
    component_description: Optional[str] = Field(default=None, description="What the component does")
    component_feeds_into: Optional[str] = Field(default=None, description="What this component feeds data into")


class Policy(BaseModel):
    """A company policy, process, or operational procedure."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"policy_name": "On-Call Rotation Policy", "policy_category": "operations",
         "policy_description": "weekly rotation per team, P0 response within 15 minutes, P1 within 1 hour"},
        {"policy_name": "Code Review Policy", "policy_category": "development",
         "policy_description": "all PRs require 2 approvals before merge, 1 from team lead"},
        {"policy_name": "Blameless Postmortem Culture", "policy_category": "incident_management",
         "policy_description": "all incidents reviewed by VP of Engineering, focus on systemic fixes not individual blame"},
        {"policy_name": "Vendor Evaluation Process", "policy_category": "vendor_management",
         "policy_description": "triggered by quality incidents, includes POC phase and migration plan"},
    ]})

    policy_name: str = Field(description="Name of the policy or process")
    policy_category: Optional[str] = Field(default=None, description="Category: operations, development, incident_management, vendor_management, security, deployment")
    policy_description: Optional[str] = Field(default=None, description="What the policy requires")


class OnCallSchedule(BaseModel):
    """An on-call assignment for a team member."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"oncall_team": "Backend", "oncall_primary": "Arjun Reddy (Week 1-2), Divya Krishnan (Week 3-4)",
         "oncall_secondary": "Rahul Sharma", "oncall_escalation": "Sneha Patel"},
    ]})

    oncall_team: str = Field(description="Team name")
    oncall_primary: Optional[str] = Field(default=None, description="Primary on-call person(s)")
    oncall_secondary: Optional[str] = Field(default=None, description="Secondary/backup on-call")
    oncall_escalation: Optional[str] = Field(default=None, description="Escalation manager")


class FundingEvent(BaseModel):
    """A funding round, investment, or financial milestone."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"funding_description": "Bootstrapped with $500K personal savings", "funding_date": "2015",
         "funding_source": "Arun Mehta"},
        {"funding_description": "$5M Series A round", "funding_date": "2016",
         "funding_source": "Sequoia Capital"},
        {"funding_description": "$25M Series B round", "funding_date": "2019",
         "funding_source": "Andreessen Horowitz"},
    ]})

    funding_description: str = Field(description="Description of the funding event")
    funding_date: Optional[str] = Field(default=None, description="Year or date")
    funding_source: Optional[str] = Field(default=None, description="Investor or source")
    funding_amount: Optional[str] = Field(default=None, description="Amount raised")


class VendorMigration(BaseModel):
    """A vendor transition or migration event."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"migration_from": "DataFlow Corp", "migration_to": "StreamPipe Inc",
         "migration_date": "Q2 2024", "migration_reason": "7 data quality incidents in 18 months",
         "migration_led_by": "Amit Tiwari", "migration_approved_by": "Vikram Rao",
         "migration_affected_project": "Project Atlas Customer 360 Pipeline"},
    ]})

    migration_from: str = Field(description="Previous vendor")
    migration_to: str = Field(description="New vendor")
    migration_date: Optional[str] = Field(default=None, description="When the migration occurred")
    migration_reason: Optional[str] = Field(default=None, description="Why the migration happened")
    migration_led_by: Optional[str] = Field(default=None, description="Person who led the migration")
    migration_approved_by: Optional[str] = Field(default=None, description="Person who approved")
    migration_affected_project: Optional[str] = Field(default=None, description="Projects affected")


class CustomerFeedback(BaseModel):
    """Specific feedback, complaint, or request from a customer."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"feedback_customer": "RetailMax", "feedback_type": "complaint",
         "feedback_description": "reported unacceptable dashboard load times",
         "feedback_escalated_to": "David Chen (VP of Sales) → Sneha Patel (VP of Engineering)"},
        {"feedback_customer": "HealthFirst Insurance", "feedback_type": "complaint",
         "feedback_description": "3 data accuracy issues, 2 during DataFlow era",
         "feedback_related_incident": "INC-2024-003"},
        {"feedback_customer": "GlobalBank", "feedback_type": "feature_request",
         "feedback_description": "requested deeper drill-down capabilities and more granular access controls"},
    ]})

    feedback_customer: str = Field(description="Customer name")
    feedback_type: Optional[str] = Field(default=None, description="Type: complaint, feature_request, praise, escalation")
    feedback_description: Optional[str] = Field(default=None, description="What the feedback was")
    feedback_escalated_to: Optional[str] = Field(default=None, description="Who it was escalated to")
    feedback_related_incident: Optional[str] = Field(default=None, description="Related incident ID if any")


# ═══════════════════════════════════════════════════════
# RELATIONSHIP MODELS (25 types)
# ═══════════════════════════════════════════════════════

class ReportsTo(BaseModel):
    """Person REPORTS_TO another person."""
    subordinate_ref: str; manager_ref: str

class ManagesTeam(BaseModel):
    """Person MANAGES a team."""
    manager_ref: str; team_ref: str

class MemberOf(BaseModel):
    """Person is MEMBER_OF a team."""
    person_ref: str; team_ref: str

class WorksOnProject(BaseModel):
    """Team or person WORKS_ON a project."""
    worker_ref: str; project_ref: str; contribution: Optional[str] = None

class OwnsComponent(BaseModel):
    """Team or person OWNS a software component."""
    owner_ref: str; component_ref: str

class UsesTechnology(BaseModel):
    """Team or project USES a technology."""
    user_ref: str; tech_ref: str

class ContractedWith(BaseModel):
    """TechCorp CONTRACTED_WITH a vendor."""
    vendor_ref: str; service_ref: str; contact_ref: Optional[str] = None

class ReplacedVendor(BaseModel):
    """New vendor REPLACED old vendor."""
    new_vendor_ref: str; old_vendor_ref: str; reason: Optional[str] = None

class CustomerUsesProduct(BaseModel):
    """Customer USES a product."""
    customer_ref: str; product_ref: str

class ManagedBy(BaseModel):
    """Customer account MANAGED_BY a person."""
    customer_ref: str; manager_ref: str

class CausedIncident(BaseModel):
    """Something CAUSED an incident."""
    cause_ref: str; incident_ref: str

class ResolvedIncident(BaseModel):
    """Person RESOLVED an incident."""
    resolver_ref: str; incident_ref: str; resolution_action: Optional[str] = None

class AffectedProduct(BaseModel):
    """Incident AFFECTED a product."""
    incident_ref: str; product_ref: str

class AffectedCustomer(BaseModel):
    """Incident AFFECTED a customer."""
    incident_ref: str; customer_ref: str

class EscalatedTo(BaseModel):
    """Issue ESCALATED_TO a person."""
    issue_ref: str; escalated_to_ref: str; escalated_from_ref: Optional[str] = None

class FeedsInto(BaseModel):
    """Component FEEDS_INTO another component or product."""
    source_ref: str; target_ref: str

class InvestigatedBy(BaseModel):
    """Incident INVESTIGATED_BY a person."""
    incident_ref: str; investigator_ref: str

class BuiltBy(BaseModel):
    """Component or feature BUILT_BY a person."""
    component_ref: str; builder_ref: str

class ApprovedBy(BaseModel):
    """Decision or project APPROVED_BY a person."""
    item_ref: str; approver_ref: str

class TriggeredMigration(BaseModel):
    """An incident or event TRIGGERED a vendor migration."""
    trigger_ref: str; migration_ref: str

class FundedBy(BaseModel):
    """Company or project FUNDED_BY an investor or person."""
    item_ref: str; funder_ref: str; amount: Optional[str] = None

class OnCallFor(BaseModel):
    """Person is ON_CALL_FOR a team."""
    person_ref: str; team_ref: str; role: Optional[str] = None

class DependsOn(BaseModel):
    """A component or project DEPENDS_ON a technology or vendor."""
    dependent_ref: str; dependency_ref: str

class ProvidedFeedback(BaseModel):
    """Customer PROVIDED_FEEDBACK about a product or issue."""
    customer_ref: str; feedback_ref: str

class ActionItemFrom(BaseModel):
    """An action item or preventive measure FROM an incident."""
    action_ref: str; incident_ref: str; assigned_to: Optional[str] = None


# ═══════════════════════════════════════════════════════
# TOP-LEVEL RESPONSE MODEL
# ═══════════════════════════════════════════════════════

class ResponseModel(BaseModel):
    """Complete entity and relationship extraction from a chunk of the TechCorp Engineering Handbook.

    Extract ALL entities and relationships EXPLICITLY stated in the text.
    Use full names consistently: 'Rahul Sharma' not 'Rahul'.
    Capture reporting chains: who reports to whom.
    Capture incident chains: root cause → impact → resolution → action items.
    Capture vendor chains: vendor → service → contact → issues → migration.
    """

    # ── Entities (15 types) ──
    persons: List[Person] = Field(default_factory=list, description="People: employees, executives, external contacts")
    teams: List[Team] = Field(default_factory=list, description="Engineering and business teams")
    projects: List[Project] = Field(default_factory=list, description="Products and initiatives")
    technologies: List[Technology] = Field(default_factory=list, description="Tech stack: languages, frameworks, databases, tools")
    vendors: List[Vendor] = Field(default_factory=list, description="External vendors and service providers")
    customers: List[Customer] = Field(default_factory=list, description="Enterprise customers")
    incidents: List[Incident] = Field(default_factory=list, description="Production incidents (P0/P1)")
    components: List[Component] = Field(default_factory=list, description="Software components, services, pipelines")
    policies: List[Policy] = Field(default_factory=list, description="Company policies and processes")
    oncall_schedules: List[OnCallSchedule] = Field(default_factory=list, description="On-call rotation assignments")
    funding_events: List[FundingEvent] = Field(default_factory=list, description="Funding rounds and investments")
    vendor_migrations: List[VendorMigration] = Field(default_factory=list, description="Vendor transition events")
    customer_feedback: List[CustomerFeedback] = Field(default_factory=list, description="Customer complaints, requests, praise")

    # ── Relationships (25 types) ──
    reports_to: List[ReportsTo] = Field(default_factory=list, description="Person reports to manager")
    manages_team: List[ManagesTeam] = Field(default_factory=list, description="Person manages a team")
    member_of: List[MemberOf] = Field(default_factory=list, description="Person is member of a team")
    works_on_project: List[WorksOnProject] = Field(default_factory=list, description="Team/person works on a project")
    owns_component: List[OwnsComponent] = Field(default_factory=list, description="Team/person owns a component")
    uses_technology: List[UsesTechnology] = Field(default_factory=list, description="Team/project uses a technology")
    contracted_with: List[ContractedWith] = Field(default_factory=list, description="TechCorp contracted with vendor")
    replaced_vendor: List[ReplacedVendor] = Field(default_factory=list, description="New vendor replaced old vendor")
    customer_uses_product: List[CustomerUsesProduct] = Field(default_factory=list, description="Customer uses a product")
    managed_by: List[ManagedBy] = Field(default_factory=list, description="Customer account managed by person")
    caused_incident: List[CausedIncident] = Field(default_factory=list, description="Something caused an incident")
    resolved_incident: List[ResolvedIncident] = Field(default_factory=list, description="Person resolved an incident")
    affected_product: List[AffectedProduct] = Field(default_factory=list, description="Incident affected a product")
    affected_customer: List[AffectedCustomer] = Field(default_factory=list, description="Incident affected a customer")
    escalated_to: List[EscalatedTo] = Field(default_factory=list, description="Issue escalated to a person")
    feeds_into: List[FeedsInto] = Field(default_factory=list, description="Component feeds data into another")
    investigated_by: List[InvestigatedBy] = Field(default_factory=list, description="Incident investigated by person")
    built_by: List[BuiltBy] = Field(default_factory=list, description="Component built by person")
    approved_by: List[ApprovedBy] = Field(default_factory=list, description="Decision approved by person")
    triggered_migration: List[TriggeredMigration] = Field(default_factory=list, description="Incident triggered vendor migration")
    funded_by: List[FundedBy] = Field(default_factory=list, description="Company/project funded by investor")
    on_call_for: List[OnCallFor] = Field(default_factory=list, description="Person on-call for team")
    depends_on: List[DependsOn] = Field(default_factory=list, description="Component depends on technology/vendor")
    provided_feedback: List[ProvidedFeedback] = Field(default_factory=list, description="Customer provided feedback")
    action_item_from: List[ActionItemFrom] = Field(default_factory=list, description="Action item from incident")


# ═══════════════════════════════════════════════════════
# NEO4J INGESTION HELPERS
# ═══════════════════════════════════════════════════════

ENTITY_FIELD_MAPPING = {
    "Person": {"person_name": "name", "person_role": "role", "person_team": "team",
               "person_reports_to": "reports_to", "person_location": "location",
               "person_joined": "joined", "person_previous_company": "previous_company",
               "person_specialization": "specialization"},
    "Team": {"team_name": "name", "team_manager": "manager", "team_lead": "lead",
             "team_size": "size", "team_location": "location", "team_responsibilities": "responsibilities"},
    "Project": {"project_name": "name", "project_type": "type", "project_launched": "launched",
                "project_status": "status", "project_revenue": "revenue", "project_budget": "budget",
                "project_description": "description", "project_customer_count": "customer_count"},
    "Technology": {"tech_name": "name", "tech_category": "category",
                   "tech_owned_by": "owned_by", "tech_used_by": "used_by"},
    "Vendor": {"vendor_name": "name", "vendor_service": "service", "vendor_contract_value": "contract_value",
               "vendor_primary_contact": "primary_contact", "vendor_since": "since",
               "vendor_status": "status", "vendor_replaced": "replaced", "vendor_termination_reason": "termination_reason"},
    "Customer": {"customer_name": "name", "customer_products": "products", "customer_arr": "arr",
                 "customer_account_manager": "account_manager", "customer_satisfaction": "satisfaction",
                 "customer_issues": "issues"},
    "Incident": {"incident_id": "id", "incident_title": "title", "incident_date": "date",
                 "incident_severity": "severity", "incident_duration": "duration",
                 "incident_affected_product": "affected_product", "incident_impact": "impact",
                 "incident_root_cause": "root_cause", "incident_resolution": "resolution",
                 "incident_action_items": "action_items"},
    "Component": {"component_name": "name", "component_type": "type", "component_owned_by": "owned_by",
                  "component_description": "description", "component_feeds_into": "feeds_into"},
    "Policy": {"policy_name": "name", "policy_category": "category", "policy_description": "description"},
    "OnCallSchedule": {"oncall_team": "team", "oncall_primary": "primary",
                       "oncall_secondary": "secondary", "oncall_escalation": "escalation"},
    "FundingEvent": {"funding_description": "description", "funding_date": "date",
                     "funding_source": "source", "funding_amount": "amount"},
    "VendorMigration": {"migration_from": "from_vendor", "migration_to": "to_vendor",
                        "migration_date": "date", "migration_reason": "reason",
                        "migration_led_by": "led_by", "migration_approved_by": "approved_by",
                        "migration_affected_project": "affected_project"},
    "CustomerFeedback": {"feedback_customer": "customer", "feedback_type": "type",
                         "feedback_description": "description", "feedback_escalated_to": "escalated_to",
                         "feedback_related_incident": "related_incident"},
}

RELATIONSHIP_MAPPING = {
    "ReportsTo": ("subordinate_ref", "manager_ref", "REPORTS_TO"),
    "ManagesTeam": ("manager_ref", "team_ref", "MANAGES"),
    "MemberOf": ("person_ref", "team_ref", "MEMBER_OF"),
    "WorksOnProject": ("worker_ref", "project_ref", "WORKS_ON"),
    "OwnsComponent": ("owner_ref", "component_ref", "OWNS"),
    "UsesTechnology": ("user_ref", "tech_ref", "USES"),
    "ContractedWith": ("vendor_ref", "service_ref", "CONTRACTED_WITH"),
    "ReplacedVendor": ("new_vendor_ref", "old_vendor_ref", "REPLACED"),
    "CustomerUsesProduct": ("customer_ref", "product_ref", "USES_PRODUCT"),
    "ManagedBy": ("customer_ref", "manager_ref", "MANAGED_BY"),
    "CausedIncident": ("cause_ref", "incident_ref", "CAUSED"),
    "ResolvedIncident": ("resolver_ref", "incident_ref", "RESOLVED"),
    "AffectedProduct": ("incident_ref", "product_ref", "AFFECTED"),
    "AffectedCustomer": ("incident_ref", "customer_ref", "AFFECTED_CUSTOMER"),
    "EscalatedTo": ("issue_ref", "escalated_to_ref", "ESCALATED_TO"),
    "FeedsInto": ("source_ref", "target_ref", "FEEDS_INTO"),
    "InvestigatedBy": ("incident_ref", "investigator_ref", "INVESTIGATED_BY"),
    "BuiltBy": ("component_ref", "builder_ref", "BUILT_BY"),
    "ApprovedBy": ("item_ref", "approver_ref", "APPROVED_BY"),
    "TriggeredMigration": ("trigger_ref", "migration_ref", "TRIGGERED"),
    "FundedBy": ("item_ref", "funder_ref", "FUNDED_BY"),
    "OnCallFor": ("person_ref", "team_ref", "ON_CALL_FOR"),
    "DependsOn": ("dependent_ref", "dependency_ref", "DEPENDS_ON"),
    "ProvidedFeedback": ("customer_ref", "feedback_ref", "PROVIDED_FEEDBACK"),
    "ActionItemFrom": ("action_ref", "incident_ref", "ACTION_ITEM_FROM"),
}

RELATIONSHIP_ENDPOINT_LABELS = {
    "ReportsTo": (["Person"], ["Person"]),
    "ManagesTeam": (["Person"], ["Team"]),
    "MemberOf": (["Person"], ["Team"]),
    "WorksOnProject": (["Person", "Team"], ["Project"]),
    "OwnsComponent": (["Person", "Team"], ["Component"]),
    "UsesTechnology": (["Person", "Team", "Project"], ["Technology"]),
    "ContractedWith": (["Vendor"], ["Technology", "Component", "Project"]),
    "ReplacedVendor": (["Vendor"], ["Vendor"]),
    "CustomerUsesProduct": (["Customer"], ["Project"]),
    "ManagedBy": (["Customer"], ["Person"]),
    "CausedIncident": (["Component", "Technology", "Vendor", "Project"], ["Incident"]),
    "ResolvedIncident": (["Person"], ["Incident"]),
    "AffectedProduct": (["Incident"], ["Project"]),
    "AffectedCustomer": (["Incident"], ["Customer"]),
    "EscalatedTo": (["Incident", "CustomerFeedback", "Project", "VendorMigration"], ["Person"]),
    "FeedsInto": (["Component"], ["Component", "Project"]),
    "InvestigatedBy": (["Incident"], ["Person"]),
    "BuiltBy": (["Component"], ["Person"]),
    "ApprovedBy": (["Project", "VendorMigration", "FundingEvent", "Policy"], ["Person"]),
    "TriggeredMigration": (["Incident", "CustomerFeedback"], ["VendorMigration"]),
    "FundedBy": (["Project", "FundingEvent"], ["Person", "Vendor"]),
    "OnCallFor": (["Person"], ["Team"]),
    "DependsOn": (["Component", "Project"], ["Technology", "Vendor"]),
    "ProvidedFeedback": (["Customer"], ["CustomerFeedback"]),
    "ActionItemFrom": (["Policy", "Project", "Component"], ["Incident"]),
}


if __name__ == "__main__":
    import json
    schema = ResponseModel.model_json_schema()
    print(f"✅ TechCorp Domain Graph Schema")
    print(f"\n   Entity types: {len(ENTITY_FIELD_MAPPING)}")
    for name in ENTITY_FIELD_MAPPING:
        fields = len(ENTITY_FIELD_MAPPING[name])
        print(f"      • {name} ({fields} properties)")
    print(f"\n   Relationship types: {len(RELATIONSHIP_MAPPING)}")
    for name, (_, _, rel) in RELATIONSHIP_MAPPING.items():
        print(f"      • {rel}")
    print(f"\n   Schema size: {len(json.dumps(schema)):,} chars")
