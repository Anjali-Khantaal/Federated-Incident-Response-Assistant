from __future__ import annotations

import random
from typing import Dict, List

INTENT_META = {
    "network": {
        "display_name": "Network incident",
        "team": "Network Operations",
        "summary": "Connectivity, gateways, routes, VPNs, or packet loss.",
    },
    "restart": {
        "display_name": "Service restart",
        "team": "Platform Operations",
        "summary": "Restart or recover a daemon, service, proxy, or worker.",
    },
    "identity": {
        "display_name": "Identity and access",
        "team": "IAM Support",
        "summary": "Expired tokens, failed logins, permissions, or account unlocks.",
    },
    "storage": {
        "display_name": "Storage and quota",
        "team": "Storage Operations",
        "summary": "Quota pressure, blocked uploads, archive errors, or cache growth.",
    },
    "compute": {
        "display_name": "Batch and compute",
        "team": "Compute Operations",
        "summary": "Jobs stuck pending, workers unhealthy, scheduler issues, or drained queues.",
    },
}

CLIENTS: Dict[str, Dict] = {
    "detector_ops": {
        "display_name": "Detector Ops",
        "description": "Private runbooks for data-taking gateways, readout services, and shift accounts.",
        "systems": {
            "vpn": "detnet-vpn",
            "gateway": "readout-gateway",
            "service": "event-builder",
            "daemon": "readout-sidecar",
            "portal": "shift-console",
            "credential": "shift token",
            "storage": "daq-buffer",
            "cache": "spill-cache",
            "scheduler": "reco-queue",
            "queue": "prompt-reco",
            "site": "detector subnet",
            "proxy": "rdaq-proxy",
            "worker": "event-worker",
            "job": "reconstruction job",
            "fs": "raw-data mount",
        },
        "knowledge_base": [
            {
                "title": "DetNet VPN Recovery",
                "content": (
                    "Symptoms:\n"
                    "- detnet-vpn connects but drops every few minutes.\n"
                    "- readout-gateway is reachable from the bastion but not from operator laptops.\n\n"
                    "Checks:\n"
                    "1. Confirm the bastion can resolve readout-gateway.\n"
                    "2. Verify the route to rdaq-proxy from the operator network.\n"
                    "3. Check packet loss on the detector subnet for 5 minutes.\n\n"
                    "Actions:\n"
                    "1. Re-login to detnet-vpn.\n"
                    "2. Restart the readout-sidecar on the bastion host.\n"
                    "3. If route loss persists, page Network Operations."
                ),
            },
            {
                "title": "Event Builder Restart Procedure",
                "content": (
                    "Use this when event-builder is unhealthy or the dashboard shows a red healthcheck.\n"
                    "Actions:\n"
                    "1. Drain new traffic from readout-gateway.\n"
                    "2. Restart event-builder.\n"
                    "3. Watch the event-worker heartbeat for 2 minutes.\n"
                    "Escalation:\n"
                    "- Platform Operations if restart fails twice."
                ),
            },
            {
                "title": "Shift Account Access Runbook",
                "content": (
                    "If an operator cannot access shift-console, check whether the shift token expired.\n"
                    "Actions:\n"
                    "1. Refresh the shift token.\n"
                    "2. Re-authenticate to shift-console.\n"
                    "3. If permissions are still denied, open an IAM Support ticket."
                ),
            },
            {
                "title": "DAQ Buffer Quota Response",
                "content": (
                    "If daq-buffer exceeds 90%, uploads can stall.\n"
                    "Actions:\n"
                    "1. Inspect spill-cache growth.\n"
                    "2. Archive completed runs.\n"
                    "3. If daq-buffer stays above 95% for 10 minutes, escalate to Storage Operations."
                ),
            },
            {
                "title": "Prompt Reconstruction Queue Troubleshooting",
                "content": (
                    "Use this when prompt-reco jobs remain pending or reco-queue workers do not pick up work.\n"
                    "Actions:\n"
                    "1. Verify event-worker heartbeat.\n"
                    "2. Check whether prompt-reco is drained.\n"
                    "3. Resume or restart the queue worker.\n"
                    "Escalation:\n"
                    "- Compute Operations if the queue stays stalled."
                ),
            },
        ],
    },
    "accelerator_ops": {
        "display_name": "Accelerator Ops",
        "description": "Private procedures for machine proxies, control room access, and orbit services.",
        "systems": {
            "vpn": "machine-vpn",
            "gateway": "machine-proxy",
            "service": "orbit-daemon",
            "daemon": "beam-state-exporter",
            "portal": "control-room-ui",
            "credential": "beam permit token",
            "storage": "orbit-archive",
            "cache": "magnet-snapshot-cache",
            "scheduler": "cycle-scheduler",
            "queue": "tune-jobs",
            "site": "machine network",
            "proxy": "timing-proxy",
            "worker": "cycle-worker",
            "job": "beam-tune job",
            "fs": "ops-archive mount",
        },
        "knowledge_base": [
            {
                "title": "Machine VPN and Proxy Recovery",
                "content": (
                    "Symptoms:\n"
                    "- machine-vpn is connected but control-room-ui is unavailable.\n"
                    "- machine-proxy healthcheck is amber.\n\n"
                    "Actions:\n"
                    "1. Verify DNS resolution for machine-proxy.\n"
                    "2. Check route stability inside the machine network.\n"
                    "3. Restart timing-proxy if connectivity flaps continue."
                ),
            },
            {
                "title": "Orbit Daemon Restart",
                "content": (
                    "If orbit-daemon stops publishing fresh state, perform a controlled restart.\n"
                    "Actions:\n"
                    "1. Pause external writes.\n"
                    "2. Restart orbit-daemon.\n"
                    "3. Confirm beam-state-exporter timestamps are advancing.\n"
                    "Escalation:\n"
                    "- Platform Operations on repeated failure."
                ),
            },
            {
                "title": "Control Room Access Recovery",
                "content": (
                    "Users locked out of control-room-ui usually have an expired beam permit token.\n"
                    "Actions:\n"
                    "1. Refresh the beam permit token.\n"
                    "2. Re-login to control-room-ui.\n"
                    "3. If role mapping is missing, escalate to IAM Support."
                ),
            },
            {
                "title": "Orbit Archive Quota Playbook",
                "content": (
                    "If orbit-archive reaches 90%, downstream exporters can block.\n"
                    "Actions:\n"
                    "1. Prune temporary files from magnet-snapshot-cache.\n"
                    "2. Rotate old orbit bundles.\n"
                    "3. Escalate to Storage Operations above 95%."
                ),
            },
            {
                "title": "Cycle Scheduler and Tune Job Failures",
                "content": (
                    "When tune-jobs stay pending, inspect cycle-scheduler and cycle-worker health.\n"
                    "Actions:\n"
                    "1. Confirm cycle-worker is not drained.\n"
                    "2. Resume cycle-scheduler.\n"
                    "3. Escalate to Compute Operations if the queue remains blocked."
                ),
            },
        ],
    },
    "grid_platform": {
        "display_name": "Grid Platform",
        "description": "Private guides for grid gateways, authentication, storage caches, and batch jobs.",
        "systems": {
            "vpn": "grid-vpn",
            "gateway": "submission-gateway",
            "service": "job-router",
            "daemon": "pilot-exporter",
            "portal": "grid-portal",
            "credential": "grid proxy",
            "storage": "rucio-cache",
            "cache": "dataset-staging-cache",
            "scheduler": "htcondor",
            "queue": "analysis-jobs",
            "site": "grid edge network",
            "proxy": "afs-gateway",
            "worker": "pilot-worker",
            "job": "analysis job",
            "fs": "user-space mount",
        },
        "knowledge_base": [
            {
                "title": "Grid VPN and Gateway Connectivity",
                "content": (
                    "Use this when submission-gateway is unreachable from grid-vpn clients.\n"
                    "Actions:\n"
                    "1. Resolve submission-gateway from the bastion.\n"
                    "2. Check packet loss across the grid edge network.\n"
                    "3. Restart afs-gateway if routes are healthy but requests still fail."
                ),
            },
            {
                "title": "Job Router Restart Procedure",
                "content": (
                    "If job-router stops assigning work, drain queue writes before restart.\n"
                    "Actions:\n"
                    "1. Pause new submissions.\n"
                    "2. Restart job-router.\n"
                    "3. Confirm pilot-exporter metrics return to green."
                ),
            },
            {
                "title": "Grid Portal Access Recovery",
                "content": (
                    "Most login issues on grid-portal are caused by an expired grid proxy.\n"
                    "Actions:\n"
                    "1. Renew the grid proxy.\n"
                    "2. Retry the grid-portal login.\n"
                    "3. Escalate to IAM Support if role membership is wrong."
                ),
            },
            {
                "title": "Rucio Cache and Quota Response",
                "content": (
                    "If rucio-cache or dataset-staging-cache grows above thresholds, new staging can fail.\n"
                    "Actions:\n"
                    "1. Remove completed staging bundles.\n"
                    "2. Verify free space on user-space mount.\n"
                    "3. Escalate to Storage Operations if free space remains under 10%."
                ),
            },
            {
                "title": "HTCondor Pending Job Triage",
                "content": (
                    "When analysis-jobs are pending, inspect htcondor and pilot-worker status.\n"
                    "Actions:\n"
                    "1. Check whether pilot-worker is drained.\n"
                    "2. Release held jobs.\n"
                    "3. Escalate to Compute Operations if queue depth keeps rising."
                ),
            },
        ],
    },
}

INTENT_TEMPLATES = {
    "network": [
        "The {vpn} session connects but drops before I can reach {gateway}.",
        "I cannot reach {service} through {gateway} after this morning's patch.",
        "{site} latency spiked and now {proxy} times out.",
        "Can you help with packet loss between my laptop and {gateway} on the {site}?",
        "{vpn} says connected but the dashboard behind {gateway} never loads.",
        "The route to {proxy} keeps flapping from the bastion.",
        "We lost connectivity to {service} and the only clue is a bad route in {site}.",
        "Is there a runbook for when {gateway} is reachable internally but not over {vpn}?",
    ],
    "restart": [
        "How do I restart {service} safely?",
        "The healthcheck is red for {service}; should I restart it now?",
        "{daemon} stopped reporting and I need the recovery steps.",
        "Please give me the restart order for {service} and any dependency checks.",
        "What's the approved procedure when {daemon} is unhealthy?",
        "I need a controlled restart for {service} without causing more damage.",
        "{service} recovered once, then died again. Which service should I restart next?",
        "Show me the runbook for restarting {daemon} after a bad deploy.",
    ],
    "identity": [
        "I cannot log in to {portal}; my {credential} may have expired.",
        "{portal} keeps denying me even after re-authentication.",
        "Which steps fix access to {portal} when the {credential} is stale?",
        "My operator account is locked out of {portal}.",
        "I refreshed credentials but {portal} still says permission denied.",
        "Where is the runbook for expired {credential} and failed login to {portal}?",
        "Who handles access if {portal} rejects a valid {credential}?",
        "I need to regain access to {portal} before shift handover.",
    ],
    "storage": [
        "{storage} is nearly full and uploads are being blocked.",
        "We are above quota on {storage}; how do we clean {cache} safely?",
        "{cache} keeps growing and now writes to {fs} are failing.",
        "What's the storage playbook when {storage} crosses 95 percent?",
        "I need the response steps for a quota alert on {storage}.",
        "The archive is backlogged because {cache} exploded overnight.",
        "How do I free space on {fs} without deleting active data?",
        "Storage warning: {storage} and {cache} are both above threshold.",
    ],
    "compute": [
        "{job} is stuck pending in {scheduler}.",
        "{queue} is filling up and {worker} is not picking up work.",
        "How do I recover when {scheduler} holds every {job}?",
        "I need the runbook for pending work in {queue}.",
        "Can you help diagnose why {worker} is drained and {job} stays queued?",
        "{scheduler} looks healthy but {queue} backlog keeps rising.",
        "What should I check first when {job} never leaves pending?",
        "Where do I start if {worker} stopped processing items from {queue}?",
    ],
}

def get_client_ids() -> List[str]:
    return list(CLIENTS.keys())

def get_client_display_name(client_id: str) -> str:
    return CLIENTS[client_id]["display_name"]

def get_client_docs(client_id: str) -> List[Dict[str, str]]:
    return CLIENTS[client_id]["knowledge_base"]

def sample_questions(client_id: str, limit: int = 5) -> List[str]:
    rows = [row["text"] for row in build_ticket_corpus()[client_id][:limit]]
    return rows

def build_ticket_corpus(seed: int = 7) -> Dict[str, List[Dict[str, str]]]:
    random.seed(seed)
    corpus: Dict[str, List[Dict[str, str]]] = {}
    for client_id, client in CLIENTS.items():
        systems = client["systems"]
        rows: List[Dict[str, str]] = []
        for label, templates in INTENT_TEMPLATES.items():
            for template in templates:
                rows.append(
                    {
                        "client_id": client_id,
                        "label": label,
                        "text": template.format(**systems),
                    }
                )
            # Add a few paraphrases built from the metadata so the task is not too toy-like.
            rows.extend(
                [
                    {
                        "client_id": client_id,
                        "label": label,
                        "text": f"{INTENT_META[label]['display_name']} on {systems['service']} for {client['display_name']}",
                    },
                    {
                        "client_id": client_id,
                        "label": label,
                        "text": f"{INTENT_META[label]['team']} help needed because {systems['service']} triggered a {label} issue",
                    },
                ]
            )
        random.shuffle(rows)
        corpus[client_id] = rows
    return corpus
