# SOP-505: Security Incident Response

## 1. Purpose

This standard operating procedure describes the steps to take when a security
incident is identified or suspected.

## 2. Definitions

A security incident is any event that compromises the confidentiality, integrity,
or availability of company information assets.

## 3. Severity levels

- P1 - active customer-data breach, sustained outage, or active intrusion.
- P2 - confirmed compromise without active data exfiltration.
- P3 - suspicious activity requiring investigation.
- P4 - low-impact issue, no data exposure.

## 4. Initial response

Upon discovery, the on-call engineer must:

1. Open an incident ticket within fifteen (15) minutes.
2. Notify the incident commander and the security team in the #sec-incident channel.
3. For P1 and P2, page legal and the chief information security officer.

## 5. Containment

Isolate affected systems where feasible. Do not power off compromised hosts unless
instructed; volatile memory may contain forensic evidence.

## 6. Communication

External communication is the responsibility of the communications team, never
the engineering responder. Do not post incident details to public channels.

## 7. Post-incident review

Within ten (10) business days of resolution, hold a blameless review. Document
root cause, timeline, and corrective actions in the incident wiki.
