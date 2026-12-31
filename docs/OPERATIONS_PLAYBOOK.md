# Daily Penalty-Risk Alert Playbook

## Operating Rule

Calibrate probability thresholds only on the chronological validation set. Apply the selected threshold once to the chronological holdout set. Do not tune the final threshold on holdout shipments.

## Review Capacity

| Daily review capacity | Operational response |
| --- | --- |
| 5 shipments | Highest-priority exceptions: dispatch, route, and warehouse intervention for the most likely delays. |
| 8 shipments | Expand intervention to high-priority and storm-exposed shipments. |
| 10 shipments | Use when operations can review roughly 21% of a typical 45-shipment day. |
| 12-15 shipments | Broader intervention mode for higher recall with lower precision. |

## SHAP Intervention Triggers

Prioritize shipments with strong positive SHAP pressure from:

1. Warehouse utilization and utilization-weather interactions.
2. Route risk and route-weather interactions.
3. Storm warnings.
4. Supplier previous-delay count.

## Daily Workflow

1. Generate pre-dispatch probabilities immediately before vehicle dispatch.
2. Rank shipments by probability and application of the selected review threshold.
3. Assign the top reviews to operations staff.
4. Record actions and outcomes without changing the model threshold mid-day.
5. Recompute capacity metrics during the scheduled validation cycle only.

## Safety and Monitoring

- Exclude post-outcome fields such as penalty cost, complaint flag, and satisfaction score.
- Preserve chronological validation and holdout boundaries.
- Investigate precision, recall, and alert volume if the data or intervention workflow drifts.
