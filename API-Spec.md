# ADAPTS-HCT RL API specification

**December 22, 2026.** Sections 1–8 describe the flat interface. The new
`"skipped"` value in [§4.1](#41-field-dictionary) requires the updated API.
Wait for deployment confirmation before sending it. [Section 9](#upload-contract-review-draft)
is a draft dated-report format awaiting review and implementation.

## 1. Overview

The host registers dyads, uploads observations, requests randomized actions,
triggers weekly model updates, and pulls alarms. The API stores model state
and decision records. All paths below use `/api/v1`.

| Decision type | Cadence | Action 1 |
|---|---|---|
| `aya_message` | Twice daily, including Sunday | Send an AYA supportive message |
| `cp_message` | Daily, including Sunday | Send a CP supportive message |
| `dyad_game` | Monday, from study week 1 | Offer the weekly game |

Use `America/Detroit` for the study calendar. Send ISO-8601 timestamps with
UTC offsets; existing endpoints also accept naive timestamps as Detroit
local time. Dates use `YYYY-MM-DD`. There is no application-layer API key.

## 2. Endpoints

Every response contains `status` (equal to HTTP status), `title`, `message`,
`server_timestamp`, and a nonempty `rid`. Endpoint-specific fields remain
present on failure: echo known values and use `null` for unavailable outputs.
An `/action` replay returns the original saved `rid`.

| Status | Meaning |
|---|---|
| `200` | Read success or replay of a saved action |
| `201` | Registration, upload, or new action accepted |
| `202` | Model update accepted; completion is asynchronous |
| `400` | Invalid request; correct the field named in `message` |
| `404` / `405` | Unknown group or route / wrong method |
| `409` | Registration member mismatch; additional upload conflicts are proposed in section 9 |
| `500` / `503` | Internal failure / unavailable storage or service |

### 2.1 `POST /register_group`

| Request field | Type |
|---|---|
| `group_id` | Unique string |
| `member_list` | Participant identifier list, e.g. `[cp_id, aya_id]` |
| `consent_start_date` | Study/medication start date; any weekday |
| `consent_end_date` | Host-specified active-window end date |

Returns `201` with the four registered fields plus the common envelope.
Re-registration updates only the consent dates. Changing membership returns
`409 Member Mismatch`. `/add_group` is a deprecated alias.

### 2.2 `POST /action`

Upload before each action. The API reads the latest uploaded snapshot;
this request carries no context values.

| Request field | Type |
|---|---|
| `group_id` | Registered dyad string |
| `timestamp` | Decision timestamp |
| `decision_type` | One of the three types in section 1 |
| `decision_idx` | Integer counter, separate for each dyad and decision type |

Returns `201` with the request identifiers and:

| Response field | Meaning |
|---|---|
| `action` | 0 or 1 |
| `action_prob` | **Pr(action = 1)**, even when the chosen action is 0 |
| `warmup` | `true` whenever the API uses a reproducible 50/50 draw |
| `state` | Opaque state vector; `null` during scheduled warm-up or when no state can be built |
| `model_param` | Opaque parameter vector; `null` when the learner is bypassed |

The key `(group_id, decision_type, decision_idx)` identifies a decision.
Repeating it returns `200 Duplicate Decision` and the original action,
probability, `rid`, and audit fields, without a new random draw.

The partial week and first full week use 50/50 randomization. Cohort warm-up
continues until five dyads have completed week 1. Outside the consent window,
`/action` still saves a decision and monitoring flags the call.

If state, policy, or learner output is unavailable, the reachable API saves
an ordinary 50/50 fallback with `warmup = true`, `model_param = null`, and
`state` if available. If no decision can be saved, or the API is unreachable,
the host draws locally at 0.5 and logs it. Host-local draws do not enter API
model fits. See section 7 for update failures.

### 2.3 `POST /upload_data`

**Existing format.** Send `group_id`, `timestamp`, and a flat `data` object
containing every required field in [section 4.1](#41-field-dictionary).
There is no decision type or index on this request. Each accepted call appends
one snapshot and returns `201` with the common envelope only.

Missing values use `"miss"` or JSON `null` only where the dictionary permits.
Unknown fields, missing required fields, invalid types/ranges, or inconsistent
study indices return `400`. Validation is all-or-nothing; rejected bodies are
quarantined with their `rid` and never included verbatim in alarms or logs.

Existing uploads have no retry key: resending writes another snapshot.
The proposed replacement, including adherence corrections, is in section 9.

### 2.4 `POST /update`

Send `timestamp`. The host triggers the weekly update after the
[week-closing uploads](#week-closing-upload). Only uploads received before
the update starts are eligible; late arrivals wait for the next update.
Do not delay the scheduled update for a missing dyad.

Returns `202` with the common envelope only. Its `rid` identifies the update
request. Acceptance does not mean the fit succeeded. Monitoring reads
`model_update_requests` for completion or failure; there is no callback.
A synchronous `500`/`503` means the request could not be started and should
be retried.

### 2.5 `GET /monitor/alarms`

No body or query parameters. Returns `200` with `count` and `alarms` covering
the preceding 24 hours across all dyads and agents. Deduplicate overlapping
pulls by `event_id`. There is no paging or historical-window parameter.
`/monitor/events` is a deprecated alias.

| Alarm field | Meaning |
|---|---|
| `event_id` | Stable alarm identifier |
| `item_id` | Opaque monitoring-item identifier |
| `severity` | `red`, `yellow`, or `green` |
| `owner` | `host` or `rl` |
| `raised_at` | Offset-aware timestamp |
| `message` | Display text; do not parse |
| `detail` | Opaque diagnostic object without participant data; may be empty |

The host may branch on severity and owner; store/display other fields as
returned. Zero alarms (`count: 0`, `alarms: []`) is normal. On failure,
`count` and `alarms` are `null`; retry the pull. Alarm definitions and thresholds
are in [Monitoring-Spec.md](Monitoring-Spec.md).

## 3. Calling order and schedule

<a id="upload-schedule"></a>
Register once before the first decision. Thereafter:

| Day | Calls in order |
|---|---|
| Monday | Week-closing upload → `/update` → upload + REL action → upload + AYA AM action → upload + CP action → upload + AYA PM action |
| Tuesday–Sunday | Upload + AYA AM action → upload + CP action → upload + AYA PM action |

Each action follows that participant's selected window; the table gives
ordering, not a shared clock. There is no REL action in a partial week.

Study day 1 is `consent_start_date`. Week 1 starts on the first Monday on or
after that date; earlier days are week 0. The partial week and week 1 are
warm-up periods.

<a id="week-closing-upload"></a>
**Week closing:** for each dyad with a decision in the completed week, upload
after Sunday's outcomes are final and before `/update`. In the existing
format, use Monday-AM values: final previous-week outcomes and delivery
counts, with `current_game_on = "miss"`. Reset delivery counts before the
later Monday pre-REL upload. Missing closing uploads are monitored.

| Operation | Repository schedule, Detroit local |
|---|---|
| Week-closing upload | Monday 00:00–02:45 |
| `/update` | Monday 05:00 |
| Policy publication deadline | Monday 06:00 |
| Alarm pulls | Daily 05:50 and 17:50 |

These times retain the latest calendar changes on GitHub. Confirm the closing
upload target and host alarm-pull cadence with Pei-Yao before the refresh;
the prior live check observed six-hour pulls.

## 4. Existing upload fields

### 4.1 Field dictionary

All fields below are required except `aya_diary_physical`. All numbers must
be finite; JSON booleans are not numbers. `miss` below means `"miss"` or `null`.

| Field | Type/range | Value to upload |
|---|---|---|
| `day_in_study` | Integer ≥1 | Days since consent start + 1 |
| `week_in_study` | Integer ≥0 | Monday-aligned week; 0 before the first Monday |
| `slot` | `am` / `pm` | Snapshot slot |
| `aya_diary_mood` | Integer 1–5 or miss | Yesterday's evening mood diary, at both AM and PM uploads |
| `aya_diary_physical` | Integer 1–5 or miss; optional | Retired item, ignored by the current learner |
| `aya_app_engagement` | Integer 1–4 or miss | Engagement category below |
| `aya_app_burden` | Number ≥0 | AYA delivery dose trace below |
| `aya_missing_rate_7d` | Number [0,1] | Missed expected AYA check-ins / expected check-ins over the trailing seven days: two adherence reports and one diary per day |
| `previous_med_adherence` | `1`, `0`, `"skipped"`, or miss | For AM uploads use the previous PM window. For PM uploads use the same day's AM window. |
| `prompted_by_message` | Boolean | Successful AYA message delivery for that medication window; legacy convention requires false when adherence is missing |
| `aya_messages_delivered_week` | Integer ≥0 | Successful deliveries in the current week; final prior-week count at week closing |
| `cp_diary_mood` | Integer 1–5 or miss | Yesterday's CP mental-health diary, at both AM and PM uploads |
| `cp_app_engagement` | Integer 1–4 or miss | CP engagement category |
| `cp_app_burden` | Number ≥0 | CP delivery dose trace |
| `cp_missing_rate_7d` | Number [0,1] | Missed CP diaries / scheduled diaries in the preceding seven completed calendar days |
| `daily_diary_completed` | Boolean | Whether yesterday's CP diary was submitted |
| `cp_prompted_by_message` | Boolean | Latest CP delivery outcome: previous morning before CP action; current morning at PM upload |
| `cp_messages_delivered_week` | Integer ≥0 | CP analogue of the AYA delivery count |
| `relationship_quality_aya` | Number [1,5] or miss | Cached most recent AYA weekly relationship score |
| `relationship_quality_cp` | Number [1,5] or miss | Cached most recent CP weekly relationship score |
| `current_game_on` | 0, 1, or miss | Current Monday's REL action; miss before it is drawn and throughout week 0 |
| `prior_game_action` | 0, 1, or miss | Previous week's REL action, held throughout the current week; miss in weeks 0 and 1 |
| `aya_diary_summary` | Number [0,1] or miss | Mean completed mood response over the rolling seven-day window, transformed by `(mean - 1) / 4`; miss if none |
| `cp_diary_summary` | Number [0,1] or miss | CP analogue of the AYA summary |
| `weekly_survey_completed` | Boolean | Legacy combined flag: both weekly relationship scores present |
| `weekly_relationship_score` | Number ≥0 | Legacy equal-weight mean when both scores are present, otherwise 0; not the pilot learner's REL reward |

**Medication reports.** Send `1` for taken, `0` for reported missed, and
`"previous_med_adherence": "skipped"` for an explicit skip. Use `"miss"`
or `null` for no report. A skip counts as a submitted check-in for
`aya_missing_rate_7d`. Preserve the original response. For pre-pilot
scoring, both taken and skipped give AYA level 2 (normalized reward 1).
The same level enters the next AYA state and the REL prior-week mean.

The host assigns `day_in_study`, `week_in_study`, and `slot` to the scheduled
period; the API checks day/week consistency but does not derive these fields
from the upload timestamp. A late PM call after midnight can retain the
preceding day, and a CP call after noon can retain `slot = "am"`.

**Engagement:** separately for each role, use the three calendar days before
the decision date. Level 1=no opens; 2=no open yesterday but an open on either
earlier day; 3=open yesterday without a completed diary; 4=open yesterday
with a completed diary. A technical analytics gap is miss; the learner carries
forward the last observed category, defaulting to 1.

Ideas about better engagement 
- Time spent on the app
- Viewing historical content: (did we view past content)
  - Meme viewing
  - Message library (favorate a message)
- Game (but may not be good)

We will keep the current engagement design. Ziping will investigate these new indicators to see whether they are informative and make changes before the 60 dyads deployment. 

**Burden:** start at 0 and advance once per decision:
`b_next = gamma * b_current + delivered`, where `delivered` is 1 only for a
successful supportive-message delivery. `gamma` is 13/14 for AYA and 6/7 for
CP. Use the trace through the previous decision; the PM CP value has already
advanced through that morning's CP action and carries into the next morning.

For early-study missing rates, restrict denominators to scheduled opportunities
since participation began; use 0 if none were expected. Delivery counts include
actual sends and may exceed the scheduled maximum; retain excesses for
monitoring. A delivery flag requires both action 1 and successful delivery.

At the first upload, prior reports/diary summaries/game history are miss;
burdens, missing rates, and counts are 0; completion and delivery flags are
false. Participant non-response is encoded as level 0 internally. Technical
analytics gaps use the learner's carry-forward/default handling. Neither
physical health nor the legacy weekly composite enters the pilot learner.

## 5. Stored records

Internal schemas are maintained in [app/models.py](app/models.py), not repeated
here. The references below retain the section numbers used by monitoring docs.

| Reference | Records |
|---|---|
| 5.1 | `groups`: registration and consent window |
| 5.2 | `actions`: saved decision, probability, state, parameters, and random cursor |
| 5.3 | `data_uploads`: append-only uploads and receipt times |
| 5.4 | `study_data`: action/outcome pairing and derived reward |
| 5.5 | `model_parameters`: fitted local, pooled, and policy snapshots |
| 5.6 | `model_update_requests`: update `rid`, status, completion time, and errors |
| 5.7–5.9 | Legacy learner state and update reproducibility snapshots |
| 5.10–5.11 | Monitoring alarms and pull records; see [Monitoring-Spec.md](Monitoring-Spec.md) |

`rid` links responses to stored writes. Exports use `flask export-csv`.
Alarm and error records have no automatic deletion.

## 6. Reproducibility

Decisions use a fixed random-primitive buffer with a persisted cursor. Saved
inputs, settings, and fitted parameters support deterministic action/update
replay; restart restores the cursor. See
[tools/reproduce_run.py](tools/reproduce_run.py) for replay checks.

## 7. Failure handling

Retry failed registration, uploads, updates, and alarm pulls. Action retries
must reuse the original decision key; use the host-local 50/50 fallback when
no API decision can be obtained.

### 7.1 Weekly fit outcomes

| Weekly fit outcome | Result |
|---|---|
| Validation failure, crash, or timeout | No new policy published; retain the prior valid policy |
| Empty agent batch | Skip that agent's fit |
| One action cannot be paired or its reward fails | Defer or omit that action; process eligible observations |
| Ordinary publication after the weekly deadline | Keep the prior valid policy and retain the late fit for diagnosis |

An approved [pilot maintenance release](POLICY-REFRESH.md) can replace all
three policies together on any day after the weekly update. It takes effect
at publication. Retries of earlier decisions return the original results.

An agent without a valid policy uses the saved API 50/50 fallback. The host
resends missed `/update` calls; the API does not schedule them. Missing alarm
pulls are monitored; the alarm endpoint cannot recover records older than its
24-hour window, although stored history remains available in exports.

Existing flat uploads cannot correct old snapshots. Adherence corrections in
the proposed contract below remain unimplemented.

## 8. Open operational decisions

- Confirm reporting cutoffs, Monday update time, and alarm-pull cadence with
  Pei-Yao; see section 3.
- Decide whether a dyad without an individual posterior should keep the current
  50/50 fallback or use an available population prior. If no population fit
  exists, retain 50/50. Host tests should use the intended enrollment dates
  and complete weekly call sequence.
- Decide whether game-use analytics should be uploaded and, if so, for
  monitoring/analysis or learning. No game-activity field is currently defined.

<a id="upload-contract-review-draft"></a>
## 9. Draft upload contract for review

The proposed format groups current analytics and dated reports under `data`.
It is awaiting review and implementation. There are no `schema_version` or
`instrument_version` fields. Only adherence reports accept `revision`.
Fixed pilot questions and coding belong in the agreed spec. The mood-only
state, learner settings, and pilot `w_adh = 0` are retained.

### 9.1 Request

Keep `POST /api/v1/upload_data` and the common response envelope.

| Envelope field | Requirement |
|---|---|
| `group_id` | Registered dyad |
| `timestamp` | Host assembly time, including UTC offset |
| `data` | One or more sections below |
| `upload_id` | Proposed UUID retry key, still subject to review; if retained, reuse it for an identical request |

| Section in `data` | Contents |
|---|---|
| `analytics` | Complete snapshot before each action |
| `adherence_reports` | Reports keyed by medication date and AM/PM slot |
| `daily_diaries` | Reports keyed by role and diary date |
| `relationship_surveys` | Reports keyed by role and measured week's Monday date |
| `hospitalization` | Coverage and admission/discharge events |
| `message_deliveries` | Delivery outcomes linked to saved API actions |

Arrays can include several periods. Omitted sections or empty arrays mean no
new records; they do not clear history or establish non-response. Report-only
uploads may omit analytics. Every draft timestamp requires a UTC offset;
calendar dates use Detroit time. Receipt time is recorded separately.

### 9.2 Participant reports

All participant records contain `status`, `observed_at` (source time), and
`reporting_closes_at` (protocol deadline), plus:

| Section | Other fields |
|---|---|
| `adherence_reports` | `medication_date`, `slot`, positive integer `revision` starting at 1, `response` |
| `daily_diaries` | `role` (`aya`/`cp`), `diary_date`, `value` |
| `relationship_surveys` | `role`, `week_start` (Monday), `value` |

| Status | Response | Model-update treatment |
|---|---|---|
| `reported` | Usable value | Construct the reward |
| `pending` | `null` | Reporting opportunity remains open |
| `not_reported` | `null` | Final participant non-response; reward 0 |
| `system_missing` | `null` | Technical gap; flag and defer |

Missing uploads alone never establish non-response. For diaries and surveys,
availability observations may precede the first final record; once `reported`
or `not_reported` finalizes the period, that answer cannot change. Identical
retransmissions are accepted; conflicts are flagged and rejected. Revisions
are invalid outside adherence reports.

### 9.3 Analytics

When present, include all fields below. `as_of` must be no later than the
upload's `timestamp`.

| Fields | Definition |
|---|---|
| `as_of`, `decision_date`, `slot` | Source cutoff, upcoming decision date, and `am`/`pm`; morning CP/REL uploads use `am` |
| `aya_app_engagement`, `cp_app_engagement` | Categories 1–4 using section 4.1 |
| `aya_app_burden`, `cp_app_burden` | Section 4.1 dose traces, bounded by 14 and 7 respectively |
| `cp_missing_rate_7d` | Final participant non-responses / scheduled diaries over the preceding seven completed days, restricted to participation; 0 if none expected |
| `diary_summary_week_start` | Monday of the previous completed calendar week |
| `aya_diary_summary`, `cp_diary_summary` | Each role's completed-diary mean for that week, transformed by `(mean - 1) / 4`; 0 if none completed |
| `delivery_count_week_start` | Monday of the week counted below |
| `aya_messages_delivered_week`, `cp_messages_delivered_week` | Non-negative actual delivery counts for that week through `as_of` |

Technical gaps in engagement, burden, rates, or summaries use `null` and the
locked learner's carry-forward/default handling, recorded in the action audit.
Counts remain non-null and are not clipped. Diary summaries change from the
existing rolling window to the specified completed Monday–Sunday week.

### 9.4 Adherence corrections

`response` is `taken`, `missed`, `skipped`, `paused`, or `null` for a
non-reported status. For an explicit skip, send `"status": "reported"`
and `"response": "skipped"`. Preserve every accepted revision. Each fit selects the
highest eligible revision received before its cutoff; an older arrival cannot
replace a newer one. Conflicting reuse of a revision is rejected. Reporting,
late-entry, and correction windows remain open decisions.

### 9.5 Hospitalization and delivery events

`hospitalization` contains `status` (`known`/`unknown`), `coverage_start`,
`coverage_end`, and `events`. Each event has `episode_id`, `event`
(`admitted`/`discharged`), `effective_at`, and `recorded_at`. Admission and
discharge are separate immutable events, without revisions. Discharge follows
admission; unmatched events remain unresolved. An admission without discharge
stays open through the last known coverage cutoff.

`known` asserts all relevant events in the coverage interval were supplied in
this or earlier uploads; `unknown` makes no assertion of non-hospitalization.
An empty array does not erase an existing admission. Use hospitalization for
training eligibility, retain raw records and exclusion reasons, and keep
eligible data outside exclusions.

**Proposed boundary rule, awaiting review:** admission-inclusive,
discharge-exclusive intervals; exclude overlapping AYA/CP days and REL weeks,
and omit Bellman transitions crossing excluded intervals. Date-only reports
and unknown coverage also need an agreed policy.

Each `message_deliveries` record has `delivery_id`, `action_rid`, `status`
(`delivered`/`failed`/`not_sent`/`unknown`), and `delivered_at` (timestamp on
success, otherwise `null`). No revisions. Identical records can be resent;
conflicts are rejected. New attempts/evidence get new IDs. One physical
send must not be counted twice; unknown status is a monitoring gap. Stable
attempt references and host-fallback delivery references remain to be agreed.

### 9.6 Pilot rewards

Diary values are integers 1–5; relationship values are respondent scores or
agreed item means in [1,5]. Use the specified diary date or survey week,
not a cached response from another period.

| Agent | Native reward |
|---|---|
| AYA | Taken or skipped = 2, reported missed = 1, final non-response = 0. Scoring for paused remains open. |
| CP | Reported mental-health value; final non-response=0 |
| REL | Both respond: `(q_aya + 2*q_cp) / 3`; one responds: that role's score; neither responds: 0 |

A pending/technical gap is unresolved. Finalize REL only when both roles'
final statuses are known. Although `w_adh = 0`, adherence reports still supply
the REL state's prior-week mean AYA reward. Scaling remains inside the learner.

### 9.7 Validation and retries

Accept a batch atomically; invalid data return `400`, unknown dyads `404`,
and conflicting fixed answers/events/revisions `409`. Preserve rejected bodies
in restricted storage, not ordinary logs or alarms. Resent records must not
duplicate training observations.

If `upload_id` is retained, return `201` for a new upload, `200` for an
identical retry, and `409` for conflicting reuse. Compare parsed JSON; object
key order is irrelevant. Each upload call receives a nonempty `rid` and the
common envelope only. Retry failures with the same request and ID.

### 9.8 Action and update inputs

Construct action states from analytics and dated reports actually available
then; report-only backfills do not replace current analytics. Derive study
indices and game indicators from registration and saved actions. Save the
selected sources and state with each decision.

At week closing, send final reports including explicit non-responses, final
delivery counts, and hospitalization coverage. Use only records received before
the update starts. Later eligible adherence corrections or hospitalization
events affect subsequent fits; recorded decision states and earlier fit/policy
history remain reproducible.

### 9.9 Fields replaced

Omit physical health, `aya_missing_rate_7d`, combined weekly completion and
relationship composites, and legacy delivery flags. Dated reports replace the
latest-value adherence/diary/relationship fields; the API derives game and
study indices. Weekly delivery counts remain for monitoring.

### 9.10 Host transition

Agree on a coordinated payload cutover and dry run with Pei-Yao. Select one
format for a dyad at cutover rather than inferring it from missing keys.
Existing history must remain interpretable. Implementation and storage changes
follow review; the current endpoint does not accept this draft payload.

### 9.11 Complete example upload call

Illustrative Wednesday PM upload for a dyad enrolled November 16. IDs and
reporting deadlines are examples; `upload_id` is still proposed. Replace the
host and IDs before a future integration test.

```bash
curl --request POST \
  'https://YOUR_RL_API_HOST/api/v1/upload_data' \
  --header 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "upload_id": "b823bdfa-84e6-4650-b5df-7d97134b6e23",
  "group_id": "dyad_007",
  "timestamp": "2026-12-02T17:25:00-05:00",
  "data": {
    "analytics": {
      "as_of": "2026-12-02T17:25:00-05:00",
      "decision_date": "2026-12-02",
      "slot": "pm",
      "aya_app_engagement": 4,
      "cp_app_engagement": 3,
      "aya_app_burden": 6.0,
      "cp_app_burden": 4.0,
      "cp_missing_rate_7d": 0.2857142857142857,
      "diary_summary_week_start": "2026-11-23",
      "aya_diary_summary": 0.65,
      "cp_diary_summary": 0.50,
      "delivery_count_week_start": "2026-11-30",
      "aya_messages_delivered_week": 5,
      "cp_messages_delivered_week": 3
    },
    "adherence_reports": [
      {
        "medication_date": "2026-12-02",
        "slot": "am",
        "revision": 1,
        "status": "reported",
        "response": "skipped",
        "observed_at": "2026-12-02T09:10:00-05:00",
        "reporting_closes_at": "2026-12-02T23:59:59-05:00"
      }
    ],
    "daily_diaries": [
      {
        "role": "aya",
        "diary_date": "2026-12-01",
        "status": "reported",
        "value": 4,
        "observed_at": "2026-12-01T19:10:00-05:00",
        "reporting_closes_at": "2026-12-01T23:59:59-05:00"
      },
      {
        "role": "cp",
        "diary_date": "2026-12-01",
        "status": "not_reported",
        "value": null,
        "observed_at": "2026-12-02T00:00:00-05:00",
        "reporting_closes_at": "2026-12-01T23:59:59-05:00"
      }
    ],
    "relationship_surveys": [
      {
        "role": "aya",
        "week_start": "2026-11-23",
        "status": "reported",
        "value": 4,
        "observed_at": "2026-11-29T19:15:00-05:00",
        "reporting_closes_at": "2026-11-29T23:59:59-05:00"
      },
      {
        "role": "cp",
        "week_start": "2026-11-23",
        "status": "reported",
        "value": 3,
        "observed_at": "2026-11-29T20:05:00-05:00",
        "reporting_closes_at": "2026-11-29T23:59:59-05:00"
      }
    ],
    "hospitalization": {
      "status": "known",
      "coverage_start": "2026-11-16T00:00:00-05:00",
      "coverage_end": "2026-12-02T17:25:00-05:00",
      "events": [
        {
          "episode_id": "hospitalization_001",
          "event": "admitted",
          "effective_at": "2026-11-20T14:20:00-05:00",
          "recorded_at": "2026-11-20T15:00:00-05:00"
        },
        {
          "episode_id": "hospitalization_001",
          "event": "discharged",
          "effective_at": "2026-11-21T11:00:00-05:00",
          "recorded_at": "2026-11-21T11:30:00-05:00"
        }
      ]
    },
    "message_deliveries": [
      {
        "delivery_id": "delivery_aya_20261202_am",
        "action_rid": "a1b2c3d4",
        "status": "delivered",
        "delivered_at": "2026-12-02T07:30:00-05:00"
      },
      {
        "delivery_id": "delivery_cp_20261202_am",
        "action_rid": "e5f6a7b8",
        "status": "delivered",
        "delivered_at": "2026-12-02T09:00:00-05:00"
      }
    ]
  }
}
JSON
```

<a id="upload-draft-review-decisions"></a>
### 9.12 Decisions awaiting review

| Item | Decision needed |
|---|---|
| Retry key | Retain `upload_id`, or use report identities and request audit |
| Medication | Remaining host answer codes, paused handling, reporting, late-entry and correction windows |
| Measures | Fixed questions, anchors, coding, and administration schedule |
| Hospitalization | Timestamp availability, exclusion boundaries, date-only data, and unknown-coverage treatment |
| Delivery | References distinguishing retries, duplicate sends, repeated evidence, and host-local fallbacks |
| Schedule and cutover | Reporting deadline, closing upload, Monday update, alarm pulls, and host dry run |
