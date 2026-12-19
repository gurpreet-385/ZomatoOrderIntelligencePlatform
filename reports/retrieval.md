## Retrieval

Cosine count 18, refund RF filter ['ZPOL-RF-01', 'ZPOL-RF-02', 'ZPOL-RF-03']. Text and indexed maxima [130, 142] characters. All fit one 300-character chunk, preserving conditions with entitlements.

| Question | Dense | BM25 | RRF | Cross |
| --- | --- | --- | --- | --- |
| I never received the paneer roll I paid for, can I get compensated? | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | 1 | 3 | 1 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | 5 | miss | 9 | 6 |
| UPI debited my bank but there is no order in the app | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | 1 | 2 | 1 | 1 |
| I want all my personal data erased | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | 1 | miss | 7 | 1 |
| I am allergic to peanuts, can the kitchen be told? | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | 1 | 1 | 1 | 1 |

| Method | Hit@3 | MRR |
| --- | --- | --- |
| Dense | 0.8125 | 0.8104166666666667 |
| BM25 | 0.75 | 0.6223958333333333 |
| RRF | 0.875 | 0.7762896825396826 |
| Cross | 0.875 | 0.8619791666666667 |

| Threshold | Answered | Refused | Combined |
| --- | --- | --- | --- |
| 0.25 | 1.0 | 0.75 | 0.9166666666666666 |
| 0.3 | 1.0 | 0.75 | 0.9166666666666666 |
| 0.35 | 0.8125 | 0.75 | 0.7916666666666666 |
| 0.4 | 0.75 | 0.875 | 0.7916666666666666 |
| 0.45 | 0.6875 | 1.0 | 0.7916666666666666 |
| 0.5 | 0.375 | 1.0 | 0.5833333333333334 |

Use Cross by Hit@3 then MRR and cutoff 0.25. A stricter cutoff loses valid questions. A loose one risks irrelevant advice.
