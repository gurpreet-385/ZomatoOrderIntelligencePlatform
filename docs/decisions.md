# Decision records

|Context|Decision|Consequence|
|---|---|---|
|Training counts influence predictions|Load complete pipelines|Restaurant reference data must travel with the service|
|Misses cost eight times a false alarm|Use training out-of-fold minimum cost|Support handles many false alerts|
|Policy answers can be wrong|Return source IDs and refuse weak matches|Some valid questions need escalation|

## Risk register

|Risk|Owner|Response|
|---|---|---|
|Wrong refund policy|Support lead|Check acceptance and preparation stage manually|
|City disparities|Operations lead|Review contact rates and false positives weekly|
|Distance shift|ML engineer|Investigate units and monitor labelled errors|
|Prompt manipulation|Security reviewer|Review bypass examples before releasing new prompts|
