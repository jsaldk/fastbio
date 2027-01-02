------------------------------ MODULE Window ------------------------------
EXTENDS Naturals
CONSTANTS Workers, Total, WindowSize, AtomicClaim
VARIABLES next, written, seen
vars == <<next, written, seen>>
\* Total is also the sentinel for a worker with no current observation.
Init == /\ next = 0 /\ written = 0
        /\ seen = [i \in 1..Workers |-> Total]
Observe(i) == /\ seen[i] = Total /\ next < Total
              /\ next < written + WindowSize
              /\ seen' = [seen EXCEPT ![i] = next]
              /\ UNCHANGED <<next, written>>
Claim(i) == /\ seen[i] # Total
            /\ next' = IF next < Total /\ (~AtomicClaim \/ seen[i] = next)
                       THEN next + 1 ELSE next
            /\ seen' = [seen EXCEPT ![i] = Total]
            /\ UNCHANGED written
\* Abstract worker completion. A writer may stall or retire an ordered prefix.
Retire == /\ written < next /\ written' = written + 1
          /\ UNCHANGED <<next, seen>>
Next == (\E i \in 1..Workers : Observe(i) \/ Claim(i)) \/ Retire
        \/ (written = Total /\ UNCHANGED vars)
Bounded == /\ written <= next /\ next <= Total
           /\ next <= written + WindowSize
=============================================================================
