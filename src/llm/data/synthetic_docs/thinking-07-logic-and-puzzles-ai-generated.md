# Logic and Puzzles: Reasoning from Clues

*Chapter 7 of Thinking It Through*

Logic is the discipline of drawing conclusions that must be true if the starting facts are true. It is not only for philosophers or puzzle fans. Every time you work out who is responsible for a fault, read the small print in a contract, follow instructions with "if" and "unless", or spot a flaw in an argument, you are using logic. This chapter builds the basic tools: statements and their negations, "if-then" reasoning, common valid and invalid patterns, and systematic methods for puzzles with many clues, including tables, elimination and case analysis.

The aim is practical. You will learn to avoid typical traps, such as confusing "if A then B" with "if B then A", and you will learn a method that solves most clue-based puzzles reliably.

## Statements, truth and negation

A **statement** is a sentence that is either true or false: "The shop is open," "17 is a prime number," "It rained on Tuesday." Questions and commands are not statements.

The **negation** of a statement says the opposite. The negation of "The shop is open" is "The shop is not open." Negating more complex statements takes care.

- The negation of "All the lights are on" is **not** "All the lights are off". It is "At least one light is off." (Some might be on.)
- The negation of "Some students passed" is "No student passed."
- The negation of "Every ticket was sold" is "Some ticket was not sold."
- The negation of "A and B" is "not A, or not B (or both)". The negation of "I will go and she will go" is "Either I will not go or she will not go."
- The negation of "A or B" is "not A and not B". The negation of "It is Monday or Tuesday" is "It is neither Monday nor Tuesday."

These last two are known as **De Morgan's laws**, after Augustus De Morgan, a nineteenth-century logician.

### "Or" can be inclusive or exclusive

In logic, "A or B" normally means "A, or B, or both" (inclusive). In ordinary talk, "soup or salad" often means one or the other but not both (exclusive). When the difference matters, say "A or B, but not both" or "A or B or both."

## "If... then": conditionals

A **conditional** statement has the form "If P, then Q." P is the **condition** (hypothesis) and Q is the **consequence**. "If it rains, the match is cancelled."

The conditional says only this: whenever P is true, Q is true. It says nothing about what happens when P is false. If it does not rain, the match may or may not be cancelled for some other reason. The statement is violated only in the case where P is true and Q is false (it rains and the match is not cancelled).

### The four related statements

Starting from "If P then Q":

| Statement | Form | Example | Equivalent to the original? |
|---|---|---|---|
| **Converse** | If Q then P | If the match is cancelled, it rained | **No** |
| **Inverse** | If not P then not Q | If it did not rain, the match was not cancelled | **No** |
| **Contrapositive** | If not Q then not P | If the match was not cancelled, it did not rain | **Yes** |

The **contrapositive** always has the same truth value as the original. The **converse** and **inverse** do not. Confusing a statement with its converse is one of the most common errors in everyday reasoning. "All dogs are mammals" does not mean "all mammals are dogs". "If you have the flu you have a fever" does not mean "if you have a fever you have the flu".

### Two valid forms and two common errors

**Valid: modus ponens** (affirming the condition). If P then Q. P is true. Therefore Q. "If the alarm sounds, we evacuate. The alarm sounds. So we evacuate."

**Valid: modus tollens** (denying the consequence). If P then Q. Q is false. Therefore P is false. "If the alarm sounds, we evacuate. We did not evacuate. So the alarm did not sound."

**Invalid: affirming the consequent.** If P then Q. Q is true. Therefore P. "If it rained, the grass is wet. The grass is wet. So it rained." The sprinkler could have done it.

**Invalid: denying the antecedent.** If P then Q. P is false. Therefore Q is false. "If you study, you will pass. You did not study. So you will not pass." You might still pass.

### "Only if", "unless" and "if and only if"

- "P **only if** Q" means "if P then Q". "You can vote only if you are registered" means: if you vote, you are registered. It does not mean registration is enough.
- "P **if** Q" means "if Q then P".
- "P **if and only if** Q" means both directions: P and Q are true together or false together. "A triangle is equilateral if and only if all three sides are equal."
- "P **unless** Q" usually means "if not Q, then P". "I will go for a walk unless it rains" means: if it does not rain, I will walk. (It does not tell you what you will do if it rains.)
- "Necessary" and "sufficient": Q is **necessary** for P if P cannot happen without Q (if P then Q). Q is **sufficient** for P if Q guarantees P (if Q then P). Oxygen is necessary for fire, but not sufficient. A spark in a gas-filled room may be sufficient but is not necessary, because other ignition sources exist.

## Quantifiers: all, some and none

- "**All** A are B": every A is a B. Counter-example needed to refute: one A that is not B.
- "**Some** A are B": at least one A is a B. To refute, show that none are.
- "**No** A are B": nothing is both. To refute, find one A that is B.

Note that "all A are B" does **not** imply "all B are A" (all cats are animals, not all animals are cats), and "some A are B" in logic does not imply "some A are not B" (though in everyday speech people often infer it).

**Venn diagrams** help. Draw circles for sets and shade or mark regions. If all A are B, circle A sits inside circle B.

### Syllogisms

A classic argument has two premises and a conclusion.

- All birds have feathers. A penguin is a bird. So a penguin has feathers. (Valid.)
- All doctors are graduates. Maya is a graduate. So Maya is a doctor. (**Invalid**: graduates need not be doctors.)
- No reptiles are warm-blooded. All snakes are reptiles. So no snakes are warm-blooded. (Valid.)

A valid argument is one where, if the premises are true, the conclusion must be true. **Validity is about form, not truth.** An argument can be valid with false premises ("All fish can fly. Sam is a fish. So Sam can fly"), and an argument can have a true conclusion and still be invalid. An argument is **sound** if it is valid and its premises are true.

## Method for clue puzzles: the grid

Many puzzles give a set of items and a list of clues, and ask you to work out which goes with which. The reliable method is a **grid** (a table of possibilities), where you mark each combination as "yes" or "no" and use the clues to eliminate until only one possibility remains.

### Example 1: Three pets

*Anna, Ben and Chloe each own one pet: a cat, a dog and a fish. Anna is allergic to fur. Ben's pet has four legs. Who owns which?*

Make a grid.

| | Cat | Dog | Fish |
|---|---|---|---|
| Anna | ? | ? | ? |
| Ben | ? | ? | ? |
| Chloe | ? | ? | ? |

Clue 1: Anna is allergic to fur, so she owns neither the cat nor the dog. Mark "no" in both. So Anna owns the fish.

Clue 2: Ben's pet has four legs, so it is the cat or the dog, not the fish (and the fish is Anna's anyway). Chloe has the remaining pet. This leaves two options, cat or dog, for Ben and Chloe. The clues given do not decide between them. The puzzle is **underdetermined**: Ben could have the cat and Chloe the dog, or the reverse. This is an important lesson: **if the clues do not determine a unique answer, say so.** A puzzle (or a real-life situation) may not contain enough information. To finish, you would need another clue, such as "Chloe does not like cats", which would give Ben the cat and Chloe the dog.

### Example 2: A four-person puzzle

*Four colleagues, Dev, Eli, Fay and Gus, sit in four consecutive seats in a row (seats 1 to 4, left to right). Dev is not in seat 1 or 4. Eli sits somewhere to the left of Fay. Gus sits next to Dev. Fay is not next to Dev.*

Reason step by step.

- Dev is in seat 2 or 3.
- Gus is next to Dev.
- Fay is not next to Dev.
- Eli is to the left of Fay.

**Case 1: Dev in seat 2.** Neighbours are seats 1 and 3. Gus is in seat 1 or 3. Fay is not next to Dev, so Fay is not in seat 1 or 3. So Fay is in seat 4. Eli must be left of Fay: that is automatically true for any seat 1 to 3. The remaining people are Eli and Gus in seats 1 and 3, with Gus next to Dev (either seat is next to seat 2). So two arrangements: Gus 1, Dev 2, Eli 3, Fay 4; or Eli 1, Dev 2, Gus 3, Fay 4.

**Case 2: Dev in seat 3.** Neighbours are 2 and 4. Fay is not in 2 or 4, so Fay is in seat 1. But Eli must be to the left of Fay, and nothing is left of seat 1. Contradiction. So Case 2 is impossible.

So Dev is in seat 2 and Fay in seat 4, with Gus and Eli in seats 1 and 3 in either order. Again two solutions. A further clue would be needed to settle it.

*Check:* in the arrangement Gus, Dev, Eli, Fay, Dev is in seat 2 (not 1 or 4). Eli (seat 3) is left of Fay (seat 4). Gus (seat 1) is next to Dev (seat 2). Fay (seat 4) is not next to Dev (seat 2). All clues are met.

### A general method for such puzzles

1. **List the items** and what must be matched or ordered.
2. **Draw a grid or diagram.**
3. **Mark the direct facts** first ("X is Y", "X is not Y").
4. **Eliminate**: when an item is assigned, remove other possibilities for the same row and column.
5. **Look for forced moves**: a row or column with only one remaining option.
6. **Use case analysis** when stuck: pick a possibility, follow its consequences, and see if it leads to a contradiction.
7. **Check the final answer** against every original clue, not just the last few.

## Knights and knaves, and reasoning about statements

A well-known type of puzzle, popularised by the logician Raymond Smullyan, concerns people who always tell the truth (knights) or always lie (knaves).

### Example 3

*You meet two people, A and B. A says: "We are both knaves." What are A and B?*

Suppose A is a knight (truth-teller). Then the statement "we are both knaves" would be true, making A a knave. Contradiction. So A is a knave. Then A's statement is false, so it is not the case that both are knaves. Since A is a knave, B must not be a knave, so B is a knight. **A is a knave and B is a knight.**

*Check:* A (a knave) lies when saying "we are both knaves". Indeed it is false, because B is a knight. Consistent.

### Example 4: One question

*A fork in the road: one path leads to the village, the other to a swamp. A guard who is either a knight or a knave stands there. You may ask one yes/no question. What do you ask?*

Ask: "If I asked you whether the left path leads to the village, would you say yes?" Both a knight and a knave will answer truthfully about the real situation. A knight answers truthfully: yes if the left path goes to the village. A knave, asked about what he would say, lies about his lie, which gives the correct answer. So "yes" means the left path leads to the village in either case. (This is the trick of the double negation: lying about a lie produces the truth.)

## Truth tables and combining conditions

A **truth table** lists every combination of truth values and the outcome of a compound statement. For two statements P and Q:

| P | Q | P and Q | P or Q | If P then Q |
|---|---|---|---|---|
| T | T | T | T | T |
| T | F | F | T | F |
| F | T | F | T | T |
| F | F | F | F | T |

The surprising row is "If P then Q" when P is false: the statement is true (vacuously), because the promise was not tested. "If you win the lottery, I will give you half" is not broken if you do not win.

Truth tables are useful for checking complicated conditions, such as rules in software or policy. *A discount applies if the customer is a member, or if the order is over 100 euros and it is not a weekend.* Write it as: member OR (over 100 AND NOT weekend). Test cases: a non-member at 150 euros on a Saturday gets no discount; a member on Saturday gets it; a non-member at 150 on Tuesday gets it. Listing cases exposes ambiguity ("not a weekend" applies to the second condition only, as bracketed).

## Counter-examples and proof

To show that a universal claim ("all swans are white") is false, you need only **one counter-example** (a black swan). To show that it is true in every case you need a proof, not just many examples. Seeing 1,000 white swans does not prove that all swans are white.

*Claim: the sum of two odd numbers is odd.* Test: 3 plus 5 is 8 (even). One counter-example refutes the claim. In fact the sum of two odd numbers is always even.

*Claim: n squared plus n plus 41 is prime for every whole number n.* Test: n = 1 gives 43 (prime), n = 2 gives 47, n = 3 gives 53, and so on, through n = 39 (1,601, prime). But n = 40 gives 1,681, which equals 41 times 41. A pattern that holds for 40 cases fails at the 41st. Examples support a conjecture, but do not prove it.

## Proof by contradiction, and the "assume the opposite" move

Suppose you want to show something is true. Assume it is false and show that this leads to an impossibility. We used this in Example 3 (suppose A is a knight...). It is a powerful method for everyday reasoning too: *"Suppose the delivery driver did come at 2 pm, as he says. Then the doorbell camera would show him. It shows no one. So he did not come at 2 pm."*

## Reasoning with pigeons: the pigeonhole principle

If you put more than n items into n boxes, at least one box has more than one item. It is simple but yields surprising conclusions.

- In any group of 13 people, at least two were born in the same month (12 months, 13 people).
- If a drawer holds 10 black socks and 10 white socks in the dark, you need to pull out 3 socks to be sure of a matching pair (two colours, so the third sock must match one of the first two).
- If everyone in a town has between 0 and 500,000 hairs on their head, then any town with more than 500,001 people must contain two people with exactly the same number of hairs. The principle only works when you count the "boxes" correctly, so always check how many there are.

## Scheduling and ordering puzzles

*Five tasks must be done in an order. The report must come before the presentation. Data entry must come before the report. The meeting must be before the data entry but after the survey. Where does each go?*

Write each rule as an arrow: Report, then Presentation. Data entry, then Report. Survey, then Meeting. Meeting, then Data entry. Chain them: Survey, then Meeting, then Data entry, then Report, then Presentation. A single chain gives a unique order.

When arrows branch (two tasks may come in either order) there are several valid orders. A systematic way to find a valid order is **topological sorting**: repeatedly choose a task with no unfinished prerequisites. This is how build systems and course planners work.

## Common reasoning traps

- **Affirming the consequent:** "If it's a fraud, they would ask for money. They asked for money. So it's a fraud." (Many legitimate organisations ask for money.)
- **Confusing necessary and sufficient conditions.**
- **Treating "not proven" as "false"**, or "no evidence" as "evidence of no".
- **False dichotomy:** assuming only two options.
- **Overlooking the "both" in "or".**
- **Generalising from examples** without checking for counter-examples.
- **Assuming a puzzle has a unique answer.**
- **Not checking the final answer against all clues.**

## A short problem set

1. Negate: "Every student passed the test."
2. "If it is a weekday, the library opens at 9." It is Saturday. Can you conclude anything about the opening time?
3. "All the apples in the basket are red." You find a green apple in the basket. What does that tell you?
4. Three boxes are labelled "Apples", "Oranges" and "Apples and Oranges". All labels are wrong. You may take one fruit from one box. Which box do you pick, and how do you work out the correct labels?
5. Someone ate the last slice of cake. Ana says "Ben ate it." Ben says "I did not eat it." Chloe says "Ana ate it." Exactly one of them is lying, and exactly one of them ate the cake. Who did?
6. In a group of 400 people, are two people certain to share a birthday?

### Answers

1. "At least one student did not pass the test."
2. Nothing. The statement says what happens on weekdays only. (Denying the antecedent is invalid.)
3. The claim "all the apples are red" is false. A single counter-example is enough.
4. Pick from the box labelled "Apples and Oranges". Since its label is wrong, it contains only apples or only oranges. Suppose you draw an apple: then that box is the "Apples" box. The box labelled "Oranges" cannot be oranges (wrong label), and it cannot be apples (taken), so it must be "Apples and Oranges". The box labelled "Apples" must then be "Oranges". If you draw an orange, swap the roles of apples and oranges.
5. Try each person in turn. If Ana ate it: Ana's statement ("Ben ate it") is false, Ben's ("I did not") is true, Chloe's ("Ana ate it") is true. That is exactly one liar, which fits. If Ben ate it: Ana is true, Ben is false, Chloe is false: two liars, which does not fit. If Chloe ate it: Ana is false, Ben is true, Chloe is false: two liars, which does not fit. So Ana ate the cake. (Trying each case in turn is the method of case analysis.)
6. Yes. There are at most 366 possible birthdays and 400 people, so by the pigeonhole principle at least two share one.

## Key ideas

- Negate carefully: "all are" becomes "at least one is not"; "A and B" becomes "not A or not B".
- The contrapositive of "if P then Q" is equivalent to it; the converse and inverse are not.
- Distinguish necessary from sufficient conditions, and valid from sound arguments.
- Solve clue puzzles with a grid, forced moves and case analysis, and check against all clues.
- One counter-example refutes a universal claim; many examples never prove it.
- If the clues are not enough, say that the answer is not determined.

## Practice

1. Write the converse, inverse and contrapositive of a rule you encounter at work, and test which are true.
2. Make a seating or scheduling puzzle with 4 people and 4 clues, and give it to a friend.
3. Find an argument in the news and check whether it affirms the consequent or confuses necessary and sufficient conditions.
