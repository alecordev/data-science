# Procedures and Algorithms: Thinking in Steps

*Chapter 13 of Thinking It Through*

An **algorithm** is a precise sequence of steps that solves a problem. The word sounds technical, but you use algorithms all the time: a recipe, directions to a friend's house, the way you sort a hand of cards, the routine you follow to check a document before sending it. Thinking algorithmically means breaking a task into clear steps, deciding what to do in each case, repeating where needed, and knowing when to stop. It is also the way computers solve problems, which is why a little of this thinking makes it easier to understand what software does, to automate boring work and to design better processes.

This chapter introduces the building blocks of algorithms (sequence, choice, repetition), shows how to write and test a procedure, explains how to compare procedures by how much work they take, describes common patterns (searching, sorting, counting, accumulating), and gives short code examples in Python for those who want to see them. You do not need to read code to follow the ideas. The prose and tables carry the meaning.

## The three building blocks

Every procedure is built from three kinds of step.

1. **Sequence:** do this, then this, then this.
2. **Selection (choice):** if a condition holds, do one thing, otherwise another.
3. **Repetition (loops):** repeat steps while a condition holds, or a set number of times.

### Example 1: Making tea

1. Fill the kettle and switch it on.
2. Put a tea bag in a cup.
3. **When** the water boils, pour it into the cup. (A repetition: keep waiting until boiling.)
4. Wait 3 minutes.
5. Remove the tea bag.
6. **If** you take milk, add milk. **Otherwise**, skip.
7. **If** you take sugar, add sugar.

It contains a sequence (1, 2, 4, 5), a wait-until loop (3) and two choices (6, 7). Even this small recipe shows what a careful procedure must do: state the order, specify conditions, and say when to move on.

## Writing a good procedure

A procedure that works for you may fail for someone else, because you fill in gaps unconsciously. To write one that others can follow:

- **Start with the goal and the inputs.** What does this produce? What do I need to begin?
- **Use short, numbered steps,** each with one action.
- **Make decisions explicit.** "If the total is over 100 euros, get a manager's approval."
- **Define the loop's stopping condition.** "Repeat until all invoices are processed."
- **Specify the end state.** How do I know I am done?
- **Handle the unusual cases:** missing data, errors, empty inputs.
- **Test it on a real case,** or hand it to someone who has never done it.

### Example 2: Directions

*Directions to a friend's house, version 1:* "Go to the station and take the bus, then walk a bit." This fails. Which station, which bus, where to get off, how far to walk?

*Version 2:* "1. From Central Station, take bus 14 towards Hillside. 2. Get off at the stop called Mill Lane (the 8th stop, about 20 minutes). 3. Walk north along Mill Lane for about 300 metres, to the red-brick building with a green door, number 42. 4. If the green door is closed, ring the bell labelled 'Evans'. 5. If you get lost, call me on 555-0147."

The second version has clear steps, numbers, landmarks, a stop condition, and a fallback. Notice the usefulness of a "what if it goes wrong" step.

## Tracing: running a procedure by hand

To check a procedure, **trace** it: follow the steps with a concrete example and write down the state after each step. This is how you find mistakes before they matter.

### Example 3: Finding the largest number

*Procedure: look at a list of numbers. Remember the first one as "biggest so far". For each remaining number, if it is bigger than the biggest so far, make it the new biggest. At the end, the biggest so far is the answer.*

Trace on the list 7, 3, 9, 4, 9, 2:

| Step | Number examined | Biggest so far |
|---|---|---|
| Start | 7 (first) | 7 |
| 1 | 3 | 7 (3 is not bigger) |
| 2 | 9 | 9 (9 > 7) |
| 3 | 4 | 9 |
| 4 | 9 | 9 (equal, not bigger) |
| 5 | 2 | 9 |

Answer: 9. What if the list is empty? The procedure has no "first" number, so it fails. A good procedure says what to do in that case ("report that there is no answer"). What if two numbers tie? It does not matter for the largest value, but if you need to know the position, you must decide whether to return the first or last tie. Tracing with awkward cases (empty, one item, ties, negative numbers) is how you find these gaps.

## Common patterns

### Counting and accumulating

Keep a running total. Start at zero. For each item, add to the total.

*Example 4.* Total a shopping basket: start with 0. Add each price. At the end, the total is the sum. The same pattern counts items (add 1 each time), tracks a maximum, or builds a list. Starting values matter: a running total starts at 0, a running product starts at 1.

### Searching

To find an item in a list, you can check each in turn (a **linear search**). On average, you inspect half the list; in the worst case, all of it.

If the list is **sorted**, you can do better with a **binary search**: look at the middle item. If it is the target, you are done. If the target is smaller, discard the upper half. Otherwise discard the lower half. Repeat on the remaining half.

*Example 5: guessing a number.* I am thinking of a number from 1 to 100. You guess 50. I say "higher". You guess 75, "lower". You guess 62, "higher". 68, "lower". 65, "higher". 66, "that's it." Each guess halves the remaining range, so at most 7 guesses are needed for 100 possibilities (2 to the 7th is 128). For a million possibilities, at most 20 guesses (2 to the 20th is 1,048,576). That is the power of halving.

You use this in daily life: looking up a name in a printed phone book or dictionary (open in the middle, decide which half), and finding the page in a book.

### Sorting

Putting items in order is one of the most studied problems. Some approaches:

- **Selection sort:** find the smallest item, put it first, then find the smallest of the rest, and so on.
- **Insertion sort:** pick up items one at a time and insert each into its right place among those already sorted. It is how many people sort a hand of cards.
- **Merge sort:** split the list in half, sort each half separately, then merge the two sorted halves. Merging is easy: compare the front items of both halves, take the smaller, and repeat.

For a small hand of cards, any method works. For thousands of items, the method matters. Selection and insertion sort take work roughly proportional to n squared (if n is the number of items): sorting 1,000 items takes about a million basic steps, and 10,000 items about a hundred million. Merge sort takes roughly n times log n: for 1,000 items about 10,000 steps, and for 10,000 items about 130,000. That is a huge difference, which is why computers use methods like merge sort or quicksort for large data.

### Filtering and grouping

*Keep only the items that meet a condition* ("all invoices over 500 euros"). *Group by a feature* ("total sales by region"). These are the basis of most spreadsheet and database work. A pivot table is an algorithm for grouping and summarising.

### Divide and conquer

Split the problem into smaller copies of itself, solve each, and combine the answers. Merge sort does this. So does counting people in a large hall by having each section count their own and then adding up the section totals.

### Recursion

A procedure that uses itself on a smaller version of the problem. *To find out how many people are in a line: if you are at the front, answer 1. Otherwise, ask the person in front of you how many are ahead of them, add 1, and tell the person behind.* Each person passes the question along until it reaches the front. Recursion needs a **base case** (the front of the line) so that it stops.

### Greedy methods

At each step, pick the best-looking option right now. *Making change:* to give 87 cents with coins of 50, 20, 10, 5, 2 and 1, always take the largest coin that fits: 50, then 20 (remaining 17), then 10 (7), then 5 (2), then 2 (0). Total 5 coins. For standard coin systems the greedy method gives the fewest coins. For some unusual systems it does not: with coins 1, 3 and 4, making 6 with greedy picks 4 plus 1 plus 1 (3 coins), but 3 plus 3 (2 coins) is better. Greedy methods are simple and often good, but you should check whether they are guaranteed to give the best answer.

### Trial and elimination

For puzzles, systematically try possibilities and cross off those that fail (Chapter 7). A computer can do this quickly. A person can do it for small cases.

## How much work does a procedure take?

For a task with n items, how does the work grow as n grows? This is the idea of **efficiency**, described informally as "how well it scales".

| Growth | Example | Doubling the input makes the work... |
|---|---|---|
| Constant | Look up the first item | the same |
| Logarithmic | Binary search in a sorted list | one step more |
| Linear | Read every item once | double |
| n log n | Merge sort | a little over double |
| Quadratic | Compare every pair of items | four times as large |
| Exponential | Try all combinations of yes/no choices | squared (or far worse) |

*Example 6: handshakes.* If everyone in a room shakes hands with everyone else once, the number of handshakes for n people is n times (n minus 1) divided by 2. For 10 people: 45. For 20 people: 190. For 100 people: 4,950. Doubling the group from 10 to 20 more than quadruples the handshakes. This is a quadratic growth. It is also why communication in large teams gets harder: with n people there are about n squared over 2 channels.

*Example 7: exponential growth.* Each additional yes/no option doubles the number of combinations. 10 options give 1,024 combinations. 20 options give over a million. 30 give over a billion. A procedure that tries all combinations is feasible for small n and hopeless for large n.

When you design a process, ask whether it will cope as the volume grows. A manual check that takes 5 minutes for 10 items takes 8 hours for 1,000. If you expect to grow, look for a procedure that scales better, or automate it.

## Checklists: algorithms for people

Pilots and surgeons use checklists, which are simple procedures that reduce errors in situations where mistakes are costly. The surgeon and writer Atul Gawande popularised the idea in *The Checklist Manifesto*, describing studies in which a short surgical safety checklist was associated with fewer complications and deaths across hospitals in several countries. The checklist works because it offloads memory, prevents skipping steps under pressure, and forces a pause.

Good checklists:

- **Are short** (5 to 9 items), focused on the steps that are most often missed and most critical.
- **Use plain, specific wording** ("Confirm the patient's name and procedure", not "Ensure compliance").
- **Fit the workflow,** at natural pause points.
- **Are tested and refined** in real use.
- **Distinguish "read and do" from "do and confirm".**

*Example 8: a pre-travel checklist.* 1. Passport and tickets. 2. Phone, charger, adapter. 3. Keys and wallet. 4. Medication. 5. Water and gas off, windows locked. 6. Tell a neighbour or friend. It looks trivial, and it prevents the very mistakes that are easy to make when rushing.

## Decision tables and flowcharts

For procedures with many conditions, show the logic visually.

### A flowchart

Boxes for actions, diamonds for yes/no decisions, and arrows between them. A flowchart of "Should I water the plant?": *Is the soil dry 2 cm down? If yes, water. If no, wait a day.* It makes the logic visible and easy to check.

### A decision table

List conditions and the resulting action for every combination.

*Example 9: late-fee rules.* A library charges fees as follows: an item that is 1 to 7 days late costs 0.20 euros per day. 8 to 14 days late costs 0.40 euros per day. More than 14 days costs 0.40 euros per day plus a 5-euro admin charge. Members with a premium card pay half. What is the fee for a premium member whose item is 10 days late?

Rate for 10 days: 0.40 euros per day. 10 times 0.40 is 4.00. Premium halves it: 2.00 euros.

(An important question: is the rate applied to all days, or only to the days in each band? The rules as written apply the daily rate for the band the item falls in, to all days. A procedure must state this explicitly.)

Decision tables are excellent for checking whether all cases are covered and no cases conflict.

## Procedures in code

Here are three short programs in Python, the common language for beginners, to show how the ideas look in practice. If you do not read code, skip to the next section.

**Finding the largest number** (Example 3):

```python
def largest(numbers):
    if not numbers:          # handle the empty list
        return None
    biggest = numbers[0]
    for n in numbers[1:]:    # repeat for each remaining number
        if n > biggest:      # a choice
            biggest = n
    return biggest

print(largest([7, 3, 9, 4, 9, 2]))   # prints 9
```

**Binary search** in a sorted list:

```python
def binary_search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:                 # repeat while there is something left to search
        mid = (low + high) // 2
        if items[mid] == target:
            return mid                 # found: return its position
        if items[mid] < target:
            low = mid + 1              # discard the lower half
        else:
            high = mid - 1             # discard the upper half
    return -1                          # not found

print(binary_search([2, 5, 8, 12, 16, 23, 38], 23))   # prints 5
```

**Making change greedily:**

```python
def make_change(amount, coins=(50, 20, 10, 5, 2, 1)):
    result = []
    for coin in coins:                 # coins from largest to smallest
        while amount >= coin:
            result.append(coin)
            amount -= coin
    return result

print(make_change(87))   # prints [50, 20, 10, 5, 2]
```

Each program uses the same three building blocks: sequence, choice (`if`) and repetition (`for`, `while`). The comments describe the logic in plain words. Reading code is like reading a precise recipe.

### Testing a program or procedure

Test it on:

- **A typical case.**
- **The smallest case** (empty list, single item, zero).
- **The largest or most extreme case.**
- **Edge cases** (ties, duplicates, negative numbers, exactly at a threshold).
- **Invalid input** (a word where a number should be).

A procedure that works on the typical case but fails at the edges is not finished.

## Automating the boring parts

If you do a task repeatedly, ask whether a procedure could be automated: a spreadsheet formula, a filter rule in your email, a script, a template, a scheduled reminder. Questions to decide:

- **How often is it done?** Daily tasks repay automation. A one-off may not.
- **How long does it take, and how long to automate?** If a task takes 10 minutes a week (about 8.7 hours a year) and automating takes 2 hours, it pays back within a few months. If it takes 1 minute a month and automation takes a day, it does not.
- **Is the procedure stable?** Automating a process that changes every week is wasteful.
- **What happens if the automation fails?** Keep a way to notice and a manual fallback.

Remember that automating a bad procedure only makes it faster at being bad. Get the steps right first.

## Limits: when a procedure is not enough

Some problems do not have a known procedure that always works. Judgement, creativity and discussion are still required: how to resolve a dispute, which career to pursue, how to design a good logo. Even then, the algorithmic mind helps by breaking the question into parts, identifying what can be handled by routine and what requires judgement, and recording what was learned.

Also, a procedure followed blindly can produce nonsense when the situation does not fit. A good practitioner follows the procedure and also notices when the situation is outside it. "The checklist says to do X, but here X would be dangerous" is a reason to stop and think, and to improve the checklist.

## A short problem set

1. Write a procedure, in numbered steps with at least one choice and one repetition, for sorting a pile of letters into three bins (urgent, normal, junk).
2. Trace the "largest number" procedure on the list 4, 12, 7, 12, 3. What is the final value?
3. In a sorted list of 1,000 names, what is the largest number of looks a binary search needs?
4. How many handshakes among 12 people?
5. A greedy coin method gives change for 30 with coins of 25, 10 and 1 as 25 plus five 1s, which is 6 coins. Is there a better solution?
6. A task takes 15 minutes and you do it twice a week. A script to automate it takes 3 hours to write. After how many weeks does the script pay for itself?

### Answers

1. Sample: 1. Pick up the next letter. 2. If it is addressed to a person and has a "urgent", "reply by" or a deadline date within a week, put it in the urgent bin. 3. Otherwise, if it is from a bank, government, school or known person, put it in the normal bin. 4. Otherwise, put it in the junk bin. 5. Repeat from step 1 until the pile is empty. 6. Check the urgent bin first.
2. Start 4. Examine 12: bigger, so 12. Examine 7: no. Examine 12: not bigger (equal). Examine 3: no. Final value 12.
3. 2 to the 10th is 1,024, which is more than 1,000, so at most 10 looks.
4. 12 times 11 divided by 2, which is 66.
5. Yes: 10 plus 10 plus 10, which is 3 coins. The greedy method is not always optimal when the coin system is unusual.
6. The task takes 15 minutes twice a week, which is 30 minutes a week. 3 hours is 180 minutes. 180 divided by 30 is 6 weeks (assuming the script works perfectly and takes no time to maintain, which is optimistic, so perhaps 8 to 10 weeks in practice).

## Key ideas

- Procedures are built from sequence, choice and repetition.
- Write procedures with clear inputs, short steps, explicit decisions, stopping conditions and handling of unusual cases.
- Trace a procedure on concrete examples, including edge cases.
- Know the patterns: accumulate, search (binary search halves the work), sort, filter, group, divide and conquer, recursion, greedy.
- Think about how the work grows with size: doubling the input may double it, quadruple it or worse.
- Use checklists for critical steps, and automate stable, repeated tasks after fixing the procedure.

## Practice

1. Write down a procedure you use at home or work, and have someone else follow it exactly. Note where they get stuck.
2. Make a checklist of five items for a task where you often forget something.
3. Choose a repeated task and estimate whether automating it would pay off.
